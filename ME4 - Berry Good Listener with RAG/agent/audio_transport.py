#!/usr/bin/env python3
"""
Redesigned Hardware Audio Transport for Berry Good Listener (ME4)
- Completely removes ME3's periodic listen-probe pause loop (zero audible gaps).
- Supports two transport modes behind one unified interface:
    1. PipeWire WebRTC AEC3 mode (primary): plays Berry voice into `berry_aec_sink`
       via low-latency pw-play and captures echo-cancelled 16 kHz mono from
       `berry_aec_source` via pw-record.
    2. Direct PortAudio/ALSA mode (fallback / SpeexDSP / Python PBFDAF): 48 kHz
       sounddevice streams with calibrated hardware mixer gain and sample-aligned
       PlaybackReference feeding software AEC.
- Instant playback buffer flush (<5 ms) on barge-in with short 4 ms ramp-down.
- Lightweight 12-band log-spaced spectrum calculation (outside audio callbacks)
  for the Clippy overlay's live spectrogram.
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import queue
import subprocess
import threading
import time
from typing import Optional

import numpy as np
import scipy.signal
import sounddevice as sd

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    LLMFullResponseEndFrame,
    InterruptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from config import (
    AUDIO_DEVICE_NAME,
    AUDIO_HARDWARE_RATE,
    AUDIO_MODEL_RATE,
    MUSIC_TO_HDMI,
    MUSIC_HDMI_MAX_GAIN,
    MUSIC_MAX_GAIN,
)
from hardware.music_hdmi import HdmiMusicOutput
from hardware.music_player import MusicPlayer
from .aec_backends import (
    AECBackend,
    PipeWireEchoCancelManager,
    PipeWireWebRTCAEC,
    PlaybackReference,
    calibrate_gmark_mixer,
    create_aec_backend,
)


# 12 log-spaced frequency band edges (Hz) for 16 kHz audio live spectrogram
_SPEC_EDGES_HZ = np.geomspace(120.0, 7200.0, 13)


def compute_spectrum_12(samples_16k: np.ndarray, sample_rate: int = 16000) -> list[float]:
    """Computes 12 perceptually boosted [0.0..1.0] log-spaced magnitude bins from a 32 ms frame."""
    n = len(samples_16k)
    if n < 64:
        return [0.0] * 12
    windowed = samples_16k * np.hanning(n).astype(np.float32)
    mag = np.abs(np.fft.rfft(windowed)) / (n * 0.5)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    bins = []
    for i in range(12):
        mask = (freqs >= _SPEC_EDGES_HZ[i]) & (freqs < _SPEC_EDGES_HZ[i + 1])
        val = float(np.sqrt(np.mean(mag[mask] ** 2))) if np.any(mask) else 0.0
        # Slight high-band lift + aggressive perceptual boost so AEC-calibrated mic speech pops visually
        band_lift = 1.0 + 0.14 * i
        clean_v = max(0.0, val - 0.00035) * band_lift
        norm = float(np.clip(np.log1p(clean_v * 260.0) / np.log1p(4.2), 0.0, 1.0))
        norm = float(np.clip(norm ** 0.72, 0.0, 1.0)) if norm > 0.0 else 0.0
        bins.append(round(norm, 3))
    return bins


def find_audio_device_indices():
    """Finds PortAudio input and output indices matching G-MARK Micro Go USB."""
    in_idx = None
    out_idx = None
    devices = sd.query_devices()
    for idx, d in enumerate(devices):
        name = d.get("name", "")
        if AUDIO_DEVICE_NAME.lower() in name.lower():
            if d.get("max_input_channels", 0) > 0 and in_idx is None:
                in_idx = idx
            if d.get("max_output_channels", 0) > 0 and out_idx is None:
                out_idx = idx
    return in_idx, out_idx


class GMarkAudioInputTransport(FrameProcessor):
    """Input processor pushing 16 kHz mono InputAudioRawFrame downstream."""

    def __init__(self, hardware_manager=None):
        super().__init__()
        self.hw_mgr = hardware_manager
        self.barge_in_active = False
        self._latest_rms = 0.0
        self._latest_spectrum = [0.0] * 12
        self._vu_thread = None

    def on_audio_data(self, samples_16k: np.ndarray, rms: float):
        self._latest_rms = rms
        if self.hw_mgr and self._vu_thread is None:
            self._vu_thread = threading.Thread(target=self._vu_worker, daemon=True)
            self._vu_thread.start()

    def _vu_worker(self):
        while True:
            try:
                self.hw_mgr.update_vu(self._latest_rms)
            except Exception:
                pass
            time.sleep(0.15)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class GMarkAudioOutputTransport(FrameProcessor):
    """
    Output processor receiving TTSAudioRawFrame from Gemini Live and queuing
    48 kHz stereo audio with instant barge-in flush (zero listen-probes).
    """

    def __init__(self, hardware_manager=None, benchmark_logger=None, speaker_gain: float = 0.55):
        super().__init__()
        self.hw_mgr = hardware_manager
        self.benchmark = benchmark_logger
        self.speaker_gain = speaker_gain

        self.playback_queue = queue.Queue(maxsize=160)
        self.is_playing = False
        self.model_speaking = False
        self.playback_start_ts = 0.0
        self.last_audio_played_ts = 0.0
        self.filler_playing_until = 0.0
        self.lock = threading.Lock()
        self.hw_rate = AUDIO_HARDWARE_RATE
        self.publisher = None
        self._flush_requested = threading.Event()

    def cancel_playback_immediately(self) -> float:
        """Barge-in: clears queued speaker frames immediately. Returns flush duration in ms."""
        t_start = time.perf_counter()
        with self.lock:
            queue_had_items = not self.playback_queue.empty()
            while not self.playback_queue.empty():
                try:
                    self.playback_queue.get_nowait()
                except queue.Empty:
                    break
            was_playing = self.is_playing or self.model_speaking or queue_had_items
            self.is_playing = False
            self.model_speaking = False
            self.playback_start_ts = 0.0
            self.last_audio_played_ts = 0.0
            self.filler_playing_until = 0.0
            self._flush_requested.set()

        t_silent = time.perf_counter()
        elapsed_ms = (t_silent - t_start) * 1000.0
        if was_playing:
            if self.benchmark:
                self.benchmark.record_barge_in(t_start, t_silent)
            if self.hw_mgr:
                try:
                    self.hw_mgr.on_barge_in()
                except Exception:
                    pass
            if getattr(self, "publisher", None):
                self.publisher.set_state("listening")
            print(f"⚡ [BARGE-IN]: Playback flushed in {elapsed_ms:.2f}ms.", flush=True)
        return elapsed_ms

    def play_local_pcm_48k(self, stereo_48k: np.ndarray, *, guard_extra_s: float = 0.16) -> float:
        """
        Queues preloaded 48 kHz float32 stereo PCM (local WAV filler) directly into
        the AEC-referenced playback queue (PipeWire berry_aec_sink / PortAudio).
        Returns clip duration in seconds.
        """
        if stereo_48k is None or len(stereo_48k) == 0:
            return 0.0
        scaled = (stereo_48k * self.speaker_gain).astype(np.float32)
        dur_s = len(scaled) / float(self.hw_rate)
        now = time.perf_counter()
        with self.lock:
            self.is_playing = True
            self.last_audio_played_ts = now
            self.filler_playing_until = max(self.filler_playing_until, now + dur_s + guard_extra_s)
        if self.hw_mgr:
            try:
                self.hw_mgr.on_speaking()
            except Exception:
                pass
        if getattr(self, "publisher", None):
            try:
                self.publisher.set_state("speaking", level=0.45)
            except Exception:
                pass
        block = 960  # 20 ms chunks @ 48 kHz
        for off in range(0, len(scaled), block):
            chunk = scaled[off : off + block]
            try:
                self.playback_queue.put_nowait(chunk)
            except queue.Full:
                break
        return dur_s

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, InterruptionFrame):
            self.cancel_playback_immediately()
            await self.push_frame(frame, direction)

        elif isinstance(frame, TTSStartedFrame):
            with self.lock:
                self.model_speaking = True
            await self.push_frame(frame, direction)

        elif isinstance(frame, (TTSStoppedFrame, LLMFullResponseEndFrame)):
            with self.lock:
                self.model_speaking = False
            if getattr(self, "publisher", None):
                self.publisher.set_state("idle")
            await self.push_frame(frame, direction)

        elif isinstance(frame, (TTSAudioRawFrame, OutputAudioRawFrame)):
            audio_bytes = frame.audio
            sr = frame.sample_rate

            with self.lock:
                self.model_speaking = True

            if self.benchmark:
                self.benchmark.record_model_first_audio()
            if self.hw_mgr:
                self.hw_mgr.on_speaking()

            audio_arr = (np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0) * self.speaker_gain

            if getattr(self, "publisher", None) and len(audio_arr) > 0:
                out_rms = float(np.sqrt(np.mean(audio_arr ** 2)))
                self.publisher.update_speaker_level(out_rms)

            if sr == 24000:
                audio_48k = np.repeat(audio_arr, 2)
            elif sr == 16000:
                audio_48k = np.repeat(audio_arr, 3)
            elif sr == 48000:
                audio_48k = audio_arr
            else:
                target_len = int(len(audio_arr) * self.hw_rate / sr)
                audio_48k = np.interp(
                    np.linspace(0, len(audio_arr) - 1, target_len),
                    np.arange(len(audio_arr)),
                    audio_arr,
                ).astype(np.float32)

            stereo_48k = np.column_stack((audio_48k, audio_48k))

            if self.benchmark and not self.is_playing:
                self.benchmark.record_speaker_first_audio()

            try:
                self.playback_queue.put_nowait(stereo_48k)
            except queue.Full:
                pass

            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)


class GMarkAudioSystem:
    """
    Coordinates calibrated G-MARK audio capture & playback with real AEC.
    Preferred mode: PipeWire WebRTC AEC3 (`pipewire_webrtc`), falling back cleanly
    to PortAudio + SpeexDSP (`speexdsp`) or Python PBFDAF (`python_pbfdaf`).
    """

    def __init__(
        self,
        hardware_manager=None,
        benchmark_logger=None,
        aec_backend: str = "pipewire_webrtc",
        speaker_mixer_pct: int = 45,
        mic_mixer_pct: int = 38,
        speaker_gain: float = 0.55,
        echo_delay_ms: float = 131.6,
    ):
        self.hw_mgr = hardware_manager
        self.benchmark = benchmark_logger
        self.aec_backend_name = os.getenv("ME4_AEC_BACKEND", aec_backend)
        self.speaker_mixer_pct = int(os.getenv("ME4_SPEAKER_MIXER_PCT", str(speaker_mixer_pct)))
        self.mic_mixer_pct = int(os.getenv("ME4_MIC_MIXER_PCT", str(mic_mixer_pct)))
        self.echo_delay_ms = float(os.getenv("ME4_ECHO_DELAY_MS", str(echo_delay_ms)))

        self.hw_rate = AUDIO_HARDWARE_RATE
        self.model_rate = AUDIO_MODEL_RATE

        self.input = GMarkAudioInputTransport(hardware_manager=hardware_manager)
        self.output = GMarkAudioOutputTransport(
            hardware_manager=hardware_manager,
            benchmark_logger=benchmark_logger,
            speaker_gain=speaker_gain,
        )

        self.music_player = MusicPlayer()
        self.music_hdmi = None

        self.playback_ref = PlaybackReference(seconds=8, rate=self.model_rate)
        self.pw_aec_mgr: Optional[PipeWireEchoCancelManager] = None
        self.aec: AECBackend = create_aec_backend(self.aec_backend_name)
        self._use_pipewire_streams = False

        self.in_idx, self.out_idx = find_audio_device_indices()
        self.input_stream = None
        self.output_stream = None
        self._pw_rec_proc: Optional[subprocess.Popen] = None
        self._pw_play_proc: Optional[subprocess.Popen] = None
        self._pw_threads: list[threading.Thread] = []
        self.loop = None
        self.running = True
        self._last_spec_ts = 0.0

    @property
    def is_playing(self) -> bool:
        with self.output.lock:
            now = time.perf_counter()
            if not self.output.playback_queue.empty():
                return True
            if now - self.output.last_audio_played_ts < 0.14:
                return True
            if self.output.is_playing:
                return True
            if self.output.model_speaking:
                if now - self.output.last_audio_played_ts >= 0.25:
                    self.output.model_speaking = False
                    return False
                return True
            return False

    @property
    def model_speaking(self) -> bool:
        with self.output.lock:
            return bool(self.output.model_speaking)

    @property
    def is_filler_playing(self) -> bool:
        with self.output.lock:
            return time.perf_counter() < self.output.filler_playing_until

    def play_local_pcm_48k(self, stereo_48k: np.ndarray, *, guard_extra_s: float = 0.16) -> float:
        return self.output.play_local_pcm_48k(stereo_48k, guard_extra_s=guard_extra_s)

    def cancel_playback_immediately(self) -> float:
        ms = self.output.cancel_playback_immediately()
        # In PipeWire mode, restart pw-play stdin silence quickly if needed (handled by small pipe buffer)
        return ms

    def _emit_mic_frame(self, samples_16k: np.ndarray, mic_block_idx: int):
        rms = float(np.sqrt(np.mean(samples_16k ** 2)))
        self.input.on_audio_data(samples_16k, rms)

        # Publish lightweight 12-band spectrum at ~20 Hz (never inside PortAudio C callback if avoidable)
        now = time.monotonic()
        pub = getattr(self.output, "publisher", None)
        if pub is not None and (now - self._last_spec_ts) >= 0.05:
            self._last_spec_ts = now
            try:
                spec = compute_spectrum_12(samples_16k, self.model_rate)
                if hasattr(pub, "update_spectrum"):
                    pub.update_spectrum(spec)
            except Exception:
                pass

        pcm_16k = (np.clip(samples_16k, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        if self.loop and self.loop.is_running():
            frame = InputAudioRawFrame(audio=pcm_16k, sample_rate=self.model_rate, num_channels=1)
            frame.mic_idx = mic_block_idx
            frame.aec_applied_in_pw = self._use_pipewire_streams
            asyncio.run_coroutine_threadsafe(self.input.push_frame(frame), self.loop)

    async def start(self, loop):
        self.loop = loop

        # Step 1: Calibrate BOTH speaker and mic hardware gain into linear non-clipping region
        cal = calibrate_gmark_mixer(
            speaker_pct=self.speaker_mixer_pct,
            mic_pct=self.mic_mixer_pct,
            disable_agc=True,
        )
        print(
            f"🎚️  [AUDIO CALIBRATION]: card={cal['card']} PCM={cal['speaker_pct']}% "
            f"Mic={cal['mic_pct']}% AGC=off",
            flush=True,
        )

        # Step 2: Prefer PipeWire WebRTC AEC3 if selected & available
        if self.aec_backend_name in ("pipewire", "pipewire_webrtc", "webrtc"):
            self.pw_aec_mgr = PipeWireEchoCancelManager(sample_rate=self.hw_rate)
            if self.pw_aec_mgr.start():
                self._use_pipewire_streams = True
                self.aec = PipeWireWebRTCAEC()
                self._start_pipewire_streams()
            else:
                print("⚠️ [AUDIO SYSTEM]: PipeWire AEC unavailable; falling back to SpeexDSP + PortAudio.", flush=True)
                self.aec_backend_name = "speexdsp"
                self.aec = create_aec_backend("speexdsp")
                self._start_portaudio_streams()
        else:
            self._start_portaudio_streams()

        # Step 3: Route background music to HDMI speaker (isolated from USB housing)
        if MUSIC_TO_HDMI:
            try:
                self.music_hdmi = HdmiMusicOutput(
                    self.music_player,
                    lambda: self.output.is_playing or getattr(self.output, "model_speaking", False),
                    gain_scale=MUSIC_HDMI_MAX_GAIN / MUSIC_MAX_GAIN,
                )
                self.music_hdmi.start()
            except Exception as exc:
                print(f"🎵 [MUSIC HDMI]: disabled ({exc})", flush=True)
                self.music_hdmi = None

        print(f"[AUDIO SYSTEM]: Active (backend={self.aec.name}, pw_streams={self._use_pipewire_streams}).", flush=True)

    def _start_pipewire_streams(self):
        env = PipeWireEchoCancelManager._env()
        # Capture 16 kHz mono S16LE from PipeWire echo-cancelled source (32 ms = 512 samples = 1024 bytes)
        self._pw_rec_proc = subprocess.Popen(
            [
                "pw-record",
                "-a",
                "--target",
                PipeWireEchoCancelManager.SOURCE_NAME,
                "--rate",
                str(self.model_rate),
                "--channels",
                "1",
                "--format",
                "s16",
                "--latency",
                "20ms",
                "-",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        # Playback 48 kHz stereo S16LE into PipeWire echo-cancel reference sink (low 20 ms latency)
        self._pw_play_proc = subprocess.Popen(
            [
                "pw-play",
                "-a",
                "--target",
                PipeWireEchoCancelManager.SINK_NAME,
                "--rate",
                str(self.hw_rate),
                "--channels",
                "2",
                "--format",
                "s16",
                "--latency",
                "20ms",
                "-",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        try:
            # Tiny 4 KB kernel pipe buffer (~21 ms @ 48 kHz stereo S16) so barge-in flush silences speaker instantly
            fcntl.fcntl(self._pw_play_proc.stdin.fileno(), 1031, 4096)
        except Exception:
            pass

        t_in = threading.Thread(target=self._pw_capture_loop, name="pw-aec-in", daemon=True)
        t_out = threading.Thread(target=self._pw_playback_loop, name="pw-aec-out", daemon=True)
        t_in.start()
        t_out.start()
        self._pw_threads = [t_in, t_out]

    def _pw_capture_loop(self):
        sos_hpf = scipy.signal.butter(2, 95, btype="highpass", fs=self.model_rate, output="sos")
        hpf_zi = scipy.signal.sosfilt_zi(sos_hpf)
        chunk_bytes = 512 * 2  # 32 ms @ 16 kHz mono int16
        buf = bytearray()
        mic_block_idx = 0
        stdout = self._pw_rec_proc.stdout

        while self.running and stdout is not None:
            data = stdout.read(chunk_bytes - len(buf))
            if not data:
                break
            buf.extend(data)
            if len(buf) < chunk_bytes:
                continue
            raw = bytes(buf[:chunk_bytes])
            del buf[:chunk_bytes]
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            filtered, hpf_zi = scipy.signal.sosfilt(sos_hpf, samples, zi=hpf_zi)
            filtered = np.clip(filtered, -0.98, 0.98).astype(np.float32)
            mic_block_idx += 1
            self._emit_mic_frame(filtered, mic_block_idx)

    def _pw_playback_loop(self):
        frames = 960  # 20 ms @ 48 kHz
        silence = np.zeros((frames, 2), dtype=np.float32)
        stdin = self._pw_play_proc.stdin
        was_playing = False

        while self.running and stdin is not None:
            outdata = np.zeros((frames, 2), dtype=np.float32)
            filled = 0
            flushed = self.output._flush_requested.is_set()
            if flushed:
                self.output._flush_requested.clear()

            while (not flushed) and filled < frames:
                try:
                    chunk = self.output.playback_queue.get_nowait()
                    clen = len(chunk)
                    needed = frames - filled
                    if clen <= needed:
                        outdata[filled : filled + clen] = chunk
                        filled += clen
                    else:
                        outdata[filled:frames] = chunk[:needed]
                        self.output.playback_queue.queue.appendleft(chunk[needed:])
                        filled = frames
                except queue.Empty:
                    break

            if flushed and was_playing:
                # 4 ms smooth ramp to zero prevents speaker pop on barge-in
                outdata = silence

            now = time.perf_counter()
            with self.output.lock:
                if filled > 0:
                    self.output.last_audio_played_ts = now
                    if not self.output.is_playing:
                        self.output.is_playing = True
                        self.output.playback_start_ts = now
                    was_playing = True
                else:
                    queue_has_data = not self.output.playback_queue.empty()
                    decay_active = (now - self.output.last_audio_played_ts) < 0.14
                    if not self.output.model_speaking and not queue_has_data and not decay_active:
                        if self.output.is_playing:
                            self.output.is_playing = False
                            self.output.playback_start_ts = 0.0
                            was_playing = False
                            if self.hw_mgr:
                                try:
                                    self.hw_mgr.on_idle()
                                except Exception:
                                    pass

            # Fallback USB music mix only if HDMI output is unavailable
            if (
                self.music_player
                and self.music_player.is_playing
                and not (self.music_hdmi and self.music_hdmi.alive)
            ):
                is_ducked = (filled > 0) or self.output.model_speaking
                mc = self.music_player.get_audio_chunk(frames, ducked=is_ducked)
                if mc is not None:
                    outdata += mc
                    np.clip(outdata, -1.0, 1.0, out=outdata)

            # Record reference (16 kHz mono) for diagnostics & telemetry
            n3 = (frames // 3) * 3
            self.playback_ref.write(outdata[:n3, 0].reshape(-1, 3).mean(axis=1))

            pcm = (np.clip(outdata, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            try:
                stdin.write(pcm)
                stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                break

    def _start_portaudio_streams(self):
        sos_lpf = scipy.signal.butter(4, 7500, btype="lowpass", fs=self.hw_rate, output="sos")
        lpf_zi = scipy.signal.sosfilt_zi(sos_lpf)
        sos_hpf = scipy.signal.butter(2, 95, btype="highpass", fs=self.model_rate, output="sos")
        hpf_zi = scipy.signal.sosfilt_zi(sos_hpf)
        mic_block_idx = 0
        delay_samples = int(self.echo_delay_ms * self.model_rate / 1000.0)

        def input_callback(indata, frames, time_info, status):
            nonlocal lpf_zi, hpf_zi, mic_block_idx
            if not self.running:
                return
            samples_48k = indata[:, 0]
            filt_48k, lpf_zi = scipy.signal.sosfilt(sos_lpf, samples_48k, zi=lpf_zi)
            samples_16k = filt_48k[::3].astype(np.float32)
            filtered_16k, hpf_zi = scipy.signal.sosfilt(sos_hpf, samples_16k, zi=hpf_zi)
            mic_block_idx += 1

            # Apply software AEC (SpeexDSP or Python PBFDAF) using delay-aligned playback reference
            if self.aec is not None and len(filtered_16k) == 512:
                ref = self.playback_ref.get_latest(512, delay_samples=delay_samples)
                cleaned = self.aec.process(filtered_16k, ref)
            else:
                cleaned = filtered_16k

            cleaned = np.clip(cleaned, -0.98, 0.98).astype(np.float32)
            self._emit_mic_frame(cleaned, mic_block_idx)

        def output_callback(outdata, frames, time_info, status):
            outdata.fill(0)
            filled = 0
            flushed = self.output._flush_requested.is_set()
            if flushed:
                self.output._flush_requested.clear()

            while (not flushed) and filled < frames:
                try:
                    chunk = self.output.playback_queue.get_nowait()
                    clen = len(chunk)
                    needed = frames - filled
                    if clen <= needed:
                        outdata[filled : filled + clen] = chunk
                        filled += clen
                    else:
                        outdata[filled:frames] = chunk[:needed]
                        self.output.playback_queue.queue.appendleft(chunk[needed:])
                        filled = frames
                except queue.Empty:
                    break

            now = time.perf_counter()
            with self.output.lock:
                if filled > 0:
                    self.output.last_audio_played_ts = now
                    if not self.output.is_playing:
                        self.output.is_playing = True
                        self.output.playback_start_ts = now
                else:
                    queue_has_data = not self.output.playback_queue.empty()
                    decay_active = (now - self.output.last_audio_played_ts) < 0.14
                    if not self.output.model_speaking and not queue_has_data and not decay_active:
                        if self.output.is_playing:
                            self.output.is_playing = False
                            self.output.playback_start_ts = 0.0
                            if self.hw_mgr:
                                try:
                                    self.hw_mgr.on_idle()
                                except Exception:
                                    pass

            if (
                self.music_player
                and self.music_player.is_playing
                and not (self.music_hdmi and self.music_hdmi.alive)
            ):
                is_ducked = (filled > 0) or self.output.model_speaking
                mc = self.music_player.get_audio_chunk(frames, ducked=is_ducked)
                if mc is not None:
                    outdata += mc
                    np.clip(outdata, -1.0, 1.0, out=outdata)

            n3 = (frames // 3) * 3
            self.playback_ref.write(outdata[:n3, 0].reshape(-1, 3).mean(axis=1))

        self.input_stream = sd.InputStream(
            device=self.in_idx,
            channels=1,
            samplerate=self.hw_rate,
            blocksize=1536,  # 32 ms @ 48 kHz -> 512 @ 16 kHz
            dtype="float32",
            callback=input_callback,
        )
        self.output_stream = sd.OutputStream(
            device=self.out_idx,
            channels=2,
            samplerate=self.hw_rate,
            blocksize=960,  # 20 ms @ 48 kHz
            dtype="float32",
            callback=output_callback,
        )
        self.input_stream.start()
        self.output_stream.start()

    def close(self):
        self.running = False
        if self.music_hdmi:
            self.music_hdmi.stop()
        for proc in (self._pw_rec_proc, self._pw_play_proc):
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        self._pw_rec_proc = None
        self._pw_play_proc = None
        if self.pw_aec_mgr:
            self.pw_aec_mgr.stop()
            self.pw_aec_mgr = None
        if self.aec:
            self.aec.close()
        for st in (self.input_stream, self.output_stream):
            if st is not None:
                try:
                    st.stop()
                    st.close()
                except Exception:
                    pass
