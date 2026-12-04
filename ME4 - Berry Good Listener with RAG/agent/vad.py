#!/usr/bin/env python3
"""
Redesigned On-Device Silero VAD & AEC-Backed Barge-In Processor (ME4)
- Completely removes ME3's periodic listen-probe pause loop.
- Operates on echo-cancelled 16 kHz frames (from PipeWire WebRTC AEC3, SpeexDSP,
  or Python PBFDAF).
- Uses Silero VAD with dual-threshold hysteresis and a short confirmation window
  (default 128 ms = 4 x 32 ms frames) so confirmed barge-in flushes playback in
  <= 200 ms from speech onset while suppressing residual echo & brief clicks.
- Supports PAUSED power state: when paused, forwards zero mic frames to Gemini
  and feeds audio to an optional local wake-word callback instead.
"""

from __future__ import annotations

import asyncio
import collections
import os
import time
from typing import Callable, Optional

import numpy as np
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from config import VAD_CONFIDENCE_THRESHOLD, VAD_STOP_SPEECH_MS


# Barge-in confirmation tuning (defaults target <= 200 ms stop latency with near-zero false triggers)
BARGE_ONSET_CONF = float(os.getenv("ME4_BARGE_ONSET_CONF", "0.72"))
BARGE_SUSTAIN_CONF = float(os.getenv("ME4_BARGE_SUSTAIN_CONF", "0.55"))
BARGE_MIN_RMS = float(os.getenv("ME4_BARGE_MIN_RMS", "0.042"))
BARGE_FLOOR_MULT = float(os.getenv("ME4_BARGE_FLOOR_MULT", "3.0"))
BARGE_CONFIRM_MS = int(os.getenv("ME4_BARGE_CONFIRM_MS", "128"))  # 4 frames @ 32 ms -> ~140-175 ms total
BARGE_CALIBRATE_FRAMES = int(os.getenv("ME4_BARGE_CALIBRATE_FRAMES", "5"))  # 160 ms initial residual floor settle
IDLE_MIN_RMS = float(os.getenv("ME4_IDLE_MIN_RMS", "0.014"))
MAX_UTTERANCE_S = float(os.getenv("ME4_MAX_UTTERANCE_S", "35.0"))  # Safety cap against stuck VAD streaming
VAD_HANG_TIME_S = float(os.getenv("ME4_VAD_HANG_MS", "600")) / 1000.0  # Trailing silence buffer after speech


class LocalVADBargeInProcessor(FrameProcessor):
    """
    AEC-backed local Silero VAD with hysteresis and fast (<200 ms) barge-in.
    """

    def __init__(
        self,
        audio_transport,
        hardware_manager=None,
        benchmark_logger=None,
        confirm_ms: int = BARGE_CONFIRM_MS,
        onset_conf: float = BARGE_ONSET_CONF,
        sustain_conf: float = BARGE_SUSTAIN_CONF,
        min_rms: float = BARGE_MIN_RMS,
        floor_mult: float = BARGE_FLOOR_MULT,
    ):
        super().__init__()
        self.transport = audio_transport
        self.hw_mgr = hardware_manager
        self.benchmark = benchmark_logger

        stop_secs = (VAD_STOP_SPEECH_MS / 1000.0) if VAD_STOP_SPEECH_MS else 0.75
        self.vad = SileroVADAnalyzer(
            params=VADParams(
                confidence=VAD_CONFIDENCE_THRESHOLD,
                start_secs=0.096,
                stop_secs=stop_secs,
            )
        )
        self.vad.set_sample_rate(16000)

        self.onset_conf = onset_conf
        self.sustain_conf = sustain_conf
        self.min_rms = min_rms
        self.floor_mult = floor_mult
        self.confirm_frames = max(2, int(round(confirm_ms / 32.0)))

        # Hysteresis state during playback
        self._barge_active = False
        self._barge_streak = 0
        self._barge_onset_ts = 0.0
        self._barge_buffer: collections.deque = collections.deque(maxlen=self.confirm_frames + 4)
        self._pb_frames = 0
        self._res_floor = 0.008  # Adaptive residual-echo RMS floor during playback

        # Idle speech state
        self.user_speaking = False
        self.speech_start_ts = 0.0
        self.last_speech_ts = 0.0
        self.onset_streak = 0
        self.preroll_buffer: collections.deque = collections.deque(maxlen=10)
        self._watchdog_task: Optional[asyncio.Task] = None
        self.publisher = None

        # Power state integration (Phase 2)
        self.paused = False
        self.wake_audio_callback: Optional[Callable[[bytes], None]] = None

        # Telemetry for measurement script
        self.last_barge_latency_ms: Optional[float] = None
        self.barge_in_count = 0

    def set_paused(self, paused: bool) -> None:
        self.paused = bool(paused)
        if self.paused:
            self.user_speaking = False
            self._reset_barge_state()
            self.preroll_buffer.clear()

    def _reset_barge_state(self) -> None:
        self._barge_active = False
        self._barge_streak = 0
        self._barge_onset_ts = 0.0
        self._barge_buffer.clear()

    def _is_barge_frame(self, conf: float, rms: float) -> bool:
        """Dual-threshold hysteresis check against adaptive residual echo floor."""
        rms_gate = max(self.min_rms, self.floor_mult * self._res_floor)
        if not self._barge_active:
            return conf >= self.onset_conf and rms >= rms_gate
        # Once onset started, lower sustain threshold (hysteresis) prevents dropouts
        return conf >= self.sustain_conf and rms >= (rms_gate * 0.80)

    def _update_residual_floor(self, conf: float, rms: float) -> None:
        """Tracks leftover echo level after AEC without adapting upward on user speech."""
        if self._pb_frames <= BARGE_CALIBRATE_FRAMES:
            rate = 0.25
            cap = 0.25
        elif conf < 0.45:
            rate = 0.04
            cap = max(self._res_floor * 2.5, 0.04)
        else:
            rate = 0.002
            cap = max(self._res_floor * 1.5, 0.02)
        self._res_floor += rate * (min(rms, cap) - self._res_floor)
        self._res_floor = float(np.clip(self._res_floor, 0.003, 0.12))

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, InterruptionFrame):
            if self.transport:
                self.transport.cancel_playback_immediately()
            self.user_speaking = False
            self.onset_streak = 0
            self._reset_barge_state()
            self.preroll_buffer.clear()
            if self._watchdog_task and not self._watchdog_task.done():
                self._watchdog_task.cancel()
            if self.hw_mgr:
                try:
                    self.hw_mgr.on_idle()
                except Exception:
                    pass
            await self.push_frame(frame, direction)
            return

        if not isinstance(frame, InputAudioRawFrame):
            await self.push_frame(frame, direction)
            return

        pcm = frame.audio

        # PAUSED POWER STATE: send zero audio to Gemini; route mic to local wake-word spotter only
        if self.paused:
            if self.wake_audio_callback is not None and pcm:
                try:
                    self.wake_audio_callback(pcm)
                except Exception:
                    pass
            return

        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0
        speaker_active = self.transport.is_playing if self.transport else False

        # -----------------------------------------------------------------
        # 1. SPEAKER ACTIVE (Berry is talking -> AEC-backed fast barge-in)
        # -----------------------------------------------------------------
        if speaker_active:
            # While a short local WAV filler clip plays (<1.5s), suppress self-interruption
            # and emit ZERO frames downstream to Gemini Live.
            if self.transport and getattr(self.transport, "is_filler_playing", False):
                self._reset_barge_state()
                return

            self._pb_frames += 1
            conf = float(self.vad.voice_confidence(pcm)[0]) if len(pcm) >= 512 else 0.0

            # Allow brief initial floor calibration (~160 ms) at start of utterance
            is_speech_frame = (
                self._pb_frames > BARGE_CALIBRATE_FRAMES and self._is_barge_frame(conf, rms)
            )
            self._update_residual_floor(conf, rms)

            if is_speech_frame:
                if not self._barge_active:
                    self._barge_active = True
                    self._barge_onset_ts = time.perf_counter()
                self._barge_streak += 1
                self._barge_buffer.append(frame)
            else:
                if self._barge_streak > 0:
                    # Hysteresis grace: decay streak by 1 on a single dipped frame instead of hard reset
                    self._barge_streak -= 1
                    self._barge_buffer.append(frame)
                    if self._barge_streak == 0:
                        self._barge_active = False
                        self._barge_onset_ts = 0.0
                else:
                    self._barge_buffer.append(frame)

            if self._barge_streak >= self.confirm_frames:
                now = time.perf_counter()
                onset_ts = self._barge_onset_ts or (now - self.confirm_frames * 0.032)

                # Step 1: Instantly flush playback buffer BEFORE pushing frames
                if self.transport:
                    self.transport.cancel_playback_immediately()
                t_stopped = time.perf_counter()

                latency_ms = (t_stopped - onset_ts) * 1000.0
                self.last_barge_latency_ms = round(latency_ms, 1)
                self.barge_in_count += 1
                print(
                    f"⚡ [AEC BARGE-IN #{self.barge_in_count}]: Stopped in {latency_ms:.1f} ms "
                    f"(conf={conf:.2f}, rms={rms:.3f}, floor={self._res_floor:.3f})",
                    flush=True,
                )

                buffered = list(self._barge_buffer)
                self._reset_barge_state()
                self.onset_streak = 0
                self.user_speaking = True
                self.speech_start_ts = onset_ts
                self.last_speech_ts = now

                if self.benchmark:
                    self.benchmark.start_new_turn()
                    self.benchmark.record_barge_in(onset_ts, t_stopped)
                if self.hw_mgr:
                    try:
                        self.hw_mgr.on_user_speaking(rms=rms)
                    except Exception:
                        pass
                if self.publisher:
                    self.publisher.set_state("listening", rms=rms)

                # Step 2: Signal Live API interruption + start new user turn + forward buffered onset
                await self.push_frame(InterruptionFrame(), direction)
                await self.push_frame(UserStartedSpeakingFrame(), direction)
                for bf in buffered:
                    await self.push_frame(bf, direction)
                    await asyncio.sleep(0.001)
                return

            # While Berry speaks and no barge-in confirmed, emit ZERO frames downstream
            # (strict VAD gating: zero silent PCM streamed to Gemini Live during playback).
            return

        # -----------------------------------------------------------------
        # 2. SPEAKER IDLE (Always listening with Silero VAD hysteresis)
        # -----------------------------------------------------------------
        self._pb_frames = 0
        self._reset_barge_state()

        conf = float(self.vad.voice_confidence(pcm)[0]) if len(pcm) >= 512 else 0.0
        vad_state = await self.vad.analyze_audio(pcm)
        is_speech = (conf >= VAD_CONFIDENCE_THRESHOLD or vad_state == VADState.SPEAKING) and rms >= IDLE_MIN_RMS
        now = time.perf_counter()

        if is_speech:
            self.onset_streak += 1
        else:
            self.onset_streak = 0

        if not self.user_speaking:
            if (self.onset_streak >= 2) or (vad_state == VADState.STARTING and is_speech):
                if self._watchdog_task and not self._watchdog_task.done():
                    self._watchdog_task.cancel()

                self.user_speaking = True
                self.speech_start_ts = now - 0.064
                self.last_speech_ts = now
                self.onset_streak = 0
                if self.benchmark:
                    self.benchmark.start_new_turn()
                if self.hw_mgr:
                    try:
                        self.hw_mgr.on_user_speaking(rms=rms)
                    except Exception:
                        pass
                if self.publisher:
                    self.publisher.set_state("listening", rms=rms)

                await self.push_frame(UserStartedSpeakingFrame(), direction)
                while self.preroll_buffer:
                    await self.push_frame(self.preroll_buffer.popleft(), direction)
                    await asyncio.sleep(0.001)
                await self.push_frame(frame, direction)
            else:
                self.preroll_buffer.append(frame)
            return

        # USER IS SPEAKING
        if is_speech or (vad_state == VADState.STOPPING and rms >= IDLE_MIN_RMS):
            self.last_speech_ts = now
        if rms > IDLE_MIN_RMS and self.hw_mgr:
            try:
                self.hw_mgr.on_user_speaking(rms=rms)
            except Exception:
                pass
        if rms > IDLE_MIN_RMS and self.publisher:
            self.publisher.update_mic_level(rms)

        silence_dur = now - self.last_speech_ts
        voice_dur = self.last_speech_ts - self.speech_start_ts
        total_turn_dur = now - self.speech_start_ts
        silence_threshold = (VAD_STOP_SPEECH_MS / 1000.0) if VAD_STOP_SPEECH_MS else 0.75
        hang_s = max(0.35, min(VAD_HANG_TIME_S, silence_threshold))
        is_end = (
            (vad_state == VADState.QUIET and silence_dur >= hang_s)
            or (silence_dur >= silence_threshold)
            or (total_turn_dur >= MAX_UTTERANCE_S)
        )

        if is_end:
            self.user_speaking = False
            self.onset_streak = 0
            self.preroll_buffer.clear()

            # Because UserStartedSpeakingFrame() was already emitted on speech onset, ALWAYS close
            # the turn with UserStoppedSpeakingFrame() so crisp single-word replies ("Yes", "No",
            # "Ok", ~100-190 ms) trigger Gemini Live inference immediately instead of hanging open.
            t_eos = self.last_speech_ts
            if self.benchmark and voice_dur >= 0.05:
                self.benchmark.record_user_speech_end(t_eos)
            if self.hw_mgr:
                try:
                    self.hw_mgr.on_thinking("Processing...")
                except Exception:
                    pass
            await self.push_frame(UserStoppedSpeakingFrame(), direction)

            async def _thinking_watchdog():
                await asyncio.sleep(4.5)
                is_playing = self.transport.is_playing if self.transport else False
                if not is_playing and self.hw_mgr:
                    try:
                        self.hw_mgr.on_idle()
                    except Exception:
                        pass

            if self._watchdog_task and not self._watchdog_task.done():
                self._watchdog_task.cancel()
            self._watchdog_task = asyncio.create_task(_thinking_watchdog())
            return

        await self.push_frame(frame, direction)
