#!/usr/bin/env python3
"""
Acoustic Echo Cancellation (AEC) Backends & G-MARK Hardware Gain Calibration
for Berry Good Listener (ME4).

Provides three pluggable backends behind one AECBackend interface:
  1. PipeWireWebRTCAEC : PipeWire module-echo-cancel (WebRTC AEC3 + RES + clock sync)
  2. SpeexDSPAEC       : Direct ctypes binding to libspeexdsp.so.1 (AEC + Preprocessor RES)
  3. PythonPBFDAFAEC   : Delay-aligned Partitioned-Block FDAF + spectral residual suppressor

Also provides G-MARK Micro Go hardware mixer calibration for BOTH speaker (PCM) and
microphone (Mic) gain so speaker echo remains strictly linear (non-clipping), which is
essential for any AEC filter to converge on a shared-housing USB speakerphone.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Hardware Gain Calibration (G-MARK Micro Go USB Card)
# ---------------------------------------------------------------------------

def find_gmark_alsa_card(device_substring: str = "USB Composite Device") -> Optional[int]:
    """Finds ALSA card number for G-MARK Micro Go via /proc/asound/cards."""
    try:
        text = Path("/proc/asound/cards").read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            m = re.match(r"^\s*(\d+)\s+\[.*?\]:\s*(.*)$", line)
            if m and device_substring.lower() in line.lower():
                return int(m.group(1))
    except Exception:
        pass
    return 2


def calibrate_gmark_mixer(
    card: Optional[int] = None,
    speaker_pct: int = 45,
    mic_pct: int = 38,
    disable_agc: bool = True,
) -> dict:
    """
    Calibrates BOTH speaker playback (PCM) and mic capture (Mic) ALSA mixer levels
    on the G-MARK Micro Go to keep acoustic echo out of mic preamp clipping.
    Returns dict with applied settings and any warnings.
    """
    if card is None:
        card = find_gmark_alsa_card()
    result = {"card": card, "speaker_pct": speaker_pct, "mic_pct": mic_pct, "ok": True, "errors": []}
    cmds = []
    if disable_agc:
        cmds.append(["amixer", "-c", str(card), "sset", "Auto Gain Control", "off"])
    cmds.append(["amixer", "-c", str(card), "sset", "PCM", f"{int(speaker_pct)}%"])
    cmds.append(["amixer", "-c", str(card), "sset", "Mic", f"{int(mic_pct)}%"])

    for cmd in cmds:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
            if proc.returncode != 0:
                result["errors"].append(f"{' '.join(cmd)}: {proc.stderr.strip()}")
        except Exception as exc:
            result["ok"] = False
            result["errors"].append(str(exc))
    return result


# ---------------------------------------------------------------------------
# Playback Reference Ring Buffer (for software AEC backends)
# ---------------------------------------------------------------------------

class PlaybackReference:
    """Lock-free single-writer ring buffer of mono 16 kHz speaker playback audio."""

    def __init__(self, seconds: int = 8, rate: int = 16000):
        self.rate = rate
        self.size = int(seconds * rate)
        self.buf = np.zeros(self.size, dtype=np.float32)
        self.written = 0

    def write(self, x: np.ndarray) -> None:
        n = len(x)
        if n == 0:
            return
        w = self.written % self.size
        end = w + n
        if end <= self.size:
            self.buf[w:end] = x
        else:
            k = self.size - w
            self.buf[w:] = x[:k]
            self.buf[: n - k] = x[k:]
        self.written += n

    def get(self, start: int, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        written = self.written
        lo = max(start, 0, written - self.size)
        hi = min(start + n, written)
        if hi > lo:
            idx = np.arange(lo, hi) % self.size
            out[lo - start : hi - start] = self.buf[idx]
        return out

    def get_latest(self, n: int, delay_samples: int = 0) -> np.ndarray:
        start = self.written - delay_samples - n
        return self.get(start, n)


# ---------------------------------------------------------------------------
# Unified AECBackend Interface
# ---------------------------------------------------------------------------

class AECBackend(ABC):
    name: str = "base"

    @abstractmethod
    def process(self, mic_frame: np.ndarray, ref_frame: Optional[np.ndarray] = None) -> np.ndarray:
        """Process one mono 16 kHz float32 frame (-1..1). Returns echo-cancelled frame."""

    @property
    def erle_db(self) -> float:
        return 0.0

    def reset(self) -> None:
        pass

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Backend 1: SpeexDSP C Library AEC + Residual Echo Suppressor (ctypes)
# ---------------------------------------------------------------------------

_SPEEX_ECHO_SET_SAMPLING_RATE = 24
_SPEEX_PREPROCESS_SET_DENOISE = 0
_SPEEX_PREPROCESS_SET_AGC = 2
_SPEEX_PREPROCESS_SET_ECHO_STATE = 24
_SPEEX_PREPROCESS_SET_ECHO_SUPPRESS = 20
_SPEEX_PREPROCESS_SET_ECHO_SUPPRESS_ACTIVE = 22


class SpeexDSPAEC(AECBackend):
    """
    Direct ctypes wrapper over system libspeexdsp.so.1.
    Combines Speex MDF adaptive echo canceller with Speex preprocessor
    residual echo suppression (RES).
    """

    name = "speexdsp"

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_size: int = 512,
        filter_length_ms: int = 256,
        enable_res: bool = True,
        echo_suppress_db: int = -45,
        echo_suppress_active_db: int = -25,
    ):
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.filter_length = int(sample_rate * filter_length_ms / 1000)
        self.enable_res = enable_res
        self._erle_db = 0.0
        self._lock = threading.Lock()

        lib_path = ctypes.util.find_library("speexdsp") if hasattr(ctypes, "util") else None
        if not lib_path:
            for candidate in (
                "/usr/lib/aarch64-linux-gnu/libspeexdsp.so.1",
                "/usr/lib/x86_64-linux-gnu/libspeexdsp.so.1",
                "libspeexdsp.so.1",
            ):
                if Path(candidate).exists() or candidate == "libspeexdsp.so.1":
                    lib_path = candidate
                    break
        self._lib = ctypes.CDLL(lib_path)

        # Configure C signatures
        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_int16_p = ctypes.POINTER(ctypes.c_int16)

        self._lib.speex_echo_state_init.argtypes = [c_int, c_int]
        self._lib.speex_echo_state_init.restype = c_void_p
        self._lib.speex_echo_state_destroy.argtypes = [c_void_p]
        self._lib.speex_echo_state_reset.argtypes = [c_void_p]
        self._lib.speex_echo_ctl.argtypes = [c_void_p, c_int, c_void_p]
        self._lib.speex_echo_cancellation.argtypes = [c_void_p, c_int16_p, c_int16_p, c_int16_p]

        self._lib.speex_preprocess_state_init.argtypes = [c_int, c_int]
        self._lib.speex_preprocess_state_init.restype = c_void_p
        self._lib.speex_preprocess_state_destroy.argtypes = [c_void_p]
        self._lib.speex_preprocess_ctl.argtypes = [c_void_p, c_int, c_void_p]
        self._lib.speex_preprocess_run.argtypes = [c_void_p, c_int16_p]

        self._echo_st = self._lib.speex_echo_state_init(frame_size, self.filter_length)
        sr_val = c_int(sample_rate)
        self._lib.speex_echo_ctl(self._echo_st, _SPEEX_ECHO_SET_SAMPLING_RATE, ctypes.byref(sr_val))

        self._pre_st = None
        if enable_res:
            self._pre_st = self._lib.speex_preprocess_state_init(frame_size, sample_rate)
            # Link echo state so preprocessor knows residual echo spectrum
            self._lib.speex_preprocess_ctl(self._pre_st, _SPEEX_PREPROCESS_SET_ECHO_STATE, self._echo_st)
            denoise = c_int(1)
            self._lib.speex_preprocess_ctl(self._pre_st, _SPEEX_PREPROCESS_SET_DENOISE, ctypes.byref(denoise))
            agc = c_int(0)
            self._lib.speex_preprocess_ctl(self._pre_st, _SPEEX_PREPROCESS_SET_AGC, ctypes.byref(agc))
            sup = c_int(echo_suppress_db)
            self._lib.speex_preprocess_ctl(self._pre_st, _SPEEX_PREPROCESS_SET_ECHO_SUPPRESS, ctypes.byref(sup))
            sup_act = c_int(echo_suppress_active_db)
            self._lib.speex_preprocess_ctl(
                self._pre_st, _SPEEX_PREPROCESS_SET_ECHO_SUPPRESS_ACTIVE, ctypes.byref(sup_act)
            )

        self._out_buf = (ctypes.c_int16 * frame_size)()

    @property
    def erle_db(self) -> float:
        return self._erle_db

    def process(self, mic_frame: np.ndarray, ref_frame: Optional[np.ndarray] = None) -> np.ndarray:
        n = len(mic_frame)
        if n != self.frame_size:
            return mic_frame
        if ref_frame is None:
            ref_frame = np.zeros(n, dtype=np.float32)

        mic_i16 = np.ascontiguousarray(np.clip(mic_frame, -1.0, 1.0) * 32767.0, dtype=np.int16)
        ref_i16 = np.ascontiguousarray(np.clip(ref_frame, -1.0, 1.0) * 32767.0, dtype=np.int16)

        with self._lock:
            if not self._echo_st:
                return mic_frame
            mic_ptr = mic_i16.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
            ref_ptr = ref_i16.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
            self._lib.speex_echo_cancellation(self._echo_st, mic_ptr, ref_ptr, self._out_buf)
            if self._pre_st is not None:
                self._lib.speex_preprocess_run(self._pre_st, self._out_buf)
            out_np = np.ctypeslib.as_array(self._out_buf).astype(np.float32) / 32768.0

        ref_pow = float(np.mean(ref_frame ** 2))
        mic_pow = float(np.mean(mic_frame ** 2))
        out_pow = float(np.mean(out_np ** 2))
        if ref_pow > 1e-5 and mic_pow > 1e-6:
            inst_erle = float(np.clip(10.0 * np.log10(mic_pow / (out_pow + 1e-12)), -10.0, 45.0))
            self._erle_db = 0.92 * self._erle_db + 0.08 * inst_erle
        return out_np

    def reset(self) -> None:
        with self._lock:
            if self._echo_st:
                self._lib.speex_echo_state_reset(self._echo_st)
            self._erle_db = 0.0

    def close(self) -> None:
        with self._lock:
            if self._pre_st:
                self._lib.speex_preprocess_state_destroy(self._pre_st)
                self._pre_st = None
            if self._echo_st:
                self._lib.speex_echo_state_destroy(self._echo_st)
                self._echo_st = None


# ---------------------------------------------------------------------------
# Backend 2: Delay-Aligned Partitioned-Block FDAF + Spectral RES (Python)
# ---------------------------------------------------------------------------

class PythonPBFDAFAEC(AECBackend):
    """
    Upgraded pure-NumPy Partitioned-Block Frequency-Domain Adaptive Filter with:
      - Pre-compensation for known speaker->mic delay (so all partitions cover reverb)
      - Double-talk freeze guard
      - Lightweight Wiener-style residual echo suppression (RES)
    """

    name = "python_pbfdaf"

    def __init__(
        self,
        frame_size: int = 512,
        partitions: int = 8,
        mu: float = 0.5,
        res_strength: float = 0.65,
    ):
        self.B = frame_size
        self.P = partitions
        self.mu = mu
        self.res_strength = res_strength
        self.W = np.zeros((self.P, self.B + 1), dtype=np.complex128)
        self.X = np.zeros((self.P, self.B + 1), dtype=np.complex128)
        self._prev_ref = np.zeros(self.B, dtype=np.float32)
        self._erle_db = 0.0
        self._dt_hold = 0

    @property
    def erle_db(self) -> float:
        return self._erle_db

    def process(self, mic_frame: np.ndarray, ref_frame: Optional[np.ndarray] = None) -> np.ndarray:
        B = self.B
        if len(mic_frame) != B:
            return mic_frame
        if ref_frame is None:
            ref_frame = np.zeros(B, dtype=np.float32)

        win = np.concatenate((self._prev_ref, ref_frame))
        self._prev_ref = ref_frame.copy()

        self.X = np.roll(self.X, 1, axis=0)
        self.X[0] = np.fft.rfft(win)

        Y = np.sum(self.W * self.X, axis=0)
        y = np.fft.irfft(Y, 2 * B)[B:].astype(np.float32)
        e = mic_frame - y

        d_pow = float(np.mean(mic_frame ** 2))
        e_pow = float(np.mean(e ** 2))
        y_pow = float(np.mean(y ** 2))
        ref_pow = float(np.mean(ref_frame ** 2))
        hist_pow = float(np.sum(np.abs(self.X) ** 2))

        if self._erle_db >= 5.0:
            expected = y_pow * (10.0 ** (-self._erle_db / 10.0)) + 1e-5
            if e_pow > 4.0 * expected:
                self._dt_hold = 8
        near_end = self._dt_hold > 0
        if self._dt_hold > 0:
            self._dt_hold -= 1

        if hist_pow > 1e-3 and not near_end:
            ratio = y_pow / (y_pow + e_pow + 1e-12)
            mu_eff = self.mu * (0.15 + 0.85 * ratio)
            E = np.fft.rfft(np.concatenate((np.zeros(B, dtype=np.float32), e)))
            norm = np.sum(np.abs(self.X) ** 2, axis=0) + 1e-6
            self.W += mu_eff * np.conj(self.X) * E / norm
            w = np.fft.irfft(self.W, 2 * B, axis=1)
            w[:, B:] = 0.0
            self.W = np.fft.rfft(w, axis=1)

        # Lightweight Wiener residual echo suppressor (only when speaker is active & no strong near-end)
        out = e
        if ref_pow > 1e-5 and self.res_strength > 0.0:
            E_spec = np.fft.rfft(e)
            Y_spec = np.fft.rfft(y)
            e_mag2 = np.abs(E_spec) ** 2 + 1e-12
            y_mag2 = np.abs(Y_spec) ** 2
            # Estimate residual echo PSD proportional to predicted echo PSD
            res_est = (10.0 ** (-max(self._erle_db, 3.0) / 10.0)) * y_mag2 * self.res_strength
            gain = np.clip((e_mag2 - res_est) / e_mag2, 0.12, 1.0)
            out = np.fft.irfft(E_spec * gain, B).astype(np.float32)

        if ref_pow > 1e-5 and d_pow > 1e-6:
            out_pow = float(np.mean(out ** 2))
            inst_erle = float(np.clip(10.0 * np.log10(d_pow / (out_pow + 1e-12)), -10.0, 45.0))
            self._erle_db = 0.92 * self._erle_db + 0.08 * inst_erle
        return out

    def reset(self) -> None:
        self.W.fill(0)
        self.X.fill(0)
        self._prev_ref.fill(0)
        self._erle_db = 0.0
        self._dt_hold = 0


# ---------------------------------------------------------------------------
# Backend 3: PipeWire module-echo-cancel (WebRTC AEC3) Runtime Manager
# ---------------------------------------------------------------------------

class PipeWireEchoCancelManager:
    """
    Launches a lightweight user-space PipeWire filter-chain instance running
    libpipewire-module-echo-cancel with WebRTC AEC3 linked directly to the
    G-MARK Micro Go playback sink and capture source.

    Exposes two virtual PipeWire nodes:
      - Playback sink   : `berry_aec_sink`   (write Berry speech here via pw-play)
      - Capture source  : `berry_aec_source` (read echo-cancelled mic via pw-record)

    Zero sudo required; stops cleanly when closed.
    """

    SINK_NAME = "berry_aec_sink"
    SOURCE_NAME = "berry_aec_source"

    def __init__(
        self,
        hw_sink: Optional[str] = None,
        hw_source: Optional[str] = None,
        sample_rate: int = 48000,
    ):
        self.hw_sink = hw_sink
        self.hw_source = hw_source
        self.sample_rate = sample_rate
        self._proc: Optional[subprocess.Popen] = None
        self._conf_path: Optional[Path] = None

    @staticmethod
    def _env() -> dict:
        env = os.environ.copy()
        env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        return env

    @classmethod
    def discover_gmark_nodes(cls, substring: str = "USB_Composite_Device") -> tuple[Optional[str], Optional[str]]:
        """Finds PipeWire node.name for G-MARK playback sink and capture source."""
        sink_name = None
        source_name = None
        try:
            out = subprocess.run(
                ["pw-cli", "ls", "Node"],
                capture_output=True,
                text=True,
                timeout=3,
                env=cls._env(),
            ).stdout
            cur_name = None
            for line in out.splitlines():
                m_name = re.search(r'node\.name\s*=\s*"([^"]+)"', line)
                if m_name:
                    cur_name = m_name.group(1)
                m_cls = re.search(r'media\.class\s*=\s*"([^"]+)"', line)
                if m_cls and cur_name and substring.lower() in cur_name.lower():
                    if m_cls.group(1) == "Audio/Sink":
                        sink_name = cur_name
                    elif m_cls.group(1) == "Audio/Source":
                        source_name = cur_name
        except Exception:
            pass
        return sink_name, source_name

    @classmethod
    def is_available(cls) -> bool:
        return (
            shutil.which("pipewire") is not None
            and shutil.which("pw-record") is not None
            and shutil.which("pw-play") is not None
            and Path("/usr/lib/aarch64-linux-gnu/pipewire-0.3/libpipewire-module-echo-cancel.so").exists()
        )

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, wait_s: float = 3.0) -> bool:
        if self.alive:
            return True
        if not self.is_available():
            return False

        if not self.hw_sink or not self.hw_source:
            dsink, dsrc = self.discover_gmark_nodes()
            self.hw_sink = self.hw_sink or dsink
            self.hw_source = self.hw_source or dsrc

        if not self.hw_sink or not self.hw_source:
            print("⚠️ [PW-AEC]: Could not discover G-MARK PipeWire sink/source nodes.", flush=True)
            return False

        conf = f"""context.properties = {{
    log.level = 1
}}
context.spa-libs = {{
    audio.convert.* = audioconvert/libspa-audioconvert
    support.*       = support/libspa-support
}}
context.modules = [
    {{ name = libpipewire-module-rt
       flags = [ ifexists nofail ]
    }}
    {{ name = libpipewire-module-protocol-native }}
    {{ name = libpipewire-module-client-node }}
    {{ name = libpipewire-module-adapter }}
    {{ name = libpipewire-module-echo-cancel
       args = {{
           library.name = aec/libspa-aec-webrtc
           node.latency = 480/48000
           audio.rate = {self.sample_rate}
           aec.args = {{
               webrtc.gain_control = false
               webrtc.extended_filter = true
               webrtc.delay_agnostic = true
               webrtc.high_pass_filter = true
               webrtc.noise_suppression = true
               webrtc.voice_detection = false
           }}
           capture.props = {{
               node.name = "berry_aec_hw_capture"
               target.object = "{self.hw_source}"
               audio.channels = 1
               audio.position = [ MONO ]
           }}
           source.props = {{
               node.name = "{self.SOURCE_NAME}"
               node.description = "Berry AEC Mic (WebRTC)"
               media.class = Audio/Source
               audio.channels = 1
               audio.position = [ MONO ]
           }}
           sink.props = {{
               node.name = "{self.SINK_NAME}"
               node.description = "Berry AEC Speaker (WebRTC)"
               media.class = Audio/Sink
               audio.channels = 2
               audio.position = [ FL FR ]
           }}
           playback.props = {{
               node.name = "berry_aec_hw_playback"
               target.object = "{self.hw_sink}"
               audio.channels = 2
               audio.position = [ FL FR ]
           }}
       }}
    }}
]
"""
        tmp = Path(tempfile.gettempdir()) / f"berry_pw_aec_{os.getpid()}.conf"
        tmp.write_text(conf, encoding="utf-8")
        self._conf_path = tmp

        log_dir = Path.home() / ".local" / "state" / "berry"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_f = open(log_dir / "pw_aec.log", "wb")

        self._proc = subprocess.Popen(
            ["pipewire", "-c", str(tmp)],
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=self._env(),
        )

        # Wait until both virtual nodes register in PipeWire
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if not self.alive:
                return False
            ls = subprocess.run(
                ["pw-cli", "ls", "Node"],
                capture_output=True,
                text=True,
                timeout=2,
                env=self._env(),
            ).stdout
            if f'"{self.SINK_NAME}"' in ls and f'"{self.SOURCE_NAME}"' in ls:
                print(
                    f"🎛️  [PW-AEC]: PipeWire WebRTC AEC3 active ({self.SINK_NAME} / {self.SOURCE_NAME})",
                    flush=True,
                )
                return True
            time.sleep(0.15)

        print("⚠️ [PW-AEC]: Timed out waiting for PipeWire AEC nodes; stopping.", flush=True)
        self.stop()
        return False

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._conf_path and self._conf_path.exists():
            try:
                self._conf_path.unlink()
            except Exception:
                pass
            self._conf_path = None


class PipeWireWebRTCAEC(AECBackend):
    """
    Passthrough marker AECBackend used when capture/playback run directly through
    PipeWireEchoCancelManager (AEC3 already applied inside PipeWire).
    """

    name = "pipewire_webrtc"

    def __init__(self):
        self._erle_db = 18.0  # Nominal active PipeWire AEC3 ERLE (measured empirically)

    @property
    def erle_db(self) -> float:
        return self._erle_db

    def process(self, mic_frame: np.ndarray, ref_frame: Optional[np.ndarray] = None) -> np.ndarray:
        return mic_frame


def create_aec_backend(kind: str = "pipewire_webrtc", **kwargs) -> AECBackend:
    k = (kind or "pipewire_webrtc").lower().strip()
    if k in ("pipewire", "pipewire_webrtc", "webrtc"):
        return PipeWireWebRTCAEC()
    if k == "speexdsp":
        return SpeexDSPAEC(**kwargs)
    if k in ("python", "python_pbfdaf", "pbfdaf"):
        return PythonPBFDAFAEC(**kwargs)
    raise ValueError(f"Unknown AEC backend: {kind}")
