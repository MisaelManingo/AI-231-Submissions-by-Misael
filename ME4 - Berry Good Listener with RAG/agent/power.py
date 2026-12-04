#!/usr/bin/env python3
"""
Power State Machine & Local Wake-Word Spotter (ME4).
Power states:
  - ACTIVE  : Normal full-duplex operation; mic streams to Gemini Live.
  - PAUSED  : Live WebSocket stays open via keepalive, NO mic audio sent to Gemini,
              Berry does not respond. Local keyword spotter runs ONLY in PAUSED state
              (if enabled in settings) listening for "wake up" / "hey berry".
  - STOPPED : Clean full shutdown of assistant, hardware, and overlay.

Wake-word spotter uses Vosk small English model with a tightly constrained grammar
(["wake up", "hey berry", "berry wake up", "[unk]"]) so CPU cost stays minimal and
false wakes are near zero. Runs in its own worker thread and completely stops/unloads
audio processing whenever state != PAUSED.
"""

from __future__ import annotations

import enum
import json
import os
import queue
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional


class PowerState(str, enum.Enum):
    ACTIVE = "active"
    PAUSED = "paused"
    STOPPED = "stopped"


VOSK_SMALL_EN_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
DEFAULT_VOSK_DIR = Path.home() / ".local" / "share" / "berry" / "vosk-model-small-en-us-0.15"
WAKE_GRAMMAR = ["wake up", "hey berry", "berry wake up", "berry", "[unk]"]
WAKE_PHRASES = ("wake up", "hey berry", "berry wake up")


def ensure_vosk_model(model_dir: Path = DEFAULT_VOSK_DIR) -> Optional[Path]:
    """Returns path to local Vosk small-en model, downloading it once if absent."""
    if model_dir.exists() and any(model_dir.iterdir()):
        return model_dir
    try:
        model_dir.parent.mkdir(parents=True, exist_ok=True)
        zip_path = model_dir.parent / "vosk-small-en.zip"
        print(f"⬇️  [WAKE WORD]: Downloading Vosk small-en model (~40 MB) to {model_dir}...", flush=True)
        urllib.request.urlretrieve(VOSK_SMALL_EN_URL, str(zip_path))
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Safe extraction (no path traversal)
            dest = model_dir.parent.resolve()
            for member in zf.namelist():
                target = (dest / member).resolve()
                target.relative_to(dest)
            zf.extractall(dest)
        zip_path.unlink(missing_ok=True)
        if model_dir.exists():
            print("✅ [WAKE WORD]: Vosk model ready.", flush=True)
            return model_dir
    except Exception as exc:
        print(f"⚠️ [WAKE WORD]: Could not download Vosk model ({exc}). Voice wake disabled until available.", flush=True)
    return None


class LocalWakeWordSpotter:
    """
    Tiny local keyword spotter that runs ONLY while Berry is PAUSED.
    Uses Vosk with constrained 4-phrase grammar so Pi 5 CPU cost stays tiny.
    """

    def __init__(
        self,
        on_wake: Callable[[str], None],
        sample_rate: int = 16000,
        model_dir: Path = DEFAULT_VOSK_DIR,
        auto_download: bool = False,
    ):
        self.on_wake = on_wake
        self.sample_rate = sample_rate
        self.model_dir = Path(model_dir)
        self.auto_download = auto_download
        self._model = None
        self._rec = None
        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=40)
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active = False
        self._op_lock = threading.Lock()
        self._ignore_until = 0.0
        # Software gain boost ONLY for Vosk (compensates for G-MARK Mic=38% AEC calibration)
        self.vosk_gain = 3.2

    @property
    def is_running(self) -> bool:
        return self._active and self._thread is not None and self._thread.is_alive()

    def _load_model(self) -> bool:
        if self._model is not None:
            return True
        try:
            import vosk
            vosk.SetLogLevel(-1)
            path = self.model_dir if self.model_dir.exists() else (
                ensure_vosk_model(self.model_dir) if self.auto_download else None
            )
            if path is None or not path.exists():
                return False
            self._model = vosk.Model(str(path))
            return True
        except Exception as exc:
            print(f"⚠️ [WAKE WORD]: Vosk load failed ({exc}).", flush=True)
            return False

    def start(self, grace_s: float = 0.6) -> bool:
        """Activates wake-word listening (called ONLY on entering PAUSED)."""
        with self._op_lock:
            if self._active:
                return True
            if not self._load_model():
                return False
            import vosk
            self._rec = vosk.KaldiRecognizer(self._model, self.sample_rate, json.dumps(WAKE_GRAMMAR))
            self._stop_ev.clear()
            self._ignore_until = time.monotonic() + grace_s
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._active = True
            self._thread = threading.Thread(target=self._loop, name="berry-wake-word", daemon=True)
            self._thread.start()
            print("👂 [WAKE WORD]: Local wake-word spotter active (listening for 'wake up' / 'hey berry').", flush=True)
            return True

    def stop(self) -> None:
        """Immediately suspends wake-word CPU work (called on leaving PAUSED)."""
        with self._op_lock:
            self._active = False
            self._stop_ev.set()
            t, self._thread = self._thread, None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        with self._op_lock:
            self._rec = None

    def feed_audio(self, pcm_16k: bytes) -> None:
        """Non-blocking audio feed from VAD processor when PAUSED (applies Vosk-only gain boost)."""
        if not self._active or time.monotonic() < self._ignore_until:
            return
        try:
            if self.vosk_gain != 1.0 and pcm_16k:
                import numpy as np
                arr = np.frombuffer(pcm_16k, dtype=np.int16).astype(np.float32) * self.vosk_gain
                pcm_16k = np.clip(arr, -32767.0, 32767.0).astype(np.int16).tobytes()
            self._queue.put_nowait(pcm_16k)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(pcm_16k)
            except Exception:
                pass

    def _check_text(self, text: str) -> Optional[str]:
        t = (text or "").strip().lower()
        for phrase in WAKE_PHRASES:
            if phrase in t:
                return phrase
        return None

    def _loop(self) -> None:
        while not self._stop_ev.is_set():
            try:
                chunk = self._queue.get(timeout=0.15)
            except queue.Empty:
                continue
            if not self._active or self._rec is None:
                continue
            try:
                if self._rec.AcceptWaveform(chunk):
                    res = json.loads(self._rec.Result())
                    hit = self._check_text(res.get("text", ""))
                else:
                    part = json.loads(self._rec.PartialResult())
                    hit = self._check_text(part.get("partial", ""))
                if hit:
                    print(f"☀️  [WAKE WORD]: Heard '{hit}' -> waking Berry!", flush=True)
                    self._active = False
                    self._stop_ev.set()
                    try:
                        self.on_wake(hit)
                    except Exception:
                        pass
                    return
            except Exception:
                pass


class PowerController:
    """Coordinates Active / Paused / Stopped transitions across VAD, hardware, IPC, and wake spotter."""

    def __init__(
        self,
        vad_processor=None,
        audio_system=None,
        hw_mgr=None,
        ipc_server=None,
        on_stop: Optional[Callable[[], None]] = None,
        wake_word_enabled: bool = True,
        auto_download_vosk: bool = True,
    ):
        self.state = PowerState.ACTIVE
        self.vad = vad_processor
        self.audio = audio_system
        self.hw_mgr = hw_mgr
        self.ipc = ipc_server
        self.on_stop = on_stop
        self.wake_word_enabled = wake_word_enabled
        self._lock = threading.Lock()
        self.wake_spotter = LocalWakeWordSpotter(
            on_wake=lambda phrase: self.wake(source=f"voice:{phrase}"),
            auto_download=auto_download_vosk,
        )

    def set_wake_word_enabled(self, enabled: bool) -> None:
        self.wake_word_enabled = bool(enabled)
        if self.state == PowerState.PAUSED:
            if self.wake_word_enabled:
                self.wake_spotter.start()
            else:
                self.wake_spotter.stop()

    def pause(self, reason: str = "user") -> PowerState:
        with self._lock:
            if self.state != PowerState.ACTIVE:
                return self.state
            self.state = PowerState.PAUSED
        print(f"😴 [POWER]: Entering PAUSED state ({reason}). Live session kept alive; mic muted.", flush=True)
        if self.audio:
            self.audio.cancel_playback_immediately()
        if self.vad:
            self.vad.set_paused(True)
            self.vad.wake_audio_callback = self.wake_spotter.feed_audio
        if self.wake_word_enabled:
            grace = 2.2 if reason.startswith("voice:") else 0.4
            threading.Thread(
                target=self.wake_spotter.start,
                kwargs={"grace_s": grace},
                daemon=True,
                name="wake-start",
            ).start()
        if self.hw_mgr:
            try:
                if hasattr(self.hw_mgr, "on_sleeping"):
                    self.hw_mgr.on_sleeping()
                else:
                    self.hw_mgr.status_led.set_sleeping()
            except Exception:
                pass
        if self.ipc:
            self.ipc.set_power_state(PowerState.PAUSED.value)
            self.ipc.publish_transcript("ai", "end")
            self.ipc.publish_event("notice", {"text": "Paused (sleep). Say 'wake up' or click Berry to resume."})
        return self.state

    def wake(self, source: str = "ui") -> PowerState:
        with self._lock:
            if self.state != PowerState.PAUSED:
                return self.state
            self.state = PowerState.ACTIVE
        print(f"☀️  [POWER]: Waking to ACTIVE state ({source}).", flush=True)
        self.wake_spotter.stop()
        if self.vad:
            self.vad.wake_audio_callback = None
            self.vad.set_paused(False)
        if self.hw_mgr:
            try:
                if hasattr(self.hw_mgr, "on_wake"):
                    self.hw_mgr.on_wake()
                else:
                    self.hw_mgr.on_idle()
                # Subtle short chirp confirms voice wake immediately
                if source.startswith("voice:"):
                    threading.Thread(
                        target=self.hw_mgr.alarm_timer.buzzer.beep,
                        kwargs={"duration": 0.08},
                        daemon=True,
                    ).start()
            except Exception:
                pass
        if self.ipc:
            self.ipc.set_power_state(PowerState.ACTIVE.value)
            self.ipc.set_state("idle")
            self.ipc.publish_event("notice", {"text": f"Awake and listening! (woken via {source})"})
        return self.state

    def stop(self, reason: str = "ui") -> PowerState:
        with self._lock:
            if self.state == PowerState.STOPPED:
                return self.state
            self.state = PowerState.STOPPED
        print(f"🛑 [POWER]: Entering STOPPED state ({reason}). Shutting down...", flush=True)
        self.wake_spotter.stop()
        if self.vad:
            self.vad.set_paused(True)
        if self.hw_mgr:
            try:
                self.hw_mgr._sleeping = False
                self.hw_mgr.status_led.off()
            except Exception:
                pass
        if self.ipc:
            self.ipc.set_power_state(PowerState.STOPPED.value)
        if self.on_stop:
            try:
                self.on_stop()
            except Exception:
                pass
        return self.state
