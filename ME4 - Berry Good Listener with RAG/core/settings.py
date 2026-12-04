#!/usr/bin/env python3
"""
Persisted Hot-Apply Settings Manager for Berry Good Listener w/ RAG (ME4).
Atomically persists user settings to berry_settings.json and notifies live
subscribers immediately on change.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


VALID_TEXT_MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen")
VALID_AGY_MODELS = (
    "gemini-4-hydrogen",
    "gemini-4-carbon",
    "gemini-4-neon",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
)
VALID_IMAGE_MODELS = (
    "gemini-3.1-flash-lite-image",
    "gemini-3.1-flash-image",
    "gemini-2.5-flash-image",
    "gemini-3-pro-image",
)
VALID_AUDIO_MODELS = ("lyria-3-clip-preview", "lyria-3-pro-preview", "lyria-3.5")
VALID_EFFORT_LEVELS = ("LOW", "MEDIUM", "HIGH")
VALID_LANGUAGE_MODES = ("en_fil", "en_only")
VALID_CODING_BACKENDS = ("agy_cli", "gemini_api")


@dataclass
class BerrySettings:
    # Confirmation & UX
    redundancy_confirmation: bool = True
    live_transcription: bool = True
    wake_word_enabled: bool = True
    dark_mode: bool = False
    language_mode: str = "en_fil"  # "en_fil" (English + Filipino default) | "en_only" (restart-only)

    # Model & Coding Backend dropdowns (Tier 1 cost-conscious defaults)
    coding_backend: str = "agy_cli"  # "agy_cli" (Pro $0 -> Flash fallback) | "gemini_api"
    agy_model: str = "gemini-4-hydrogen"  # Separate model for headless agy CLI (Pro $0)
    coding_model: str = "gemini-3.8-flash"  # Gemini API direct / fallback coding model
    coding_max_tokens: int = 120_000  # Token budget for Gemini API coding tasks (20k - 300k)
    search_model: str = "gemini-3.8-flash"
    rag_model: str = "gemini-3.8-flash"
    image_model: str = "gemini-3.1-flash-lite-image"
    audio_model: str = "lyria-3-clip-preview"
    effort_level: str = "MEDIUM"

    # Live model mode (default without extended thinking)
    live_extended_thinking: bool = False

    # Capability / Tool group toggles
    rag_enabled: bool = True
    maps_grounding: bool = False
    computer_use: bool = False

    # Health check thresholds
    health_warn_rtt_ms: float = 1200.0
    health_warn_kbps: float = 5.0
    health_timeout_s: float = 8.0

    # LCD dashboard configuration (default pages 1-3)
    lcd_pages: list[int] = field(default_factory=lambda: [1, 2, 3])
    lcd_rotate_s: float = 5.0

    # Audio AEC settings (empirically calibrated on G-MARK Micro Go)
    aec_backend: str = "pipewire_webrtc"
    speaker_mixer_pct: int = 45
    mic_mixer_pct: int = 38

    @property
    def live_model_id(self) -> str:
        return (
            "models/gemini-3.8-live-extended-thinking"
            if self.live_extended_thinking
            else "models/gemini-3.8-live"
        )

    def enabled_tool_groups(self, offline: bool = False) -> set[str]:
        """Returns tool groups that should be declared to Gemini for the current mode."""
        if offline:
            return {"core_local", "smart_home", "media", "gpio"}
        groups = {"core", "core_local", "smart_home", "media", "weather", "web_search", "coding", "github", "gpio", "image_gen", "sound_gen"}
        if self.rag_enabled:
            groups.add("rag")
        if self.maps_grounding:
            groups.add("maps")
        if self.computer_use:
            groups.add("computer_use")
        return groups

    def validate(self) -> None:
        if str(self.agy_model).lower() not in VALID_AGY_MODELS:
            self.agy_model = "gemini-4-hydrogen"
        else:
            self.agy_model = str(self.agy_model).lower()
        if self.coding_model not in VALID_TEXT_MODELS:
            self.coding_model = "gemini-3.8-flash"
        if self.search_model not in VALID_TEXT_MODELS:
            self.search_model = "gemini-3.8-flash"
        if self.rag_model not in VALID_TEXT_MODELS:
            self.rag_model = "gemini-3.8-flash"
        if self.image_model not in VALID_IMAGE_MODELS:
            self.image_model = "gemini-3.1-flash-lite-image"
        if self.audio_model not in VALID_AUDIO_MODELS:
            self.audio_model = "lyria-3-clip-preview"
        if str(self.effort_level).upper() not in VALID_EFFORT_LEVELS:
            self.effort_level = "MEDIUM"
        else:
            self.effort_level = str(self.effort_level).upper()
        if str(self.language_mode).lower() not in VALID_LANGUAGE_MODES:
            self.language_mode = "en_fil"
        else:
            self.language_mode = str(self.language_mode).lower()
        if str(self.coding_backend).lower() not in VALID_CODING_BACKENDS:
            self.coding_backend = "agy_cli"
        else:
            self.coding_backend = str(self.coding_backend).lower()
        try:
            self.coding_max_tokens = max(20_000, min(300_000, int(self.coding_max_tokens)))
        except Exception:
            self.coding_max_tokens = 120_000
        pages = [int(p) for p in self.lcd_pages if 1 <= int(p) <= 6]
        self.lcd_pages = pages or [1, 2, 3]


class SettingsManager:
    """Thread-safe persisted settings store with hot-apply listeners."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._listeners: list[Callable[[BerrySettings, set[str]], None]] = []
        self.current = BerrySettings()
        self.load()

    def load(self) -> BerrySettings:
        with self._lock:
            if self.path.exists():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    valid_keys = set(BerrySettings.__dataclass_fields__.keys())
                    filtered = {k: v for k, v in raw.items() if k in valid_keys}
                    self.current = BerrySettings(**filtered)
                    self.current.validate()
                except Exception as exc:
                    print(f"⚠️ [SETTINGS]: Corrupt config ({exc}); using defaults.", flush=True)
                    self.current = BerrySettings()
            else:
                self._save_unlocked()
            return self.current

    def _save_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self.current), indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def subscribe(self, fn: Callable[[BerrySettings, set[str]], None]) -> None:
        self._listeners.append(fn)

    def update(self, patch: dict[str, Any]) -> set[str]:
        """Applies partial settings update atomically and notifies subscribers of changed keys."""
        changed: set[str] = set()
        valid_keys = set(BerrySettings.__dataclass_fields__.keys())
        with self._lock:
            for k, v in (patch or {}).items():
                if k not in valid_keys:
                    continue
                if getattr(self.current, k) != v:
                    setattr(self.current, k, v)
                    changed.add(k)
            self.current.validate()
            if changed:
                self._save_unlocked()
            snap = BerrySettings(**asdict(self.current))

        if changed:
            for fn in list(self._listeners):
                try:
                    fn(snap, changed)
                except Exception as exc:
                    print(f"⚠️ [SETTINGS LISTENER]: {exc}", flush=True)
        return changed

    def reset_defaults(self) -> set[str]:
        """Resets all settings to BerrySettings() defaults, persists, and notifies subscribers."""
        return self.update(asdict(BerrySettings()))

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return asdict(self.current)
