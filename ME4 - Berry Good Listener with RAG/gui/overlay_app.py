#!/usr/bin/env python3
"""
Berry Good Listener w/ RAG (ME4) — Offline-First Launcher & Clippy Overlay GUI (PyQt5)

Key features:
- Offline-First Startup (default when double-clicking desktop shortcut):
    * Opens the Berry Control & Workspace window IMMEDIATELY without starting the voice agent.
    * Works 100% offline: inspect past History, stage files/ZIPs into knowledge/, and edit & save
      all Settings directly to berry_settings.json BEFORE launching Berry.
    * Click '▶ Start Berry' in the header to launch the full-duplex voice agent (run_agent.py)
      and connect live over IPC; click '■ Stop Berry' to stop the voice agent while keeping
      the window open, or 'Collapse' to dock to the Clippy Berry mascot.
- Scaled crisply for small 7-inch 1080p monitors (QT_SCALE_FACTOR=1.40 default, ME4_UI_SCALE).
- Separate, non-overlapping User & Berry bubbles locked tightly beside the Berry icon (never
  top-left, auto-sizing height so long text never clips), with clickable links in both Chat
  (QTextBrowser) and Berry's bubble.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Optional

# Apply resolution-aware Qt scaling BEFORE importing/initializing QtWidgets
os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "0")
if "QT_SCALE_FACTOR" not in os.environ:
    if os.getenv("ME4_UI_SCALE"):
        os.environ["QT_SCALE_FACTOR"] = os.environ["ME4_UI_SCALE"]
    else:
        _detected_w = 0
        try:
            _xr = subprocess.run(
                ["xrandr", "--current"],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            _m = re.search(r"(\d+)x(\d+)\s+\d+\.\d+\*", _xr.stdout or "")
            if _m:
                _detected_w = int(_m.group(1))
        except Exception:
            pass
        os.environ["QT_SCALE_FACTOR"] = "1.35" if _detected_w >= 1600 else "1.00"
if os.environ.get("DISPLAY") and not os.environ.get("QT_QPA_PLATFORM"):
    os.environ["QT_QPA_PLATFORM"] = "xcb"

from PyQt5 import QtCore, QtGui, QtWidgets

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent.ipc import DEFAULT_IPC_SOCKET, GUIIPCClient


SETTINGS_PATH = BASE_DIR / "berry_settings.json"
VENV_PYTHON = Path("/home/misael/AI_231_venv/bin/python3")
AGENT_SCRIPT = BASE_DIR / "run_agent.py"
AGENT_LOG_PATH = Path.home() / ".local" / "state" / "berry" / "last_run_me4.log"

HEX_BG = "#FFFFFF"
HEX_BLUSH = "#F9E8ED"
HEX_ROSE = "#E87092"
HEX_RED = "#C51A4A"
HEX_TEAL = "#1E88A8"
HEX_GREEN = "#15803D"
HEX_DARK = "#1A2126"
HEX_MUTED = "#4B5563"
HEX_BORDER = "#F1D4DD"

STATE_COLORS = {
    "idle": QtGui.QColor(HEX_ROSE),
    "listening": QtGui.QColor(HEX_RED),
    "thinking": QtGui.QColor("#5B3FA8"),
    "speaking": QtGui.QColor(HEX_TEAL),
    "paused": QtGui.QColor("#9CA3AF"),
    "stopped": QtGui.QColor("#9CA3AF"),
    "error": QtGui.QColor("#DC2626"),
}

SUPPORTED_KB_EXTS = {".pdf", ".docx", ".pptx", ".md", ".txt", ".csv", ".xlsx", ".png", ".jpg", ".jpeg"}
_URL_RE = re.compile(r"(https?://[^\s<>\"')]+)")


def linkify_html(text: str, link_color: str = HEX_RED) -> str:
    esc = html.escape(text)
    return _URL_RE.sub(rf'<a href="\1" style="color:{link_color}; text-decoration:underline;">\1</a>', esc)


THEME_LIGHT = {
    "dark": False,
    "bg": "#FFFFFF",
    "surface": "#F9E8ED",
    "surface_alt": "#FCEFF3",
    "input_bg": "#FFFFFF",
    "border": "#F1D4DD",
    "text": "#1A2126",
    "muted": "#4B5563",
    "accent": "#C51A4A",
    "accent_hover": "#9F1239",
    "rose": "#E87092",
    "teal": "#1E88A8",
    "green": "#15803D",
    "green_hover": "#166534",
    "link": "#C51A4A",
    "sel_bg": "#F9D6E0",
    "sel_text": "#1A2126",
    "user_bubble_bg": "rgba(249, 232, 237, 248)",
    "berry_bubble_bg": "rgba(255, 255, 255, 250)",
    "dock_active": "#FFFFFF",
    "dock_inactive": "#F3F4F6",
    "btn_text": "#1A2126",
    "btn_hover_bg": "#E87092",
    "btn_hover_text": "#FFFFFF",
}

THEME_DARK = {
    "dark": True,
    "bg": "#13161C",
    "surface": "#1E2430",
    "surface_alt": "#262D3B",
    "input_bg": "#181C24",
    "border": "#364054",
    "text": "#F3F4F6",
    "muted": "#A8B3C5",
    "accent": "#F43F6E",
    "accent_hover": "#E11D48",
    "rose": "#FB7185",
    "teal": "#38BDF8",
    "green": "#16A34A",
    "green_hover": "#15803D",
    "link": "#FF7AA2",
    "sel_bg": "#4A1E33",
    "sel_text": "#FFFFFF",
    "user_bubble_bg": "rgba(42, 22, 33, 250)",
    "berry_bubble_bg": "rgba(20, 25, 34, 250)",
    "dock_active": "#1E2430",
    "dock_inactive": "#111318",
    "btn_text": "#F3F4F6",
    "btn_hover_bg": "#F43F6E",
    "btn_hover_text": "#FFFFFF",
}


def build_stylesheet(t: dict) -> str:
    return f"""
QWidget#ExpandedRoot, QDialog, QMessageBox {{
    background-color: {t['bg']};
    border: 1.5px solid {t['border']};
    border-radius: 14px;
    color: {t['text']};
    font-family: "Roboto Mono", "DejaVu Sans", sans-serif;
    font-size: 12px;
}}
QScrollArea, QScrollArea > QWidget > QWidget {{
    background-color: {t['bg']};
    color: {t['text']};
    border: none;
}}
QTabWidget::pane {{
    border: 1px solid {t['border']};
    border-radius: 8px;
    background: {t['bg']};
    padding: 4px;
}}
QTabBar::tab {{
    background: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['border']};
    border-bottom: none;
    padding: 5px 9px;
    margin-right: 2px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    font-weight: 700;
    font-size: 11px;
}}
QTabBar::tab:selected {{
    background: {t['accent']};
    color: #FFFFFF;
    border-color: {t['accent']};
}}
QPushButton {{
    background-color: {t['surface']};
    color: {t['btn_text']};
    border: 1px solid {t['border']};
    border-radius: 7px;
    padding: 5px 9px;
    font-weight: 700;
    font-size: 11px;
}}
QPushButton:hover {{
    background-color: {t['btn_hover_bg']};
    color: {t['btn_hover_text']};
    border-color: {t['btn_hover_bg']};
}}
QPushButton:disabled {{
    opacity: 0.5;
    color: {t['muted']};
}}
QPushButton#PrimaryBtn {{
    background-color: {t['accent']};
    color: #FFFFFF;
    border: none;
}}
QPushButton#PrimaryBtn:hover {{
    background-color: {t['accent_hover']};
}}
QPushButton#StartBtn {{
    background-color: {t['green']};
    color: #FFFFFF;
    border: none;
}}
QPushButton#StartBtn:hover {{
    background-color: {t['green_hover']};
}}
QPushButton#StopBtn {{
    background-color: {t['accent']};
    color: #FFFFFF;
    border: none;
}}
QPushButton#StopBtn:hover {{
    background-color: {t['accent_hover']};
}}
QPushButton#DangerBtn {{
    background-color: {t['surface']};
    color: {t['accent']};
    border: 1.5px solid {t['accent']};
}}
QPushButton#DangerBtn:hover {{
    background-color: {t['accent']};
    color: #FFFFFF;
}}
QComboBox, QLineEdit, QTextEdit, QTextBrowser, QListWidget {{
    background-color: {t['input_bg']};
    border: 1px solid {t['border']};
    border-radius: 6px;
    padding: 5px;
    color: {t['text']};
    font-size: 12px;
    selection-background-color: {t['sel_bg']};
    selection-color: {t['sel_text']};
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
}}
QComboBox QAbstractItemView {{
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['border']};
    selection-background-color: {t['accent']};
    selection-color: #FFFFFF;
}}
QListWidget::item {{
    padding: 4px 6px;
    border-radius: 4px;
}}
QListWidget::item:selected {{
    background-color: {t['sel_bg']};
    color: {t['sel_text']};
}}
QCheckBox {{
    color: {t['text']};
    font-size: 11.5px;
    spacing: 7px;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1.5px solid {t['border']};
    background: {t['input_bg']};
}}
QCheckBox::indicator:checked {{
    background: {t['accent']};
    border-color: {t['accent']};
}}
QLabel {{
    color: {t['text']};
    font-size: 11.5px;
}}
QProgressBar {{
    border: 1px solid {t['border']};
    border-radius: 5px;
    text-align: center;
    background: {t['surface']};
    color: {t['text']};
    height: 18px;
    font-size: 11px;
    font-weight: 700;
}}
QProgressBar::chunk {{
    background-color: {t['accent']};
    border-radius: 4px;
}}
QMenu {{
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['border']};
    padding: 4px;
}}
QMenu::item:selected {{
    background-color: {t['accent']};
    color: #FFFFFF;
}}
QScrollBar:vertical {{
    background: {t['bg']};
    width: 10px;
    border-radius: 5px;
}}
QScrollBar::handle:vertical {{
    background: {t['border']};
    min-height: 24px;
    border-radius: 5px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
"""


DEFAULT_SETTINGS_DICT = {
    "redundancy_confirmation": True,
    "live_transcription": True,
    "wake_word_enabled": True,
    "dark_mode": False,
    "language_mode": "en_fil",
    "coding_backend": "agy_cli",
    "agy_model": "gemini-4-hydrogen",
    "rag_model": "gemini-3.8-flash",
    "coding_model": "gemini-3.8-flash",
    "coding_max_tokens": 120000,
    "search_model": "gemini-3.8-flash",
    "image_model": "gemini-3.1-flash-lite-image",
    "audio_model": "lyria-3-clip-preview",
    "effort_level": "MEDIUM",
    "live_extended_thinking": False,
    "rag_enabled": True,
    "maps_grounding": False,
    "computer_use": False,
    "lcd_pages": [1, 2, 3],
}

LANGUAGE_MODE_ITEMS = [
    ("English + Filipino (Default)", "en_fil"),
    ("English Only", "en_only"),
]

CODING_BACKEND_ITEMS = [
    ("Antigravity CLI (Pro $0 → Fallback)", "agy_cli"),
    ("Gemini API Direct", "gemini_api"),
]

AGY_MODEL_ITEMS = [
    ("Gemini 4 Hydrogen (Fast, Default)", "gemini-4-hydrogen"),
    ("Gemini 4 Carbon", "gemini-4-carbon"),
    ("Gemini 4 Neon", "gemini-4-neon"),
    ("Claude Sonnet 5.5", "claude-sonnet-5-5"),
    ("Claude Opus 5.5", "claude-opus-5-5"),
]

APP_VERSION = "v4.1 (ME4)"


class NoWheelComboBox(QtWidgets.QComboBox):
    """
    Dropdown that ignores mouse-wheel / trackpad scroll events unless explicitly clicked open,
    forwarding wheel events smoothly to the parent QScrollArea instead of mutating settings.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(10)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    def wheelEvent(self, event: QtGui.QWheelEvent):
        if self.view() is not None and self.view().isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()


class NoWheelSlider(QtWidgets.QSlider):
    """Slider that ignores wheel scroll events so scrolling Settings never mutates values."""

    def __init__(self, orientation=QtCore.Qt.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)

    def wheelEvent(self, event: QtGui.QWheelEvent):
        event.ignore()


def load_settings_disk() -> dict:
    defaults = dict(DEFAULT_SETTINGS_DICT)
    if SETTINGS_PATH.exists():
        try:
            raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                defaults.update(raw)
        except Exception:
            pass
    return defaults


def save_settings_disk(patch: dict) -> dict:
    data = load_settings_disk()
    data.update(patch)
    tmp = SETTINGS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, SETTINGS_PATH)
    return data


def reset_settings_disk() -> dict:
    data = dict(DEFAULT_SETTINGS_DICT)
    tmp = SETTINGS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, SETTINGS_PATH)
    return data


def _rag_disabled_path() -> Path:
    return BASE_DIR / "knowledge" / ".rag_disabled.json"


def load_rag_disabled_disk() -> set[str]:
    p = _rag_disabled_path()
    if not p.exists():
        return set()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return {str(x) for x in raw}
    except Exception:
        pass
    return set()


def save_rag_disabled_disk(disabled: set[str]) -> None:
    p = _rag_disabled_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(disabled), indent=2), encoding="utf-8")
    os.replace(tmp, p)


class OfflineRagWorker(QtCore.QThread):
    """Runs standalone rag.indexer CLI inside ~/AI_231_venv without blocking the Qt UI."""

    finished_json = QtCore.pyqtSignal(dict)

    def __init__(self, cli_args: list[str], parent=None):
        super().__init__(parent)
        self.cli_args = cli_args

    def run(self):
        py_bin = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
        try:
            proc = subprocess.run(
                [py_bin, "-m", "rag.indexer", *self.cli_args],
                cwd=str(BASE_DIR),
                capture_output=True,
                text=True,
                timeout=300,
            )
            lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
            payload = None
            for ln in reversed(lines):
                if ln.startswith("{") and ln.endswith("}"):
                    try:
                        payload = json.loads(ln)
                        break
                    except Exception:
                        pass
            if payload is None:
                err_txt = (proc.stderr or proc.stdout or f"Exit code {proc.returncode}").strip()[:300]
                payload = {"ok": proc.returncode == 0, "offline": False, "error": err_txt}
            self.finished_json.emit(payload)
        except subprocess.TimeoutExpired:
            self.finished_json.emit({"ok": False, "offline": False, "error": "Indexing timed out after 5 minutes."})
        except Exception as exc:
            self.finished_json.emit({"ok": False, "offline": False, "error": str(exc)})


def offline_safe_extract_zip(zip_path: Path, dest_dir: Path) -> int:
    """Stdlib-only safe ZIP extraction into knowledge/ when running offline."""
    dest = dest_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    total_bytes = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > 200:
            raise ValueError("ZIP exceeds 200 file limit.")
        for info in infos:
            if info.is_dir():
                continue
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError(f"Blocked symlink in ZIP: {info.filename}")
            if info.filename.startswith(("/", "\\")) or ".." in Path(info.filename).parts:
                raise ValueError(f"Blocked path traversal in ZIP: {info.filename}")
            target = (dest / info.filename).resolve()
            target.relative_to(dest)
            total_bytes += info.file_size
            if total_bytes > 250 * 1024 * 1024:
                raise ValueError("ZIP exceeds 250 MB uncompressed limit.")
            if any(p.startswith(("__MACOSX", ".")) for p in Path(info.filename).parts):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


STYLESHEET = build_stylesheet(THEME_LIGHT)


def _tint_pixmap_white(pm: QtGui.QPixmap) -> QtGui.QPixmap:
    """Renders a dark monochrome pixmap as pure crisp white while preserving anti-aliased alpha."""
    tinted = QtGui.QPixmap(pm.size())
    tinted.fill(QtCore.Qt.transparent)
    tp = QtGui.QPainter(tinted)
    tp.setRenderHint(QtGui.QPainter.Antialiasing)
    tp.drawPixmap(0, 0, pm)
    tp.setCompositionMode(QtGui.QPainter.CompositionMode_SourceIn)
    tp.fillRect(tinted.rect(), QtGui.QColor("#FFFFFF"))
    tp.end()
    return tinted


def load_berry_pixmap(size: int = 56, dark: bool = False) -> QtGui.QPixmap:
    logo_path = BASE_DIR / "assets" / "logo.svg"
    if logo_path.exists():
        try:
            content = logo_path.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r'base64,([^"\'\s]+)', content)
            if m:
                raw = base64.b64decode(m.group(1))
                img = QtGui.QImage.fromData(raw)
                if not img.isNull():
                    pm = QtGui.QPixmap.fromImage(img).scaled(
                        size, size, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
                    )
                    return _tint_pixmap_white(pm) if dark else pm
            pm = QtGui.QPixmap(str(logo_path))
            if not pm.isNull():
                pm = pm.scaled(size, size, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
                return _tint_pixmap_white(pm) if dark else pm
        except Exception:
            pass
    pm = QtGui.QPixmap(size, size)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setBrush(QtGui.QColor(HEX_RED))
    p.setPen(QtCore.Qt.NoPen)
    p.drawEllipse(4, 4, size - 8, size - 8)
    p.setPen(QtGui.QColor("#FFFFFF"))
    p.setFont(QtGui.QFont("Sans", int(size * 0.4), QtGui.QFont.Bold))
    p.drawText(pm.rect(), QtCore.Qt.AlignCenter, "B")
    p.end()
    return pm


class _SpectrumBarWidget(QtWidgets.QWidget):
    """High-contrast, bouncy 12-band equalizer so the user immediately sees Berry listening."""

    def __init__(self, height: int = 46, parent=None):
        super().__init__(parent)
        self.setFixedHeight(height)
        self.spectrum = [0.0] * 12
        self._display = [0.0] * 12
        self._peaks = [0.0] * 12
        self._phase = 0.0

    def set_spectrum(self, bins: list[float]):
        if len(bins) == 12:
            self.spectrum = list(bins)
            self._phase += 0.35
            for i, raw in enumerate(self.spectrum):
                # Exaggerate movement visually: organic listening floor + boosted voice bounce
                idle_wave = 0.14 + 0.08 * math.sin(self._phase + i * 0.55)
                boosted = min(1.0, max(idle_wave, (raw ** 0.65) * 1.35))
                # Fast attack, smooth decay for punchy animation
                if boosted >= self._display[i]:
                    self._display[i] = 0.78 * boosted + 0.22 * self._display[i]
                else:
                    self._display[i] = 0.32 * boosted + 0.68 * self._display[i]
                # Floating peak-hold cap
                if self._display[i] >= self._peaks[i]:
                    self._peaks[i] = self._display[i]
                else:
                    self._peaks[i] = max(self._display[i], self._peaks[i] - 0.045)
            self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        gap = 5
        bar_w = max(8, (w - gap * 11) // 12)
        total_w = bar_w * 12 + gap * 11
        x0 = max(0, (w - total_w) // 2)
        p.setPen(QtCore.Qt.NoPen)

        for i in range(12):
            bx = x0 + i * (bar_w + gap)
            # Subtle background track so bar travel is super legible
            p.setBrush(QtGui.QColor(232, 112, 146, 38))
            p.drawRoundedRect(bx, 2, bar_w, h - 4, 4, 4)

            val = self._display[i]
            bh = max(6, int(val * (h - 6)))
            by = h - 2 - bh
            grad = QtGui.QLinearGradient(bx, by, bx, h - 2)
            grad.setColorAt(0.0, QtGui.QColor("#FF3B6B" if i % 2 == 0 else "#FF6B9D"))
            grad.setColorAt(0.55, QtGui.QColor(HEX_RED))
            grad.setColorAt(1.0, QtGui.QColor("#8B1134"))
            p.setBrush(grad)
            p.drawRoundedRect(bx, by, bar_w, bh, 4, 4)

            # Peak hold tick
            pk_y = h - 4 - max(6, int(self._peaks[i] * (h - 6)))
            p.setBrush(QtGui.QColor(HEX_RED))
            p.drawRoundedRect(bx, max(1, pk_y), bar_w, 3, 1.5, 1.5)
        p.end()


class UserBubbleWidget(QtWidgets.QWidget):
    """Separate click-through bubble for USER live transcription + 12-bar spectrogram."""

    def __init__(self):
        super().__init__(
            None,
            QtCore.Qt.FramelessWindowHint
            | QtCore.Qt.WindowStaysOnTopHint
            | QtCore.Qt.Tool
            | QtCore.Qt.X11BypassWindowManagerHint
            | QtCore.Qt.WindowDoesNotAcceptFocus
            | QtCore.Qt.WindowTransparentForInput,
        )
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WA_ShowWithoutActivating, True)
        self._bubble_width = 360
        self._max_bubble_h = 200
        self.visible_until = 0.0

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)

        self.card = QtWidgets.QFrame()
        self.card.setStyleSheet(
            f"QFrame {{ background: rgba(249, 232, 237, 246); border: 2px solid {HEX_RED}; border-radius: 12px; }}"
        )
        lay = QtWidgets.QVBoxLayout(self.card)
        lay.setContentsMargins(11, 8, 11, 8)
        lay.setSpacing(5)

        self.hdr = QtWidgets.QLabel("You (live)")
        self.hdr.setStyleSheet(
            f"border: none; background: transparent; color: {HEX_RED}; font-weight: 700; font-size: 10.5px;"
        )
        self.body = QtWidgets.QLabel("")
        self.body.setWordWrap(True)
        self.body.setStyleSheet(
            f"border: none; background: transparent; color: {HEX_DARK}; font-size: 12px;"
        )
        self.spec = _SpectrumBarWidget()
        self.spec.hide()

        lay.addWidget(self.hdr)
        lay.addWidget(self.body)
        lay.addWidget(self.spec)
        outer.addWidget(self.card)
        self.apply_theme(THEME_LIGHT)
        self._was_listening = False
        self._ignored = False
        self.update_viewport_bounds()

    def update_viewport_bounds(self):
        scr = QtWidgets.QApplication.primaryScreen()
        if scr is None:
            return
        avail = scr.availableGeometry()
        self._bubble_width = min(380, max(220, int(avail.width() * 0.45)))
        self._max_bubble_h = min(210, max(120, int(avail.height() * 0.34)))
        self.setFixedWidth(self._bubble_width)

    def apply_theme(self, t: dict):
        self._theme = t
        if getattr(self, "_ignored", False):
            self._apply_ignored_style()
            return
        self.setWindowOpacity(1.0)
        self.card.setStyleSheet(
            f"QFrame {{ background: {t['user_bubble_bg']}; border: 2px solid {t['accent']}; border-radius: 12px; }}"
        )
        self.hdr.setStyleSheet(
            f"border: none; background: transparent; color: {t['link']}; font-weight: 700; font-size: 10.5px;"
        )
        self.body.setStyleSheet(
            f"border: none; background: transparent; color: {t['text']}; font-size: 12px;"
        )

    def _apply_ignored_style(self):
        t = getattr(self, "_theme", THEME_LIGHT)
        self.setWindowOpacity(0.58)
        self.card.setStyleSheet(
            f"QFrame {{ background: {t['user_bubble_bg']}; border: 1.5px dashed {t['muted']}; border-radius: 12px; }}"
        )
        self.hdr.setStyleSheet(
            f"border: none; background: transparent; color: {t['muted']}; font-weight: 700; font-style: italic; font-size: 10.5px;"
        )
        self.body.setStyleSheet(
            f"border: none; background: transparent; color: {t['muted']}; font-style: italic; text-decoration: line-through; font-size: 12px;"
        )

    def _fit_height(self):
        self.update_viewport_bounds()
        self.body.setMaximumHeight(max(60, self._max_bubble_h - 55))
        self.setMinimumHeight(0)
        self.setMaximumHeight(self._max_bubble_h)
        self.adjustSize()

    def clear_for_new_turn(self):
        """Resets previous turn's text and any ignored styling when the user starts speaking again."""
        self._ignored = False
        self.apply_theme(getattr(self, "_theme", THEME_LIGHT))
        self.hdr.setText("You (listening…)")
        self.body.setText("Listening…")
        self._fit_height()

    def mark_ignored(self, hold_s: float = 3.5):
        """Fades, italicizes, and strikes through the bubble when Berry explicitly ignored the speech."""
        self._ignored = True
        self._apply_ignored_style()
        self.hdr.setText("You (ignored)")
        self.spec.hide()
        self.visible_until = time.monotonic() + hold_s
        self._fit_height()
        if not self.isVisible():
            self.show()

    def set_text(self, text: str, is_interim: bool = False, hold_s: float = 5.5):
        clean = (text or "").strip()
        if len(clean) > 360:
            clean = "…" + clean[-358:]
        if self._ignored:
            self._ignored = False
            self.apply_theme(getattr(self, "_theme", THEME_LIGHT))
        self.hdr.setText("You (listening…)" if is_interim else "You")
        self.body.setText(clean or "Listening…")
        self.visible_until = time.monotonic() + hold_s
        self._fit_height()
        if not self.isVisible():
            self.show()

    def set_listening(self, listening: bool, spectrum: list[float]):
        if listening:
            if not self._was_listening:
                self.clear_for_new_turn()
            self._was_listening = True
            self.spec.show()
            self.spec.set_spectrum(spectrum)
            if not self.body.text():
                self.body.setText("Listening…")
            self.visible_until = max(self.visible_until, time.monotonic() + 1.4)
            self._fit_height()
            if not self.isVisible():
                self.show()
        else:
            self._was_listening = False
            if self.spec.isVisible():
                self.spec.hide()
                self._fit_height()
            if self.isVisible() and time.monotonic() > self.visible_until:
                self.hide()


class BerryBubbleWidget(QtWidgets.QWidget):
    """Separate auto-sizing bubble for BERRY replies, notices, and clickable URLs."""

    def __init__(self):
        super().__init__(
            None,
            QtCore.Qt.FramelessWindowHint
            | QtCore.Qt.WindowStaysOnTopHint
            | QtCore.Qt.Tool
            | QtCore.Qt.X11BypassWindowManagerHint
            | QtCore.Qt.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WA_ShowWithoutActivating, True)
        self._bubble_width = 380
        self._max_body_h = 180
        self.visible_until = 0.0

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)

        self.card = QtWidgets.QFrame()
        self.card.setStyleSheet(
            f"QFrame {{ background: rgba(255, 255, 255, 248); border: 2px solid {HEX_TEAL}; border-radius: 12px; }}"
        )
        lay = QtWidgets.QVBoxLayout(self.card)
        lay.setContentsMargins(11, 8, 11, 8)
        lay.setSpacing(5)

        top = QtWidgets.QHBoxLayout()
        self.hdr = QtWidgets.QLabel("Berry")
        self.hdr.setStyleSheet(
            f"border: none; background: transparent; color: {HEX_TEAL}; font-weight: 700; font-size: 10.5px;"
        )
        close_btn = QtWidgets.QPushButton("×")
        close_btn.setFixedSize(22, 22)
        close_btn.setStyleSheet(
            f"QPushButton {{ border: none; background: transparent; color: {HEX_MUTED}; font-size: 15px; padding: 0; }}"
            f"QPushButton:hover {{ color: {HEX_RED}; }}"
        )
        close_btn.clicked.connect(self.hide)
        top.addWidget(self.hdr)
        top.addStretch(1)
        top.addWidget(close_btn)
        lay.addLayout(top)

        self.body = QtWidgets.QTextBrowser()
        self.body.setOpenExternalLinks(True)
        self.body.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.body.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.body.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.body.setStyleSheet(
            f"QTextBrowser {{ background: transparent; border: none; color: {HEX_DARK}; font-size: 12px; }}"
        )
        lay.addWidget(self.body)

        self.link_bar = QtWidgets.QLabel("")
        self.link_bar.setOpenExternalLinks(True)
        self.link_bar.setWordWrap(True)
        self.link_bar.setStyleSheet(
            f"border: none; background: {HEX_BLUSH}; border-radius: 6px; padding: 5px 7px; font-size: 11px;"
        )
        self.link_bar.hide()
        lay.addWidget(self.link_bar)
        outer.addWidget(self.card)
        self._theme = THEME_LIGHT
        self._close_btn = close_btn
        self.apply_theme(THEME_LIGHT)
        self.update_viewport_bounds()

    def update_viewport_bounds(self):
        scr = QtWidgets.QApplication.primaryScreen()
        if scr is None:
            return
        avail = scr.availableGeometry()
        self._bubble_width = min(400, max(230, int(avail.width() * 0.48)))
        self._max_body_h = min(200, max(90, int(avail.height() * 0.32)))
        self.setFixedWidth(self._bubble_width)

    def apply_theme(self, t: dict):
        self._theme = t
        self.card.setStyleSheet(
            f"QFrame {{ background: {t['berry_bubble_bg']}; border: 2px solid {t['teal']}; border-radius: 12px; }}"
        )
        self.hdr.setStyleSheet(
            f"border: none; background: transparent; color: {t['teal']}; font-weight: 700; font-size: 10.5px;"
        )
        self._close_btn.setStyleSheet(
            f"QPushButton {{ border: none; background: transparent; color: {t['muted']}; font-size: 15px; padding: 0; }}"
            f"QPushButton:hover {{ color: {t['accent']}; }}"
        )
        self.body.setStyleSheet(
            f"QTextBrowser {{ background: transparent; border: none; color: {t['text']}; font-size: 12px; }}"
        )
        self.link_bar.setStyleSheet(
            f"border: none; background: {t['surface']}; color: {t['text']}; border-radius: 6px; padding: 5px 7px; font-size: 11px;"
        )

    def _fit_height(self):
        self.update_viewport_bounds()
        doc = self.body.document()
        doc.setTextWidth(max(180, self._bubble_width - 36))
        doc_h = int(doc.size().height()) + 12
        self.body.setFixedHeight(max(36, min(self._max_body_h, doc_h)))
        self.adjustSize()

    def set_text(self, text: str, label: str = "Berry", hold_s: float = 8.0, clear_links: bool = False):
        self.hdr.setText(label)
        self.body.setHtml(linkify_html((text or "").strip(), self._theme["link"]))
        if clear_links:
            self.link_bar.hide()
            self.link_bar.setText("")
        self.visible_until = time.monotonic() + hold_s
        self._fit_height()
        self.body.verticalScrollBar().setValue(self.body.verticalScrollBar().maximum())
        if not self.isVisible():
            self.show()

    def set_links(self, heading: str, links: list[dict], hold_s: float = 20.0):
        if not links:
            return
        parts = []
        lk_col = self._theme["link"]
        for lk in links[:3]:
            url = html.escape(lk.get("url", ""))
            title = html.escape(lk.get("title", url)[:55])
            parts.append(f'<a href="{url}" style="color:{lk_col}; font-weight:700;">↗ {title}</a>')
        self.link_bar.setText(f"<b>{html.escape(heading)}:</b><br>" + "<br>".join(parts))
        self.link_bar.show()
        self.visible_until = max(self.visible_until, time.monotonic() + hold_s)
        self._fit_height()
        if not self.isVisible():
            self.show()

    def check_autohide(self):
        if self.isVisible() and time.monotonic() > self.visible_until:
            self.hide()


class BerryDockWidget(QtWidgets.QWidget):
    """Collapsed always-on-top Clippy-style Berry icon docked at the screen edge."""

    clicked = QtCore.pyqtSignal()
    start_stop_toggled = QtCore.pyqtSignal()
    pause_toggled = QtCore.pyqtSignal()
    quit_requested = QtCore.pyqtSignal()
    moved = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__(
            None,
            QtCore.Qt.FramelessWindowHint
            | QtCore.Qt.WindowStaysOnTopHint
            | QtCore.Qt.Tool
            | QtCore.Qt.X11BypassWindowManagerHint
            | QtCore.Qt.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WA_ShowWithoutActivating, True)
        self.setFixedSize(86, 86)
        self.setCursor(QtCore.Qt.PointingHandCursor)

        self._logo_light = load_berry_pixmap(54, dark=False)
        self._logo_dark = load_berry_pixmap(54, dark=True)
        self.logo = self._logo_light
        self.state = "stopped"
        self.power_state = "stopped"
        self.agent_running = False
        self.level = 0.0
        self.phase = 0.0
        self._theme = THEME_LIGHT
        self._drag_pos: Optional[QtCore.QPoint] = None
        self._dragged = False

    def apply_theme(self, t: dict):
        self._theme = t
        self.logo = self._logo_dark if (t.get("bg") == THEME_DARK["bg"]) else self._logo_light
        self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        st_key = self.state if self.agent_running else "stopped"
        ring_color = STATE_COLORS.get(st_key, QtGui.QColor(HEX_ROSE))

        pulse = 0.0
        if self.agent_running:
            if self.state in ("listening", "speaking"):
                pulse = 5.0 * min(1.0, self.level * 2.5) + 1.5 * math.sin(self.phase * 2.2)
            elif self.state == "thinking":
                pulse = 2.5 * (0.5 + 0.5 * math.sin(self.phase * 1.6))
            elif self.state == "error":
                pulse = 3.0 * abs(math.sin(self.phase * 3.0))

        outer_r = 35.0 + pulse
        glow = QtGui.QColor(ring_color)
        glow.setAlpha(75 if (self.agent_running and self.power_state != "paused") else 35)
        p.setBrush(glow)
        p.setPen(QtCore.Qt.NoPen)
        p.drawEllipse(QtCore.QPointF(cx, cy), outer_r, outer_r)

        bg_fill = self._theme["dock_active"] if (self.agent_running and self.power_state != "paused") else self._theme["dock_inactive"]
        p.setBrush(QtGui.QColor(bg_fill))
        p.setPen(QtGui.QPen(ring_color, 2.8))
        p.drawEllipse(QtCore.QPointF(cx, cy), 32.0, 32.0)

        if not self.agent_running or self.power_state == "paused":
            p.setOpacity(0.55)
        lx = int(cx - self.logo.width() / 2)
        ly = int(cy - self.logo.height() / 2)
        p.drawPixmap(lx, ly, self.logo)
        p.setOpacity(1.0)

        badge = "OFF" if not self.agent_running else ("Zzz" if self.power_state == "paused" else "")
        if badge:
            p.setBrush(QtGui.QColor("#6B7280"))
            p.setPen(QtCore.Qt.NoPen)
            p.drawRoundedRect(self.width() - 34, 4, 30, 17, 6, 6)
            p.setPen(QtGui.QColor("#FFFFFF"))
            p.setFont(QtGui.QFont("Sans", 8, QtGui.QFont.Bold))
            p.drawText(QtCore.QRect(self.width() - 34, 4, 30, 17), QtCore.Qt.AlignCenter, badge)
        p.end()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self._drag_pos = event.globalPos() - self.frameGeometry().topLeft()
            self._dragged = False
        elif event.button() == QtCore.Qt.RightButton:
            menu = QtWidgets.QMenu(self)
            a_open = menu.addAction("Open / Hide Window")
            a_run = menu.addAction("Stop Berry Agent" if self.agent_running else "Start Berry Agent")
            a_pause = None
            if self.agent_running:
                a_pause = menu.addAction("Wake Berry" if self.power_state == "paused" else "Sleep Berry")
            menu.addSeparator()
            a_quit = menu.addAction("Quit App Completely")
            chosen = menu.exec_(event.globalPos())
            if chosen == a_open:
                self.clicked.emit()
            elif chosen == a_run:
                self.start_stop_toggled.emit()
            elif a_pause is not None and chosen == a_pause:
                self.pause_toggled.emit()
            elif chosen == a_quit:
                self.quit_requested.emit()

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and (event.buttons() & QtCore.Qt.LeftButton):
            new_pos = event.globalPos() - self._drag_pos
            if (new_pos - self.pos()).manhattanLength() > 5:
                self._dragged = True
            self.move(new_pos)
            self.moved.emit()

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            was_drag = self._dragged
            self._drag_pos = None
            self._dragged = False
            if not was_drag:
                self.clicked.emit()


class ExpandedPanelWindow(QtWidgets.QWidget):
    """Offline-capable Berry Control & Workspace Window sized crisply for a 7-inch monitor."""

    def __init__(self, controller):
        super().__init__(None, QtCore.Qt.Window | QtCore.Qt.WindowStaysOnTopHint)
        self.setObjectName("ExpandedRoot")
        self.setWindowTitle("Berry Good Listener w/ RAG")
        self.ctrl = controller
        self._suppress_settings_emit = False
        self._theme = THEME_LIGHT
        self._chat_entries: list[tuple] = []
        self._pending_ignore_until: float = 0.0

        # Compact viewport-responsive startup geometry that always fits inside 7-inch displays
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        max_w = max(320, screen.width() - 20)
        max_h = max(280, screen.height() - 36)
        w = min(620, max_w, max(380, int(screen.width() * 0.76)))
        h = min(540, max_h, max(320, int(screen.height() * 0.84)))
        self.setMinimumSize(min(360, max_w), min(300, max_h))
        self.resize(w, h)
        self._build_ui()
        # Load saved settings directly from disk so offline pre-launch editing works immediately
        self.apply_settings_from_agent(load_settings_disk())

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Responsive 2-row Header (prevents horizontal clipping on lower-resolution 7-inch screens)
        hdr_top = QtWidgets.QHBoxLayout()
        hdr_top.setSpacing(8)
        self.header_logo_lbl = QtWidgets.QLabel()
        self.header_logo_lbl.setPixmap(load_berry_pixmap(28, dark=False))
        self.header_logo_lbl.setFixedSize(30, 30)
        hdr_top.addWidget(self.header_logo_lbl)

        title_box = QtWidgets.QVBoxLayout()
        title_box.setSpacing(1)
        self.title_lbl = QtWidgets.QLabel("Berry Good Listener w/ RAG")
        self.title_lbl.setStyleSheet(f"font-size: 13.5px; font-weight: 700; color: {HEX_RED};")
        self.title_lbl.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.status_lbl = QtWidgets.QLabel("Agent: Stopped (Offline Dashboard)")
        self.status_lbl.setStyleSheet(f"font-size: 10.5px; color: {HEX_MUTED};")
        self.status_lbl.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        title_box.addWidget(self.title_lbl)
        title_box.addWidget(self.status_lbl)
        hdr_top.addLayout(title_box, 1)

        dir_icon = self.style().standardIcon(QtWidgets.QStyle.SP_DirOpenIcon)
        self.btn_open_ws = QtWidgets.QPushButton("Workspace")
        self.btn_open_ws.setIcon(dir_icon)
        self.btn_open_ws.setToolTip("Open Berry's workspace/ folder")
        self.btn_open_ws.clicked.connect(lambda: self._open_folder(BASE_DIR / "workspace"))
        self.btn_open_kb = QtWidgets.QPushButton("Knowledge")
        self.btn_open_kb.setIcon(dir_icon)
        self.btn_open_kb.setToolTip("Open Berry's knowledge/ folder")
        self.btn_open_kb.clicked.connect(lambda: self._open_folder(BASE_DIR / "knowledge"))
        hdr_top.addWidget(self.btn_open_ws)
        hdr_top.addWidget(self.btn_open_kb)
        root.addLayout(hdr_top)

        hdr_btns = QtWidgets.QHBoxLayout()
        hdr_btns.setSpacing(6)
        self.btn_start_stop = QtWidgets.QPushButton("▶ Start Berry")
        self.btn_start_stop.setObjectName("StartBtn")
        self.btn_start_stop.clicked.connect(self.ctrl.toggle_agent_process)

        self.btn_pause = QtWidgets.QPushButton("Sleep")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(lambda: self.ctrl.send_cmd("toggle_pause"))

        self.btn_hide = QtWidgets.QPushButton("Dock")
        self.btn_hide.clicked.connect(self.hide)

        self.btn_quit = QtWidgets.QPushButton("Quit")
        self.btn_quit.setObjectName("StopBtn")
        self.btn_quit.clicked.connect(self.ctrl.quit_all)

        hdr_btns.addWidget(self.btn_start_stop, 2)
        hdr_btns.addWidget(self.btn_pause, 1)
        hdr_btns.addWidget(self.btn_hide, 1)
        hdr_btns.addWidget(self.btn_quit, 1)
        root.addLayout(hdr_btns)

        # Tabs (compact titles + scroll buttons so all 6 tabs fit cleanly on any viewport)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(QtCore.Qt.ElideRight)
        self.tabs.addTab(self._build_chat_tab(), "Chat")
        self.tabs.addTab(self._build_knowledge_tab(), "RAG")
        self.tabs.addTab(self._build_settings_tab(), "Settings")
        self.tabs.addTab(self._build_history_tab(), "History")
        self.tabs.addTab(self._build_tasks_tab(), "Tasks")
        self.tabs.addTab(self._build_about_tab(), "About")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        root.addWidget(self.tabs, 1)

        # Footer telemetry bar
        ftr = QtWidgets.QHBoxLayout()
        self.cost_lbl = QtWidgets.QLabel("Session: 0 tok | $0.0000")
        self.cost_lbl.setStyleSheet(f"font-size: 10.5px; color: {HEX_MUTED};")
        self.cost_lbl.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.health_lbl = QtWidgets.QLabel("Standby (Offline)")
        self.health_lbl.setStyleSheet(f"font-size: 10.5px; color: {HEX_MUTED};")
        ftr.addWidget(self.cost_lbl, 1)
        ftr.addWidget(self.health_lbl)
        root.addLayout(ftr)

    def set_agent_running_ui(self, running: bool, state: str = "idle", power_state: str = "active"):
        if running:
            self.btn_start_stop.setText("■ Stop Berry")
            self.btn_start_stop.setObjectName("StopBtn")
            self.btn_pause.setEnabled(True)
            self.btn_pause.setText("Wake" if power_state == "paused" else "Sleep")
            self.status_lbl.setText(f"Agent: Running — {state} ({power_state})")
        else:
            self.btn_start_stop.setText("▶ Start Berry")
            self.btn_start_stop.setObjectName("StartBtn")
            self.btn_pause.setEnabled(False)
            self.btn_pause.setText("Sleep")
            self.status_lbl.setText("Agent: Stopped (Offline Dashboard — edit Settings/RAG before starting)")
            self.health_lbl.setText("Standby (Offline Ready)")
        # Re-polish button QSS after dynamic objectName swap
        self.btn_start_stop.style().unpolish(self.btn_start_stop)
        self.btn_start_stop.style().polish(self.btn_start_stop)

    def _build_chat_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.chat_view = QtWidgets.QTextBrowser()
        self.chat_view.setOpenExternalLinks(True)
        self.chat_view.setHtml(
            f'<p style="color:{HEX_MUTED};"><b>Offline Launcher Ready.</b> You can configure <b>Settings</b>, '
            f'stage PDFs/ZIPs in <b>Knowledge (RAG)</b>, or read past <b>History</b> offline. '
            f'Click <b style="color:{HEX_GREEN};">▶ Start Berry</b> above whenever you are ready to talk.</p>'
        )
        lay.addWidget(self.chat_view, 1)

        self.citation_box = QtWidgets.QLabel("")
        self.citation_box.setWordWrap(True)
        self.citation_box.setStyleSheet(
            f"background: {HEX_BLUSH}; border-radius: 6px; padding: 6px; font-size: 11px; color: {HEX_DARK};"
        )
        self.citation_box.hide()
        lay.addWidget(self.citation_box)

        self.img_preview = QtWidgets.QLabel()
        self.img_preview.setAlignment(QtCore.Qt.AlignCenter)
        self.img_preview.hide()
        lay.addWidget(self.img_preview)

        self.chat_spec = _SpectrumBarWidget(height=34)
        self.chat_spec.hide()
        lay.addWidget(self.chat_spec)

        # Typed prompt input bar (sends text directly into Gemini Live)
        inp_row = QtWidgets.QHBoxLayout()
        self.chat_input = QtWidgets.QLineEdit()
        self.chat_input.setPlaceholderText("Type a prompt for Berry and press Enter (when Berry is running)...")
        self.chat_input.returnPressed.connect(self._send_chat_text)
        self.btn_chat_send = QtWidgets.QPushButton("Send")
        self.btn_chat_send.setObjectName("PrimaryBtn")
        self.btn_chat_send.clicked.connect(self._send_chat_text)
        inp_row.addWidget(self.chat_input, 1)
        inp_row.addWidget(self.btn_chat_send)
        lay.addLayout(inp_row)
        return w

    def _send_chat_text(self):
        txt = self.chat_input.text().strip()
        if not txt:
            return
        if not self.ctrl.is_agent_connected():
            self.chat_view.append(
                f'<p style="color:{HEX_MUTED}; margin:4px 0;"><i>Berry is not running yet. '
                f'Click <b style="color:{HEX_GREEN};">▶ Start Berry</b> above first to send a live prompt.</i></p>'
            )
            return
        self.chat_input.clear()
        self.append_chat("user", txt)
        self.ctrl.user_bubble.set_text(txt, is_interim=False, hold_s=6.0)
        self.ctrl.send_cmd("send_text", text=txt)

    def _build_history_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QHBoxLayout()
        btn_del_hist = QtWidgets.QPushButton("🗑 Delete Selected")
        btn_del_hist.setObjectName("DangerBtn")
        btn_del_hist.clicked.connect(self._delete_selected_history)
        btn_ref = QtWidgets.QPushButton("Refresh")
        btn_ref.clicked.connect(self.refresh_history)
        top.addWidget(QtWidgets.QLabel("Past Conversations"))
        top.addStretch(1)
        top.addWidget(btn_del_hist)
        top.addWidget(btn_ref)
        lay.addLayout(top)

        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.hist_list = QtWidgets.QListWidget()
        self.hist_list.currentItemChanged.connect(self._on_history_selected)
        self.hist_view = QtWidgets.QTextBrowser()
        self.hist_view.setOpenExternalLinks(True)
        split.addWidget(self.hist_list)
        split.addWidget(self.hist_view)
        split.setSizes([140, 320])
        lay.addWidget(split, 1)
        self.refresh_history()
        return w

    def _build_tasks_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.task_list = QtWidgets.QListWidget()
        lay.addWidget(self.task_list, 1)
        t_btns = QtWidgets.QHBoxLayout()
        btn_open_ws = QtWidgets.QPushButton("Open Workspace")
        btn_open_ws.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_DirOpenIcon))
        btn_open_ws.setToolTip("Open workspace/ folder in file manager")
        btn_open_ws.clicked.connect(lambda: self._open_folder(BASE_DIR / "workspace"))
        btn_cancel = QtWidgets.QPushButton("Cancel Selected Task")
        btn_cancel.clicked.connect(self._cancel_selected_task)
        t_btns.addWidget(btn_open_ws)
        t_btns.addStretch(1)
        t_btns.addWidget(btn_cancel)
        lay.addLayout(t_btns)
        return w

    def _build_knowledge_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self._suppress_kb_emit = False
        self._rag_worker: Optional[OfflineRagWorker] = None

        btns = QtWidgets.QHBoxLayout()
        btns.setSpacing(5)
        b_files = QtWidgets.QPushButton("+ Files")
        b_files.setToolTip("Add documents to knowledge/")
        b_files.clicked.connect(self._pick_files)
        b_zip = QtWidgets.QPushButton("+ ZIP")
        b_zip.setToolTip("Import ZIP archive safely into knowledge/")
        b_zip.clicked.connect(self._pick_zip)
        self.btn_index_now = QtWidgets.QPushButton("⚡ Index")
        self.btn_index_now.setObjectName("PrimaryBtn")
        self.btn_index_now.setToolTip("Index new/changed documents into Gemini File Search right now (works before starting Berry)")
        self.btn_index_now.clicked.connect(self._index_now)
        b_ref = QtWidgets.QPushButton("↻")
        b_ref.setToolTip("Refresh document list")
        b_ref.clicked.connect(self.refresh_knowledge)
        b_open_kb = QtWidgets.QPushButton("Folder")
        b_open_kb.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_DirOpenIcon))
        b_open_kb.setToolTip("Open knowledge/ folder in file manager")
        b_open_kb.clicked.connect(lambda: self._open_folder(BASE_DIR / "knowledge"))
        btns.addWidget(b_files)
        btns.addWidget(b_zip)
        btns.addWidget(self.btn_index_now)
        btns.addStretch(1)
        btns.addWidget(b_open_kb)
        btns.addWidget(b_ref)
        lay.addLayout(btns)

        self.rag_prog = QtWidgets.QProgressBar()
        self.rag_prog.setFormat("Ready (click ⚡ Index or auto-index on Start Berry)")
        self.rag_prog.setValue(0)
        lay.addWidget(self.rag_prog)

        row2 = QtWidgets.QHBoxLayout()
        self.kb_hint = QtWidgets.QLabel("☑ Included in RAG  ☐ Disabled (kept on disk)")
        self.kb_hint.setWordWrap(True)
        self.kb_hint.setStyleSheet(f"color: {HEX_MUTED}; font-size: 10px;")
        self.btn_del_doc = QtWidgets.QPushButton("🗑 Delete")
        self.btn_del_doc.setObjectName("DangerBtn")
        self.btn_del_doc.setToolTip("Permanently remove the selected file from knowledge/ and RAG index")
        self.btn_del_doc.clicked.connect(self._delete_selected_doc)
        row2.addWidget(self.kb_hint, 1)
        row2.addWidget(self.btn_del_doc)
        lay.addLayout(row2)

        self.kb_list = QtWidgets.QListWidget()
        self.kb_list.itemChanged.connect(self._on_kb_item_changed)
        lay.addWidget(self.kb_list, 1)
        self.refresh_knowledge()
        return w

    def _build_settings_tab(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        inner = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(inner)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)
        form.setContentsMargins(6, 6, 6, 6)
        form.setSpacing(7)

        self.settings_banner = QtWidgets.QLabel(
            "Settings save immediately to berry_settings.json (works offline before starting Berry)."
        )
        self.settings_banner.setWordWrap(True)
        self.settings_banner.setStyleSheet(
            f"background: {HEX_BLUSH}; color: {HEX_DARK}; border-radius: 6px; padding: 6px; font-size: 11px;"
        )
        form.addRow(self.settings_banner)

        self.lbl_rt = QtWidgets.QLabel("— Instant (Real-Time, No Interruption) —")
        self.lbl_rt.setWordWrap(True)
        self.lbl_rt.setStyleSheet(f"color: {HEX_TEAL}; font-weight: 700; margin-top: 4px;")
        form.addRow(self.lbl_rt)

        self.s_dark = QtWidgets.QCheckBox("🌙 Dark Mode (updates live)")
        self.s_confirm = QtWidgets.QCheckBox("Confirm high-impact actions (repo/push/code/image)")
        self.s_transcribe = QtWidgets.QCheckBox("Live transcription (Gemini Transcribe)")
        self.s_wake = QtWidgets.QCheckBox("Voice 'wake up' spotter while sleeping")

        self.s_coding_backend = NoWheelComboBox()
        for label, val in CODING_BACKEND_ITEMS:
            self.s_coding_backend.addItem(label, val)

        self.s_agy_model = NoWheelComboBox()
        for label, val in AGY_MODEL_ITEMS:
            self.s_agy_model.addItem(label, val)

        self.s_rag_model = NoWheelComboBox()
        self.s_rag_model.addItems(["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"])
        self.s_coding_model = NoWheelComboBox()
        self.s_coding_model.addItems(["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"])
        self.s_search_model = NoWheelComboBox()
        self.s_search_model.addItems(["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"])
        self.s_image_model = NoWheelComboBox()
        self.s_image_model.addItems([
            "gemini-3.1-flash-lite-image",
            "gemini-3.1-flash-image",
            "gemini-2.5-flash-image",
            "gemini-3-pro-image",
        ])
        self.s_audio_model = NoWheelComboBox()
        self.s_audio_model.addItems(["lyria-3-clip-preview", "lyria-3-pro-preview", "lyria-3.5"])
        self.s_effort = NoWheelComboBox()
        self.s_effort.addItems(["LOW", "MEDIUM", "HIGH"])

        form.addRow(self.s_dark)
        form.addRow(self.s_confirm)
        form.addRow(self.s_transcribe)
        form.addRow(self.s_wake)
        form.addRow("Coding Backend (live):", self.s_coding_backend)
        form.addRow("AGY CLI Model (Pro $0):", self.s_agy_model)
        form.addRow("RAG Model (live):", self.s_rag_model)
        form.addRow("Coding Fallback Model:", self.s_coding_model)

        tok_row = QtWidgets.QHBoxLayout()
        tok_row.setSpacing(6)
        self.s_coding_tokens = NoWheelSlider(QtCore.Qt.Horizontal)
        self.s_coding_tokens.setRange(20, 300)  # in thousands of tokens (20k..300k)
        self.s_coding_tokens.setSingleStep(10)
        self.s_coding_tokens.setPageStep(20)
        self.s_coding_tokens.setValue(120)
        self.s_coding_tokens_lbl = QtWidgets.QLabel("120k")
        self.s_coding_tokens_lbl.setMinimumWidth(38)
        self.s_coding_tokens.valueChanged.connect(
            lambda v: self.s_coding_tokens_lbl.setText(f"{int(v)}k")
        )
        self.s_coding_tokens.sliderReleased.connect(self._emit_settings)
        self.s_coding_tokens.valueChanged.connect(self._on_coding_tokens_changed)
        tok_row.addWidget(self.s_coding_tokens, 1)
        tok_row.addWidget(self.s_coding_tokens_lbl)
        form.addRow("Coding Token Limit:", tok_row)

        form.addRow("Web Search Model:", self.s_search_model)
        form.addRow("Image Gen Model:", self.s_image_model)
        form.addRow("Audio Gen Model:", self.s_audio_model)
        form.addRow("Effort / Thinking:", self.s_effort)

        lcd_grid = QtWidgets.QGridLayout()
        lcd_grid.setSpacing(4)
        self.s_lcd_checks = {}
        labels = {1: "1:Git", 2: "2:Task", 3: "3:Berry", 4: "4:Pi", 5: "5:RAG", 6: "6:Cost"}
        for idx, (pid, lbl) in enumerate(labels.items()):
            cb = QtWidgets.QCheckBox(lbl)
            cb.stateChanged.connect(self._emit_settings)
            self.s_lcd_checks[pid] = cb
            lcd_grid.addWidget(cb, idx // 3, idx % 3)
        form.addRow("LCD Pages:", lcd_grid)

        self.lbl_live = QtWidgets.QLabel("— Live Session Settings (Auto-Reconnects ~1s) —")
        self.lbl_live.setWordWrap(True)
        self.lbl_live.setStyleSheet(f"color: {HEX_RED}; font-weight: 700; margin-top: 6px;")
        form.addRow(self.lbl_live)

        self.s_live_think = QtWidgets.QCheckBox("3.8 Live Extended Thinking (reconnects Live)")
        self.s_rag = QtWidgets.QCheckBox("RAG with Gemini File Search (reconnects Live)")
        self.s_maps = QtWidgets.QCheckBox("Google Maps Grounding (reconnects Live)")
        self.s_cu = QtWidgets.QCheckBox("Computer Use screen control (reconnects Live)")

        form.addRow(self.s_live_think)
        form.addRow(self.s_rag)
        form.addRow(self.s_maps)
        form.addRow(self.s_cu)

        self.lbl_restart = QtWidgets.QLabel("— Restart-Only Settings (Applies on Next Start Berry) —")
        self.lbl_restart.setWordWrap(True)
        self.lbl_restart.setStyleSheet(f"color: {HEX_MUTED}; font-weight: 700; margin-top: 6px;")
        form.addRow(self.lbl_restart)

        self.s_language_mode = NoWheelComboBox()
        for label, val in LANGUAGE_MODE_ITEMS:
            self.s_language_mode.addItem(label, val)
        form.addRow("Agent Language Mode:", self.s_language_mode)

        for cb in (self.s_dark, self.s_confirm, self.s_transcribe, self.s_live_think, self.s_rag, self.s_maps, self.s_cu, self.s_wake):
            cb.stateChanged.connect(self._emit_settings)
        for combo in (
            self.s_coding_backend,
            self.s_agy_model,
            self.s_rag_model,
            self.s_coding_model,
            self.s_search_model,
            self.s_image_model,
            self.s_audio_model,
            self.s_effort,
            self.s_language_mode,
        ):
            combo.currentIndexChanged.connect(self._emit_settings)

        btn_reset = QtWidgets.QPushButton("↺ Reset All Settings to Defaults")
        btn_reset.setObjectName("DangerBtn")
        btn_reset.clicked.connect(self._reset_all_settings)
        form.addRow(btn_reset)

        scroll.setWidget(inner)
        return scroll

    def _build_about_tab(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        inner = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(inner)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        # Header Card
        self.about_hdr_card = QtWidgets.QFrame()
        hdr_lay = QtWidgets.QHBoxLayout(self.about_hdr_card)
        hdr_lay.setContentsMargins(10, 8, 10, 8)
        hdr_lay.setSpacing(10)
        self.about_logo_lbl = QtWidgets.QLabel()
        self.about_logo_lbl.setPixmap(load_berry_pixmap(42, dark=False))
        self.about_logo_lbl.setFixedSize(44, 44)
        hdr_lay.addWidget(self.about_logo_lbl)
        tbox = QtWidgets.QVBoxLayout()
        tbox.setSpacing(2)
        self.about_name_lbl = QtWidgets.QLabel(f"Berry Good Listener w/ RAG — {APP_VERSION}")
        self.about_sub_lbl = QtWidgets.QLabel(
            "Full-Duplex Raspberry Pi 5 Voice, Multimodal RAG & Dev Assistant"
        )
        self.about_sub_lbl.setWordWrap(True)
        tbox.addWidget(self.about_name_lbl)
        tbox.addWidget(self.about_sub_lbl)
        hdr_lay.addLayout(tbox, 1)
        lay.addWidget(self.about_hdr_card)

        # Powered by Google Card
        self.about_google_card = QtWidgets.QFrame()
        g_lay = QtWidgets.QVBoxLayout(self.about_google_card)
        g_lay.setContentsMargins(10, 8, 10, 8)
        g_lay.setSpacing(4)
        self.about_google_title = QtWidgets.QLabel("✨ Powered by Google")
        self.about_google_body = QtWidgets.QLabel(
            "Built on Google AI & Cloud APIs: Gemini 3.8 Live (full-duplex voice), "
            "Gemini 3.8 Flash / 3.5 Flash Lite / 4 Hydrogen, Gemini File Search & "
            "gemini-embedding-2 (multimodal RAG), Antigravity CLI (agy), Gemini 3.5 "
            "Transcribe Live, Nano Banana 2 Lite, Lyria 3, Google Cloud Geolocation & "
            "Weather APIs, and Google Maps Grounding."
        )
        self.about_google_body.setWordWrap(True)
        g_lay.addWidget(self.about_google_title)
        g_lay.addWidget(self.about_google_body)
        lay.addWidget(self.about_google_card)

        # Active Model Stack Card (dynamically refreshed from Settings)
        self.about_stack_card = QtWidgets.QFrame()
        s_lay = QtWidgets.QVBoxLayout(self.about_stack_card)
        s_lay.setContentsMargins(10, 8, 10, 8)
        s_lay.setSpacing(4)
        self.about_stack_title = QtWidgets.QLabel("Active Model & Runtime Stack")
        self.about_stack_lbl = QtWidgets.QLabel("")
        self.about_stack_lbl.setWordWrap(True)
        s_lay.addWidget(self.about_stack_title)
        s_lay.addWidget(self.about_stack_lbl)
        lay.addWidget(self.about_stack_card)

        # Architecture Overview Card
        self.about_arch_card = QtWidgets.QFrame()
        a_lay = QtWidgets.QVBoxLayout(self.about_arch_card)
        a_lay.setContentsMargins(10, 8, 10, 8)
        a_lay.setSpacing(4)
        self.about_arch_title = QtWidgets.QLabel("Architecture Overview")
        self.about_arch_body = QtWidgets.QLabel(
            "• Full-duplex audio: G-MARK Micro Go + PipeWire WebRTC AEC3 (38.5 dB ERLE) "
            "& strict local Silero VAD gating + pre-recorded local WAV filler bank.\n"
            "• Decoupled UI: Offline-first PyQt5 launcher & Clippy overlay connected to "
            "the voice runtime over a non-blocking Unix IPC socket.\n"
            "• Multimodal RAG: SHA-256 manifest, LibreOffice PDF conversion, downscaled "
            "embedded image indexing, and local read-only pandas table analysis.\n"
            "• Safe Dev & Hardware: Headless Antigravity CLI (Pro $0 → Flash fallback), "
            "realpath workspace sandbox, safe gh CLI, 6-page I2C LCD, and allowlisted GPIO."
        )
        self.about_arch_body.setWordWrap(True)
        a_lay.addWidget(self.about_arch_title)
        a_lay.addWidget(self.about_arch_body)
        lay.addWidget(self.about_arch_card)

        # Developer & Course Credits Card
        self.about_credits_card = QtWidgets.QFrame()
        c_lay = QtWidgets.QVBoxLayout(self.about_credits_card)
        c_lay.setContentsMargins(10, 8, 10, 8)
        c_lay.setSpacing(4)
        self.about_credits_title = QtWidgets.QLabel("Developer & Course Credits")
        self.about_credits_body = QtWidgets.QLabel(
            "Developer: Misael Andre D. Maningo\n"
            "Course: AI 231 — MEng AI, University of the Philippines Diliman\n"
            "Open-Source Stack: Pipecat, PipeWire WebRTC AEC3, Silero VAD, Vosk, PyQt5, pandas, PyMuPDF."
        )
        self.about_credits_body.setWordWrap(True)
        c_lay.addWidget(self.about_credits_title)
        c_lay.addWidget(self.about_credits_body)
        lay.addWidget(self.about_credits_card)
        lay.addStretch(1)

        scroll.setWidget(inner)
        return scroll

    def _refresh_about_stack(self, cfg: dict):
        if not hasattr(self, "about_stack_lbl"):
            return
        live_m = "gemini-3.8-live-extended-thinking" if cfg.get("live_extended_thinking") else "gemini-3.8-live"
        lang_lbl = "English Only" if cfg.get("language_mode") == "en_only" else "English + Filipino (Default)"
        cb_lbl = "Antigravity CLI (Pro $0 → Flash)" if cfg.get("coding_backend", "agy_cli") == "agy_cli" else "Gemini API Direct"
        self.about_stack_lbl.setText(
            f"• Live Voice: {live_m} (Voice: Kore)\n"
            f"• Language Mode: {lang_lbl} (restart-only)\n"
            f"• RAG: {cfg.get('rag_model', 'gemini-3.8-flash')} + models/gemini-embedding-2\n"
            f"• Coding: {cb_lbl} | AGY: {cfg.get('agy_model', 'gemini-4-hydrogen')} | Fallback: {cfg.get('coding_model', 'gemini-3.8-flash')} ({int(cfg.get('coding_max_tokens', 120000)) // 1000}k tok)\n"
            f"• Web Search: {cfg.get('search_model', 'gemini-3.8-flash')} | Effort: {cfg.get('effort_level', 'MEDIUM')}\n"
            f"• Media Gen: {cfg.get('image_model', 'gemini-3.1-flash-lite-image')} / {cfg.get('audio_model', 'lyria-3-clip-preview')}\n"
            f"• Audio AEC: PipeWire WebRTC AEC3 + Silero VAD + Local WAV Fillers"
        )

    def _reset_all_settings(self):
        reply = QtWidgets.QMessageBox.question(
            self,
            "Reset All Settings",
            "Reset all Berry settings (models, toggles, effort, LCD pages) back to their defaults?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if reply != QtWidgets.QMessageBox.Yes:
            return
        if self.ctrl.is_agent_connected():
            self.ctrl.send_cmd("reset_settings")
            self.apply_settings_from_agent(dict(DEFAULT_SETTINGS_DICT))
            self.settings_banner.setText("Reset all settings to defaults (applied to live Berry session).")
        else:
            defaults = reset_settings_disk()
            self.apply_settings_from_agent(defaults)
            self.settings_banner.setText("All settings reset to defaults in berry_settings.json.")

    def apply_theme(self, dark: bool):
        t = THEME_DARK if dark else THEME_LIGHT
        self._theme = t
        qss = build_stylesheet(t)
        self.setStyleSheet(qss)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.setStyleSheet(qss)
        self.title_lbl.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {t['accent']};")
        if hasattr(self, "header_logo_lbl"):
            self.header_logo_lbl.setPixmap(load_berry_pixmap(28, dark=dark))
        if hasattr(self, "about_logo_lbl"):
            self.about_logo_lbl.setPixmap(load_berry_pixmap(42, dark=dark))
        self.status_lbl.setStyleSheet(f"font-size: 11px; color: {t['muted']};")
        self.cost_lbl.setStyleSheet(f"font-size: 11px; color: {t['muted']};")
        self.health_lbl.setStyleSheet(f"font-size: 11px; color: {t['muted']};")
        self.kb_hint.setStyleSheet(f"color: {t['muted']}; font-size: 10px;")
        self.settings_banner.setStyleSheet(
            f"background: {t['surface']}; color: {t['text']}; border: 1px solid {t['border']}; border-radius: 6px; padding: 6px; font-size: 11px;"
        )
        self.lbl_rt.setStyleSheet(f"color: {t['teal']}; font-weight: 700; margin-top: 4px;")
        self.lbl_live.setStyleSheet(f"color: {t['accent']}; font-weight: 700; margin-top: 6px;")
        if hasattr(self, "lbl_restart"):
            self.lbl_restart.setStyleSheet(f"color: {t['muted']}; font-weight: 700; margin-top: 6px;")
        self.citation_box.setStyleSheet(
            f"background: {t['surface']}; color: {t['text']}; border: 1px solid {t['border']}; border-radius: 6px; padding: 6px; font-size: 11px;"
        )
        # Theme About tab cards
        if hasattr(self, "about_hdr_card"):
            card_css = f"QFrame {{ background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 9px; }}"
            google_css = f"QFrame {{ background: {t['surface_alt']}; border: 1.5px solid {t['teal']}; border-radius: 9px; }}"
            for c in (self.about_hdr_card, self.about_stack_card, self.about_arch_card, self.about_credits_card):
                c.setStyleSheet(card_css)
            self.about_google_card.setStyleSheet(google_css)
            self.about_name_lbl.setStyleSheet(f"border: none; background: transparent; font-size: 13px; font-weight: 700; color: {t['accent']};")
            self.about_sub_lbl.setStyleSheet(f"border: none; background: transparent; font-size: 10.5px; color: {t['muted']};")
            self.about_google_title.setStyleSheet(f"border: none; background: transparent; font-size: 12px; font-weight: 700; color: {t['teal']};")
            for tl in (self.about_stack_title, self.about_arch_title, self.about_credits_title):
                tl.setStyleSheet(f"border: none; background: transparent; font-size: 11.5px; font-weight: 700; color: {t['accent']};")
            for bl in (self.about_google_body, self.about_stack_lbl, self.about_arch_body, self.about_credits_body):
                bl.setStyleSheet(f"border: none; background: transparent; font-size: 11px; color: {t['text']};")
        # Update floating bubbles and docked mascot live
        self.ctrl.user_bubble.apply_theme(t)
        self.ctrl.berry_bubble.apply_theme(t)
        self.ctrl.dock.apply_theme(t)
        # Re-render existing chat messages and knowledge list colors with new contrast
        self._rerender_chat()
        self.refresh_knowledge()

    def _render_chat_entry_html(self, entry: tuple) -> str:
        t = self._theme
        kind = entry[0]
        if kind == "msg":
            _, who, text = entry
            color = t["link"] if who == "user" else t["teal"]
            label = "You" if who == "user" else "Berry"
            return f'<p style="margin:4px 0; color:{t["text"]};"><b style="color:{color}">{label}:</b> {linkify_html(text, t["link"])}</p>'
        if kind == "msg_ignored":
            _, _who, text = entry
            return (
                f'<p style="margin:4px 0; color:{t["muted"]}; font-style:italic;">'
                f'<b style="color:{t["muted"]};">You (ignored):</b> '
                f'<s>{html.escape(text)}</s></p>'
            )
        if kind == "links":
            _, heading, links = entry
            items = [
                f'• <a href="{html.escape(lk.get("url", ""))}" style="color:{t["link"]};">{html.escape(lk.get("title", lk.get("url", "")))}</a>'
                for lk in links
            ]
            return (
                f'<div style="background:{t["surface"]}; color:{t["text"]}; padding:6px; margin:4px 0; border-radius:6px;">'
                f'<b>{html.escape(heading)}:</b><br>' + "<br>".join(items) + "</div>"
            )
        if kind == "citations":
            _, citations = entry
            chat_items = []
            for c in citations[:5]:
                src = str(c.get("source", "document"))
                pg = c.get("page")
                if pg is not None and str(pg).strip():
                    pg_s = str(pg).strip()
                    pg_str = f" (p.{pg_s})" if pg_s.isdigit() else f" ({pg_s})"
                else:
                    pg_str = ""
                snip = str(c.get("snippet", ""))[:130]
                chat_items.append(f"• <b>{html.escape(src)}{html.escape(pg_str)}</b>: {html.escape(snip)}")
            return (
                f'<div style="background:{t["surface"]}; color:{t["text"]}; padding:6px; margin:4px 0; border-radius:6px;">'
                f'<b>📚 Sources:</b><br>' + "<br>".join(chat_items) + "</div>"
            )
        return ""

    def _open_folder(self, folder: Path):
        """Opens workspace/ or knowledge/ in the Raspberry Pi desktop file manager."""
        try:
            p = Path(folder)
            p.mkdir(parents=True, exist_ok=True)
            ok = QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(p.resolve())))
            if not ok:
                env = os.environ.copy()
                env.setdefault("DISPLAY", ":0")
                subprocess.Popen(
                    ["xdg-open", str(p.resolve())],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=env,
                )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Could Not Open Folder", str(exc))

    def clear_chat(self, fresh_session: bool = True):
        """Clears the live Chat tab and citation/preview widgets when starting a fresh Berry session."""
        self._chat_entries.clear()
        self._pending_ignore_until = 0.0
        self.citation_box.clear()
        self.citation_box.hide()
        self.img_preview.clear()
        self.img_preview.hide()
        self.chat_spec.hide()
        t = self._theme
        if fresh_session:
            self.chat_view.setHtml(
                f'<p style="color:{t["muted"]};"><b>New Session Started.</b> Previous transcripts remain saved in the <b>History</b> tab.</p>'
            )
        else:
            self._rerender_chat()

    def _rerender_chat(self):
        t = self._theme
        intro = (
            f'<p style="color:{t["muted"]};"><b>Offline Launcher Ready.</b> You can configure <b>Settings</b>, '
            f'stage PDFs/ZIPs in <b>Knowledge (RAG)</b>, or read past <b>History</b> offline. '
            f'Click <b style="color:{t["green"]};">▶ Start Berry</b> above whenever you are ready to talk.</p>'
        )
        body = "".join(self._render_chat_entry_html(e) for e in self._chat_entries)
        self.chat_view.setHtml(intro + body)
        self._scroll_chat_to_bottom()

    def _scroll_chat_to_bottom(self):
        """Auto-scrolls the Chat view to the latest message (both immediately and after Qt layout)."""
        sb = self.chat_view.verticalScrollBar()
        sb.setValue(sb.maximum())
        QtCore.QTimer.singleShot(0, lambda: sb.setValue(sb.maximum()))

    def _on_tab_changed(self, idx: int):
        if idx == 0:
            self._scroll_chat_to_bottom()

    def showEvent(self, event):
        super().showEvent(event)
        if hasattr(self, "chat_view"):
            self._scroll_chat_to_bottom()

    def _on_coding_tokens_changed(self, _val: int):
        if not self.s_coding_tokens.isSliderDown():
            self._emit_settings()

    def _emit_settings(self, *_args):
        if self._suppress_settings_emit:
            return
        dark = self.s_dark.isChecked()
        if dark != self._theme["dark"]:
            self.apply_theme(dark)
        lcd_pages = [pid for pid, cb in self.s_lcd_checks.items() if cb.isChecked()] or [3]
        patch = {
            "dark_mode": dark,
            "redundancy_confirmation": self.s_confirm.isChecked(),
            "live_transcription": self.s_transcribe.isChecked(),
            "live_extended_thinking": self.s_live_think.isChecked(),
            "rag_enabled": self.s_rag.isChecked(),
            "maps_grounding": self.s_maps.isChecked(),
            "computer_use": self.s_cu.isChecked(),
            "wake_word_enabled": self.s_wake.isChecked(),
            "language_mode": self.s_language_mode.currentData() or "en_fil",
            "coding_backend": self.s_coding_backend.currentData() or "agy_cli",
            "agy_model": self.s_agy_model.currentData() or "gemini-4-hydrogen",
            "rag_model": self.s_rag_model.currentText(),
            "coding_model": self.s_coding_model.currentText(),
            "coding_max_tokens": int(self.s_coding_tokens.value()) * 1000,
            "search_model": self.s_search_model.currentText(),
            "image_model": self.s_image_model.currentText(),
            "audio_model": self.s_audio_model.currentText(),
            "effort_level": self.s_effort.currentText(),
            "lcd_pages": lcd_pages,
        }
        self._refresh_about_stack(patch)
        if self.ctrl.is_agent_connected():
            self.ctrl.send_cmd("update_settings", settings=patch)
        else:
            save_settings_disk(patch)
            self.settings_banner.setText("Saved to berry_settings.json (will apply as soon as you Start Berry).")

    def apply_settings_from_agent(self, cfg: dict):
        self._suppress_settings_emit = True
        try:
            dark = bool(cfg.get("dark_mode", False))
            self.s_dark.setChecked(dark)
            self.s_confirm.setChecked(bool(cfg.get("redundancy_confirmation", True)))
            self.s_transcribe.setChecked(bool(cfg.get("live_transcription", True)))
            self.s_live_think.setChecked(bool(cfg.get("live_extended_thinking", False)))
            self.s_rag.setChecked(bool(cfg.get("rag_enabled", True)))
            self.s_maps.setChecked(bool(cfg.get("maps_grounding", False)))
            self.s_cu.setChecked(bool(cfg.get("computer_use", False)))
            self.s_wake.setChecked(bool(cfg.get("wake_word_enabled", True)))
            for combo, key, default_val in (
                (self.s_language_mode, "language_mode", "en_fil"),
                (self.s_coding_backend, "coding_backend", "agy_cli"),
                (self.s_agy_model, "agy_model", "gemini-4-hydrogen"),
            ):
                val = str(cfg.get(key, default_val))
                idx = combo.findData(val)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            for combo, key in (
                (self.s_rag_model, "rag_model"),
                (self.s_coding_model, "coding_model"),
                (self.s_search_model, "search_model"),
                (self.s_image_model, "image_model"),
                (self.s_audio_model, "audio_model"),
                (self.s_effort, "effort_level"),
            ):
                val = cfg.get(key)
                if val and combo.findText(str(val)) >= 0:
                    combo.setCurrentText(str(val))
            tok_k = max(20, min(300, int(cfg.get("coding_max_tokens", 120000)) // 1000))
            self.s_coding_tokens.setValue(tok_k)
            self.s_coding_tokens_lbl.setText(f"{tok_k}k")
            pages = set(cfg.get("lcd_pages", [1, 2, 3]))
            for pid, cb in self.s_lcd_checks.items():
                cb.setChecked(pid in pages)
            self._refresh_about_stack(cfg)
            self.apply_theme(dark)
        finally:
            self._suppress_settings_emit = False

    def append_chat(self, who: str, text: str):
        kind = "msg"
        if who == "user" and time.monotonic() <= self._pending_ignore_until:
            kind = "msg_ignored"
            self._pending_ignore_until = 0.0
        entry = (kind, who, text)
        self._chat_entries.append(entry)
        self.chat_view.append(self._render_chat_entry_html(entry))
        self._scroll_chat_to_bottom()

    def mark_last_user_chat_ignored(self):
        """Marks the most recent user message in the Chat tab as explicitly ignored (italic + strikethrough)."""
        for idx in range(len(self._chat_entries) - 1, -1, -1):
            e = self._chat_entries[idx]
            if e[0] == "msg" and e[1] == "user":
                self._chat_entries[idx] = ("msg_ignored", "user", e[2])
                self._rerender_chat()
                return
            if e[0] == "msg" and e[1] == "berry":
                break
        # If ignore arrived just before the user's final transcription, mark the incoming user entry
        self._pending_ignore_until = time.monotonic() + 2.5

    def append_links(self, heading: str, links: list[dict]):
        if not links:
            return
        entry = ("links", heading, list(links))
        self._chat_entries.append(entry)
        self.chat_view.append(self._render_chat_entry_html(entry))
        self._scroll_chat_to_bottom()

    def show_citations(self, citations: list[dict]):
        if not citations:
            return
        lines = []
        for c in citations[:5]:
            src = str(c.get("source", "document"))
            pg = c.get("page")
            if pg is not None and str(pg).strip():
                pg_s = str(pg).strip()
                pg_str = f" (p.{pg_s})" if pg_s.isdigit() else f" ({pg_s})"
            else:
                pg_str = ""
            snip = str(c.get("snippet", ""))[:130]
            lines.append(f"• {src}{pg_str}: {snip}")
        self.citation_box.setText("Sources:\n" + "\n".join(lines))
        self.citation_box.show()
        entry = ("citations", list(citations))
        self._chat_entries.append(entry)
        self.chat_view.append(self._render_chat_entry_html(entry))
        self._scroll_chat_to_bottom()

    def show_image(self, path: str):
        p = Path(path)
        if p.exists():
            pm = QtGui.QPixmap(str(p))
            if not pm.isNull():
                max_w = max(200, min(460, self.chat_view.width() - 24))
                max_h = max(120, min(220, int(self.height() * 0.34)))
                self.img_preview.setPixmap(pm.scaled(max_w, max_h, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
                self.img_preview.show()

    def update_tasks(self, tasks: list[dict]):
        self.task_list.clear()
        for t in tasks:
            item = QtWidgets.QListWidgetItem(
                f"[{t.get('status', '?')}] {t.get('name', 'task')} — {t.get('step', '')} ({t.get('elapsed_s', 0):.0f}s)"
            )
            item.setData(QtCore.Qt.UserRole, t.get("id"))
            self.task_list.addItem(item)

    def _cancel_selected_task(self):
        cur = self.task_list.currentItem()
        if cur is not None:
            tid = cur.data(QtCore.Qt.UserRole)
            if tid:
                self.ctrl.send_cmd("cancel_task", task_id=tid)

    def refresh_history(self):
        self.hist_list.clear()
        conv_dir = BASE_DIR / "conversations"
        if conv_dir.exists():
            for p in sorted(conv_dir.glob("*.md"), reverse=True)[:50]:
                item = QtWidgets.QListWidgetItem(p.stem)
                item.setData(QtCore.Qt.UserRole, str(p))
                self.hist_list.addItem(item)

    def _on_history_selected(self, current, _prev):
        if current is None:
            return
        p = Path(current.data(QtCore.Qt.UserRole))
        if p.exists():
            self.hist_view.setPlainText(p.read_text(encoding="utf-8", errors="ignore"))

    def _delete_selected_history(self):
        item = self.hist_list.currentItem()
        if item is None:
            QtWidgets.QMessageBox.information(self, "Select a Conversation", "Click a conversation in the list first to delete it.")
            return
        raw_path = item.data(QtCore.Qt.UserRole)
        if not raw_path:
            return
        conv_root = (BASE_DIR / "conversations").resolve()
        target = Path(raw_path).resolve()
        try:
            target.relative_to(conv_root)
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Blocked", "Invalid conversation file path.")
            return
        reply = QtWidgets.QMessageBox.question(
            self,
            "Delete Conversation",
            f"Permanently delete conversation '{item.text()}'?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if reply != QtWidgets.QMessageBox.Yes:
            return
        try:
            target.unlink(missing_ok=True)
            self.hist_view.clear()
            self.refresh_history()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Delete Failed", str(exc))

    def _format_kb_label(self, rel_path: str, size_kb: float, indexed: bool, enabled: bool) -> str:
        idx_tag = "indexed" if indexed else "not indexed"
        en_tag = "" if enabled else "  [DISABLED]"
        return f"{rel_path}  ({size_kb:.1f} KB — {idx_tag}){en_tag}"

    def refresh_knowledge(self):
        self._suppress_kb_emit = True
        try:
            self.kb_list.clear()
            kb_dir = BASE_DIR / "knowledge"
            manifest_files = {}
            mp = kb_dir / ".manifest.json"
            if mp.exists():
                try:
                    manifest_files = json.loads(mp.read_text(encoding="utf-8")).get("files", {})
                except Exception:
                    pass
            disabled = load_rag_disabled_disk()
            if kb_dir.exists():
                for p in sorted(kb_dir.rglob("*")):
                    if not p.is_file():
                        continue
                    rel = str(p.relative_to(kb_dir))
                    if any(part.startswith(".") for part in Path(rel).parts):
                        continue
                    if p.suffix.lower() not in SUPPORTED_KB_EXTS:
                        continue
                    indexed = bool(manifest_files.get(rel, {}).get("doc_names"))
                    enabled = rel not in disabled
                    size_kb = p.stat().st_size / 1024.0
                    item = QtWidgets.QListWidgetItem(self._format_kb_label(rel, size_kb, indexed, enabled))
                    item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsEnabled)
                    item.setCheckState(QtCore.Qt.Checked if enabled else QtCore.Qt.Unchecked)
                    item.setData(QtCore.Qt.UserRole, {"rel_path": rel, "size_kb": size_kb, "indexed": indexed})
                    if not enabled:
                        item.setForeground(QtGui.QColor(self._theme["muted"]))
                    else:
                        item.setForeground(QtGui.QColor(self._theme["text"]))
                    self.kb_list.addItem(item)
        finally:
            self._suppress_kb_emit = False

    def _on_kb_item_changed(self, item: QtWidgets.QListWidgetItem):
        if self._suppress_kb_emit or item is None:
            return
        meta = item.data(QtCore.Qt.UserRole) or {}
        rel = meta.get("rel_path")
        if not rel:
            return
        enabled = item.checkState() == QtCore.Qt.Checked
        disabled = load_rag_disabled_disk()
        if enabled:
            disabled.discard(rel)
        else:
            disabled.add(rel)
        save_rag_disabled_disk(disabled)
        if self.ctrl.is_agent_connected():
            self.ctrl.send_cmd("rag_set_enabled", rel_path=rel, enabled=enabled)
        self._suppress_kb_emit = True
        try:
            item.setText(self._format_kb_label(rel, float(meta.get("size_kb", 0.0)), bool(meta.get("indexed")), enabled))
            item.setForeground(QtGui.QColor(self._theme["text"] if enabled else self._theme["muted"]))
        finally:
            self._suppress_kb_emit = False
        self.rag_prog.setFormat(
            f"{'Enabled' if enabled else 'Disabled'} {Path(rel).name} for RAG search"
        )

    def _index_now(self):
        if self._rag_worker is not None and self._rag_worker.isRunning():
            return
        self.btn_index_now.setEnabled(False)
        self.rag_prog.setRange(0, 0)
        self.rag_prog.setFormat("Checking internet & indexing documents...")
        if self.ctrl.is_agent_connected():
            self.ctrl.send_cmd("rag_sync_now")
            return
        self._rag_worker = OfflineRagWorker(["--sync", "--json"], parent=self)
        self._rag_worker.finished_json.connect(self._on_index_now_done)
        self._rag_worker.start()

    def _on_index_now_done(self, res: dict):
        self.btn_index_now.setEnabled(True)
        self.rag_prog.setRange(0, 100)
        self.refresh_knowledge()
        if res.get("offline"):
            self.rag_prog.setValue(0)
            self.rag_prog.setFormat("Offline: cannot index without internet")
            QtWidgets.QMessageBox.warning(
                self,
                "No Internet Connection",
                "Cannot index documents right now because there is no internet connection to Gemini File Search.\n\n"
                f"Details: {res.get('error', 'Network unreachable')}\n\n"
                "Your files remain safely staged in knowledge/. Connect to Wi-Fi and click '⚡ Index Now' again.",
            )
            return
        if not res.get("ok"):
            self.rag_prog.setValue(0)
            errs = res.get("errors") or ([res.get("error")] if res.get("error") else ["Unknown indexing error"])
            err_msg = "\n".join(f"• {e}" for e in errs[:6])
            self.rag_prog.setFormat(f"Indexing error ({res.get('failed', 1)} failed)")
            QtWidgets.QMessageBox.warning(
                self,
                "Document Indexing Incomplete",
                "Some documents could not be indexed into Gemini File Search:\n\n" + err_msg,
            )
            return
        up = int(res.get("uploaded", 0))
        sk = int(res.get("skipped", 0))
        dl = int(res.get("deleted", 0))
        self.rag_prog.setValue(100)
        self.rag_prog.setFormat(f"Indexed cleanly ({up} new, {sk} up to date, {dl} removed)")

    def _delete_selected_doc(self):
        item = self.kb_list.currentItem()
        if item is None:
            QtWidgets.QMessageBox.information(self, "Select a Document", "Click a document in the list first to delete it.")
            return
        meta = item.data(QtCore.Qt.UserRole) or {}
        rel = meta.get("rel_path", "")
        if not rel:
            return
        reply = QtWidgets.QMessageBox.question(
            self,
            "Delete Document",
            f"Permanently delete '{rel}' from knowledge/ and remove it from the RAG index?\n\n"
            "(Tip: If you only want to exclude it temporarily, uncheck its checkbox instead.)",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if reply != QtWidgets.QMessageBox.Yes:
            return
        self.btn_del_doc.setEnabled(False)
        self.rag_prog.setRange(0, 0)
        self.rag_prog.setFormat(f"Deleting {Path(rel).name}...")
        if self.ctrl.is_agent_connected():
            self.ctrl.send_cmd("rag_delete_doc", rel_path=rel)
            return
        self._rag_worker = OfflineRagWorker(["--delete", rel, "--json"], parent=self)
        self._rag_worker.finished_json.connect(self._on_delete_doc_done)
        self._rag_worker.start()

    def _on_delete_doc_done(self, res: dict):
        self.btn_del_doc.setEnabled(True)
        self.rag_prog.setRange(0, 100)
        self.rag_prog.setValue(0)
        self.refresh_knowledge()
        if not res.get("ok"):
            QtWidgets.QMessageBox.warning(self, "Delete Failed", str(res.get("error", "Could not delete document.")))
            self.rag_prog.setFormat("Delete failed")
        else:
            name = Path(str(res.get("rel_path", "document"))).name
            rem_note = " (cloud index will clean up next online sync)" if res.get("remote_error") else ""
            self.rag_prog.setFormat(f"Deleted {name}{rem_note}")

    def _pick_files(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Add Documents to Berry Knowledge Base",
            str(Path.home()),
            "Documents (*.pdf *.docx *.pptx *.md *.txt *.csv *.xlsx *.png *.jpg *.jpeg);;All Files (*)",
        )
        if not files:
            return
        if self.ctrl.is_agent_connected():
            self.ctrl.send_cmd("import_files", paths=files)
        else:
            kb = BASE_DIR / "knowledge"
            kb.mkdir(parents=True, exist_ok=True)
            copied = 0
            for f in files:
                src = Path(f)
                if src.is_file() and src.suffix.lower() in SUPPORTED_KB_EXTS:
                    shutil.copy2(src, kb / src.name)
                    copied += 1
            self.rag_prog.setFormat(f"Staged {copied} file(s) offline — will index on Start Berry")
            self.refresh_knowledge()

    def _pick_zip(self):
        zpath, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Import ZIP Archive into Knowledge Base", str(Path.home()), "ZIP Archives (*.zip)"
        )
        if not zpath:
            return
        if self.ctrl.is_agent_connected():
            self.ctrl.send_cmd("import_zip", path=zpath)
        else:
            try:
                n = offline_safe_extract_zip(Path(zpath), BASE_DIR / "knowledge")
                self.rag_prog.setFormat(f"Extracted {n} file(s) safely offline — will index on Start Berry")
                self.refresh_knowledge()
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, "ZIP Import Blocked", str(exc))


class BerryOverlayController(QtCore.QObject):
    """Coordinates Offline-First Window, Agent Process Lifecycle, Dock, and User/Berry Bubbles."""

    def __init__(
        self,
        socket_path: Path = DEFAULT_IPC_SOCKET,
        test_mode: bool = False,
        open_panel_on_start: bool = True,
        autostart_agent: bool = False,
    ):
        super().__init__()
        self.test_mode = test_mode
        self.ipc = None if test_mode else GUIIPCClient(socket_path)
        self._agent_proc: Optional[subprocess.Popen] = None
        self._agent_log_f = None

        self.dock = BerryDockWidget()
        self.user_bubble = UserBubbleWidget()
        self.berry_bubble = BerryBubbleWidget()
        self.panel = ExpandedPanelWindow(self)

        self.dock.clicked.connect(self._on_dock_clicked)
        self.dock.start_stop_toggled.connect(self.toggle_agent_process)
        self.dock.pause_toggled.connect(lambda: self.send_cmd("toggle_pause"))
        self.dock.quit_requested.connect(self.quit_all)
        self.dock.moved.connect(self._sync_bubbles_pos)

        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        dx = screen.right() - self.dock.width() - 12
        dy = screen.bottom() - self.dock.height() - 32
        self.dock.show()
        self.dock.move(dx, dy)
        self._sync_bubbles_pos()

        if open_panel_on_start and not test_mode:
            self._show_panel_centered()

        if autostart_agent and not test_mode:
            QtCore.QTimer.singleShot(250, self.start_agent_process)

        self._t0 = time.monotonic()
        self._ai_accum = ""
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(80)

    def is_agent_connected(self) -> bool:
        return bool(self.ipc and self.ipc.connected)

    def _is_agent_alive(self) -> bool:
        if self._agent_proc is not None and self._agent_proc.poll() is None:
            return True
        return self.is_agent_connected()

    def send_cmd(self, cmd: str, **kwargs):
        if self.ipc:
            self.ipc.send_command(cmd, **kwargs)

    def start_agent_process(self):
        if self._is_agent_alive():
            return
        AGENT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._agent_log_f = open(AGENT_LOG_PATH, "wb")
        py_bin = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
        self._agent_proc = subprocess.Popen(
            [py_bin, "-u", str(AGENT_SCRIPT)],
            cwd=str(BASE_DIR),
            stdin=subprocess.DEVNULL,
            stdout=self._agent_log_f,
            stderr=subprocess.STDOUT,
        )
        self.dock.agent_running = True
        self.dock.state = "thinking"
        self.user_bubble.clear_for_new_turn()
        self.panel.clear_chat(fresh_session=True)
        self.panel.cost_lbl.setText("Session: 0 tok | $0.0000")
        self.panel.set_agent_running_ui(True, state="starting…", power_state="active")
        self.panel.append_chat("berry", "Starting Berry Good Listener w/ RAG…")
        self.berry_bubble.set_text("Starting Berry Good Listener w/ RAG…", label="Berry", hold_s=6.0)

    def stop_agent_process(self):
        if self.ipc and self.ipc.connected:
            self.ipc.send_command("shutdown")
        proc, self._agent_proc = self._agent_proc, None
        if proc is not None and proc.poll() is None:
            # 1. Wait briefly for graceful IPC shutdown (cleanly turns off LCD & LEDs)
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
        if proc is not None and proc.poll() is None:
            # 2. Escalate to SIGINT -> SIGTERM -> SIGKILL so Berry can never hang on Stop/Quit
            for sig, wait_s in ((signal.SIGINT, 2.5), (signal.SIGTERM, 1.5)):
                if proc.poll() is not None:
                    break
                try:
                    proc.send_signal(sig)
                    proc.wait(timeout=wait_s)
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        # Ensure any externally-started ME4 run_agent.py is stopped too
        subprocess.run(["pkill", "-SIGINT", "-f", "[M]E 4.*run_agent.py"], stderr=subprocess.DEVNULL)
        if self._agent_log_f:
            try:
                self._agent_log_f.close()
            except Exception:
                pass
            self._agent_log_f = None
        if self.ipc:
            self.ipc.close()
        self.dock.agent_running = False
        self.dock.state = "stopped"
        self.dock.power_state = "stopped"
        self.user_bubble.hide()
        self.panel.chat_spec.hide()
        self.panel.set_agent_running_ui(False)
        self.panel.refresh_history()
        self.panel.refresh_knowledge()
        self.berry_bubble.set_text("Berry agent stopped (Offline Dashboard still open).", label="Berry", hold_s=4.0)

    def toggle_agent_process(self):
        if self._is_agent_alive():
            self.stop_agent_process()
        else:
            self.start_agent_process()

    def quit_all(self):
        if self._is_agent_alive():
            self.stop_agent_process()
        QtWidgets.QApplication.quit()

    def _show_panel_centered(self):
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        # Clamp panel size to screen bounds in case screen resolution changed
        if self.panel.width() > screen.width() - 16 or self.panel.height() > screen.height() - 32:
            self.panel.resize(min(self.panel.width(), screen.width() - 16), min(self.panel.height(), screen.height() - 32))
        px = max(screen.left() + 8, screen.left() + (screen.width() - self.panel.width()) // 2)
        py = max(screen.top() + 8, screen.top() + (screen.height() - self.panel.height()) // 2)
        self.panel.move(px, py)
        self.panel.refresh_history()
        self.panel.refresh_knowledge()
        self.panel.show()
        self.panel.raise_()
        self.panel.activateWindow()

    def _on_dock_clicked(self):
        if self.dock.agent_running and self.dock.power_state == "paused":
            self.send_cmd("set_power_state", state="active")
        if self.panel.isVisible():
            self.panel.hide()
        else:
            screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
            if self.panel.width() > screen.width() - 16 or self.panel.height() > screen.height() - 32:
                self.panel.resize(min(self.panel.width(), screen.width() - 16), min(self.panel.height(), screen.height() - 32))
            px = max(screen.left() + 8, min(screen.right() - self.panel.width() - 8, self.dock.x() - self.panel.width() - 10))
            py = max(screen.top() + 8, min(screen.bottom() - self.panel.height() - 8, self.dock.y() - self.panel.height() + self.dock.height()))
            self.panel.move(px, py)
            self.panel.refresh_history()
            self.panel.refresh_knowledge()
            self.panel.show()
            self.panel.raise_()
            self.panel.activateWindow()

    def _sync_bubbles_pos(self):
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        dock_geo = self.dock.geometry()

        bx = max(screen.left() + 8, min(screen.right() - self.berry_bubble.width() - 8, dock_geo.left() - self.berry_bubble.width() - 10))
        by = max(screen.top() + 8, min(screen.bottom() - self.berry_bubble.height() - 8, dock_geo.bottom() - self.berry_bubble.height()))
        self.berry_bubble.move(bx, by)

        ux = max(screen.left() + 8, min(screen.right() - self.user_bubble.width() - 8, dock_geo.left() - self.user_bubble.width() - 10))
        if self.berry_bubble.isVisible():
            uy = max(screen.top() + 8, by - self.user_bubble.height() - 8)
        else:
            uy = max(screen.top() + 8, min(screen.bottom() - self.user_bubble.height() - 8, dock_geo.bottom() - self.user_bubble.height()))
        self.user_bubble.move(ux, uy)

    def _tick(self):
        now = time.monotonic()
        if self.test_mode:
            cyc = (now - self._t0) % 12.0
            self.dock.agent_running = True
            if cyc < 3:
                st, lvl, spec = "idle", 0.0, [0.0] * 12
            elif cyc < 6:
                st, lvl = "listening", 0.45
                spec = [round(0.3 + 0.5 * abs(math.sin(now * 6 + i * 0.5)), 2) for i in range(12)]
                self.user_bubble.set_text("Summarize the ACEID2024_79202 PDF in my knowledge folder.", is_interim=True)
                self.user_bubble.set_listening(True, spec)
            elif cyc < 9:
                st, lvl, spec = "thinking", 0.0, [0.0] * 12
                self.user_bubble.set_listening(False, spec)
            else:
                st, lvl, spec = "speaking", 0.5, [0.0] * 12
                self.berry_bubble.set_text(
                    "Per ACEID2024_79202.pdf (pages 1, 6, 7), the paper examines AI tools in teaching.",
                    hold_s=4.0,
                )
            self.dock.state, self.dock.level = st, lvl
            self.dock.phase += 0.15
            self._sync_bubbles_pos()
            self.dock.update()
            return

        # Reap child agent if it exited externally
        if self._agent_proc is not None and self._agent_proc.poll() is not None:
            self._agent_proc = None
            self.dock.agent_running = False
            self.dock.state = "stopped"
            self.panel.set_agent_running_ui(False)

        msgs = self.ipc.poll_messages() if self.ipc else []
        for m in msgs:
            mtype = m.get("type")
            if mtype == "state":
                self.dock.agent_running = True
                self.dock.state = m.get("state", "idle")
                self.dock.power_state = m.get("power_state", "active")
                self.dock.level = float(m.get("level", 0.0))
                spec = m.get("spectrum") or [0.0] * 12
                is_listening = self.dock.state == "listening"
                self.user_bubble.set_listening(is_listening, spec)
                if is_listening:
                    self.panel.chat_spec.show()
                    self.panel.chat_spec.set_spectrum(spec)
                elif self.panel.chat_spec.isVisible():
                    self.panel.chat_spec.hide()
                self.panel.set_agent_running_ui(True, self.dock.state, self.dock.power_state)
            elif mtype == "power":
                ps = m.get("power_state", "active")
                self.dock.power_state = ps
                if ps == "stopped":
                    self.dock.agent_running = False
                    self.dock.state = "stopped"
                    self.panel.set_agent_running_ui(False)
            elif mtype == "tr":
                who, op, txt = m.get("who", ""), m.get("op", ""), m.get("text", "")
                if who == "user":
                    if op == "clear":
                        self.user_bubble.clear_for_new_turn()
                    elif op == "ignore":
                        self.user_bubble.mark_ignored(hold_s=3.5)
                        self.panel.mark_last_user_chat_ignored()
                    elif op in ("interim", "add") and txt:
                        self.user_bubble.set_text(txt, is_interim=(op == "interim"), hold_s=6.0)
                        if op == "add":
                            self.panel.append_chat("user", txt)
                elif who == "ai":
                    if op == "append":
                        if not self._ai_accum:
                            self.berry_bubble.set_text(txt, clear_links=True)
                        self._ai_accum += txt
                        self.berry_bubble.set_text(self._ai_accum, hold_s=9.0)
                    elif op in ("end", "interrupt"):
                        if self._ai_accum:
                            final = self._ai_accum + ("…" if op == "interrupt" else "")
                            self.berry_bubble.set_text(final, hold_s=9.0)
                            self.panel.append_chat("berry", final)
                            self._ai_accum = ""
                    elif op == "ignore":
                        self._ai_accum = ""
            elif mtype == "links":
                heading = m.get("heading", "Links")
                links = m.get("links") or []
                self.berry_bubble.set_links(heading, links, hold_s=20.0)
                self.panel.append_links(heading, links)
            elif mtype == "citations":
                self.panel.show_citations(m.get("citations") or [])
            elif mtype == "notice":
                txt = m.get("text", "")
                if txt:
                    self.berry_bubble.set_text(txt, label="Berry (status)", hold_s=5.0)
                    self.panel.settings_banner.setText(txt)
            elif mtype == "tasks":
                self.panel.update_tasks(m.get("tasks", []))
            elif mtype == "rag_progress":
                done, total = int(m.get("done", 0)), max(1, int(m.get("total", 1)))
                pct = int(done * 100 / total)
                self.panel.rag_prog.setRange(0, 100)
                self.panel.rag_prog.setValue(pct)
                self.panel.rag_prog.setFormat(f"Indexing {done}/{total}: {m.get('current', '')}")
                if done >= total:
                    self.panel.refresh_knowledge()
            elif mtype == "rag_sync_done":
                self.panel._on_index_now_done(m)
            elif mtype == "rag_deleted":
                self.panel._on_delete_doc_done(m)
            elif mtype == "token_stats":
                self.panel.cost_lbl.setText(
                    f"Session: {m.get('total_tokens', 0):,} tok | ${m.get('cost_usd', 0.0):.4f}"
                )
            elif mtype == "health":
                rtt = m.get("live_rtt_ms") or m.get("rest_rtt_ms")
                st = m.get("status", "online")
                self.panel.health_lbl.setText(f"{st.upper()} | RTT: {rtt if rtt is not None else '--'} ms")
                if st in ("slow", "offline"):
                    self.berry_bubble.set_text(m.get("message", f"Network {st}"), label="Berry (health)", hold_s=6.0)
            elif mtype == "settings":
                self.panel.apply_settings_from_agent(m.get("settings", {}))
            elif mtype == "img":
                self.panel.show_image(m.get("path", ""))

        self.berry_bubble.check_autohide()
        self._sync_bubbles_pos()

        animating = self.dock.agent_running and self.dock.state in ("listening", "speaking", "thinking", "error")
        target_ms = 50 if animating else 350
        if self._timer.interval() != target_ms:
            self._timer.setInterval(target_ms)
        if animating:
            self.dock.phase += 0.22
        self.dock.update()


def main():
    parser = argparse.ArgumentParser(description="Berry Good Listener w/ RAG — Offline-First Launcher & Overlay GUI")
    parser.add_argument("--test-mode", action="store_true", help="Run standalone visual animation cycle")
    parser.add_argument("--autostart", action="store_true", help="Automatically start Berry voice agent on launch")
    parser.add_argument("--collapsed", action="store_true", help="Start docked to Clippy icon instead of expanded window")
    parser.add_argument("--socket", type=str, default=str(DEFAULT_IPC_SOCKET))
    args = parser.parse_args()

    app = QtWidgets.QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())

    _ctrl = BerryOverlayController(
        socket_path=Path(args.socket),
        test_mode=args.test_mode,
        open_panel_on_start=not args.collapsed,
        autostart_agent=args.autostart,
    )
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
