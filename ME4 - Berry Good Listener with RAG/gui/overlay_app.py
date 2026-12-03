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

# Apply crisp 7-inch 1080p UI scaling BEFORE importing/initializing QtWidgets
os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "0")
os.environ.setdefault("QT_SCALE_FACTOR", os.getenv("ME4_UI_SCALE", "1.40"))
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


def linkify_html(text: str) -> str:
    esc = html.escape(text)
    return _URL_RE.sub(r'<a href="\1" style="color:#C51A4A; text-decoration:underline;">\1</a>', esc)


def load_settings_disk() -> dict:
    defaults = {
        "redundancy_confirmation": True,
        "live_transcription": True,
        "wake_word_enabled": True,
        "rag_model": "gemini-3.8-flash",
        "coding_model": "gemini-3.8-flash",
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


STYLESHEET = f"""
QWidget#ExpandedRoot {{
    background-color: {HEX_BG};
    border: 1.5px solid {HEX_BORDER};
    border-radius: 14px;
    color: {HEX_DARK};
    font-family: "Roboto Mono", "DejaVu Sans", sans-serif;
    font-size: 12px;
}}
QTabWidget::pane {{
    border: 1px solid {HEX_BORDER};
    border-radius: 8px;
    background: {HEX_BG};
    padding: 4px;
}}
QTabBar::tab {{
    background: {HEX_BLUSH};
    color: {HEX_DARK};
    padding: 7px 12px;
    margin-right: 3px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    font-weight: 700;
    font-size: 11.5px;
}}
QTabBar::tab:selected {{
    background: {HEX_RED};
    color: #FFFFFF;
}}
QPushButton {{
    background-color: {HEX_BLUSH};
    color: {HEX_DARK};
    border: 1px solid {HEX_BORDER};
    border-radius: 7px;
    padding: 6px 11px;
    font-weight: 700;
    font-size: 11.5px;
}}
QPushButton:hover {{
    background-color: {HEX_ROSE};
    color: #FFFFFF;
}}
QPushButton#StartBtn {{
    background-color: {HEX_GREEN};
    color: #FFFFFF;
    border: none;
}}
QPushButton#StartBtn:hover {{
    background-color: #166534;
}}
QPushButton#StopBtn {{
    background-color: {HEX_RED};
    color: #FFFFFF;
    border: none;
}}
QPushButton#StopBtn:hover {{
    background-color: #9F1239;
}}
QComboBox, QLineEdit, QTextEdit, QTextBrowser, QListWidget {{
    background-color: #FFFFFF;
    border: 1px solid {HEX_BORDER};
    border-radius: 6px;
    padding: 5px;
    color: {HEX_DARK};
    font-size: 12px;
}}
QCheckBox {{
    font-size: 11.5px;
    spacing: 6px;
}}
QLabel {{
    font-size: 11.5px;
}}
QProgressBar {{
    border: 1px solid {HEX_BORDER};
    border-radius: 5px;
    text-align: center;
    background: {HEX_BLUSH};
    height: 18px;
    font-size: 11px;
}}
QProgressBar::chunk {{
    background-color: {HEX_RED};
    border-radius: 4px;
}}
"""


def load_berry_pixmap(size: int = 56) -> QtGui.QPixmap:
    logo_path = BASE_DIR / "assets" / "logo.svg"
    if logo_path.exists():
        try:
            content = logo_path.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r'base64,([^"\'\s]+)', content)
            if m:
                raw = base64.b64decode(m.group(1))
                img = QtGui.QImage.fromData(raw)
                if not img.isNull():
                    pm = QtGui.QPixmap.fromImage(img)
                    return pm.scaled(size, size, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
            pm = QtGui.QPixmap(str(logo_path))
            if not pm.isNull():
                return pm.scaled(size, size, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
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
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(28)
        self.spectrum = [0.0] * 12

    def set_spectrum(self, bins: list[float]):
        if len(bins) == 12:
            self.spectrum = list(bins)
            self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        gap = 4
        bar_w = max(6, (w - gap * 11) // 12)
        p.setPen(QtCore.Qt.NoPen)
        for i, val in enumerate(self.spectrum):
            bh = max(3, int(val * (h - 2)))
            p.setBrush(QtGui.QColor(HEX_RED if i % 2 == 0 else HEX_ROSE))
            p.drawRoundedRect(i * (bar_w + gap), h - bh, bar_w, bh, 2, 2)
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
        self.setFixedWidth(410)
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

    def _fit_height(self):
        self.body.setMaximumHeight(175)
        self.setMinimumHeight(0)
        self.setMaximumHeight(230)
        self.adjustSize()

    def set_text(self, text: str, is_interim: bool = False, hold_s: float = 5.5):
        clean = (text or "").strip()
        if len(clean) > 360:
            clean = "…" + clean[-358:]
        self.hdr.setText("You (listening…)" if is_interim else "You")
        self.body.setText(clean or "Listening…")
        self.visible_until = time.monotonic() + hold_s
        self._fit_height()
        if not self.isVisible():
            self.show()

    def set_listening(self, listening: bool, spectrum: list[float]):
        if listening:
            self.spec.show()
            self.spec.set_spectrum(spectrum)
            if not self.body.text():
                self.body.setText("Listening…")
            self.visible_until = max(self.visible_until, time.monotonic() + 1.4)
            self._fit_height()
            if not self.isVisible():
                self.show()
        else:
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
        self.setFixedWidth(430)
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

    def _fit_height(self):
        doc = self.body.document()
        doc.setTextWidth(392)
        doc_h = int(doc.size().height()) + 12
        self.body.setFixedHeight(max(36, min(220, doc_h)))
        self.adjustSize()

    def set_text(self, text: str, label: str = "Berry", hold_s: float = 8.0, clear_links: bool = False):
        self.hdr.setText(label)
        self.body.setHtml(linkify_html((text or "").strip()))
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
        for lk in links[:3]:
            url = html.escape(lk.get("url", ""))
            title = html.escape(lk.get("title", url)[:55])
            parts.append(f'<a href="{url}" style="color:{HEX_RED}; font-weight:700;">↗ {title}</a>')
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

        self.logo = load_berry_pixmap(54)
        self.state = "stopped"
        self.power_state = "stopped"
        self.agent_running = False
        self.level = 0.0
        self.phase = 0.0
        self._drag_pos: Optional[QtCore.QPoint] = None
        self._dragged = False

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

        bg_fill = "#FFFFFF" if (self.agent_running and self.power_state != "paused") else "#F3F4F6"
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
        self.setStyleSheet(STYLESHEET)
        self.ctrl = controller
        self._suppress_settings_emit = False

        # Fit comfortably on a 7-inch 1080p screen scaled at 1.40x (~1371x771 logical)
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        w = min(700, max(540, int(screen.width() * 0.56)))
        h = min(640, max(500, int(screen.height() * 0.84)))
        self.resize(w, h)
        self._build_ui()
        # Load saved settings directly from disk so offline pre-launch editing works immediately
        self.apply_settings_from_agent(load_settings_disk())

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Header
        hdr = QtWidgets.QHBoxLayout()
        icon_lbl = QtWidgets.QLabel()
        icon_lbl.setPixmap(load_berry_pixmap(34))
        hdr.addWidget(icon_lbl)

        title_box = QtWidgets.QVBoxLayout()
        title_lbl = QtWidgets.QLabel("Berry Good Listener w/ RAG")
        title_lbl.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {HEX_RED};")
        self.status_lbl = QtWidgets.QLabel("Agent: Stopped (Offline Dashboard Ready)")
        self.status_lbl.setStyleSheet(f"font-size: 11px; color: {HEX_MUTED};")
        title_box.addWidget(title_lbl)
        title_box.addWidget(self.status_lbl)
        hdr.addLayout(title_box, 1)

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

        hdr.addWidget(self.btn_start_stop)
        hdr.addWidget(self.btn_pause)
        hdr.addWidget(self.btn_hide)
        hdr.addWidget(self.btn_quit)
        root.addLayout(hdr)

        # Tabs
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_chat_tab(), "Chat")
        self.tabs.addTab(self._build_knowledge_tab(), "Knowledge (RAG)")
        self.tabs.addTab(self._build_settings_tab(), "Settings")
        self.tabs.addTab(self._build_history_tab(), "History")
        self.tabs.addTab(self._build_tasks_tab(), "Tasks")
        root.addWidget(self.tabs, 1)

        # Footer telemetry bar
        ftr = QtWidgets.QHBoxLayout()
        self.cost_lbl = QtWidgets.QLabel("Session: 0 tok | $0.0000")
        self.cost_lbl.setStyleSheet(f"font-size: 11px; color: {HEX_MUTED};")
        self.health_lbl = QtWidgets.QLabel("Standby (Offline Ready)")
        self.health_lbl.setStyleSheet(f"font-size: 11px; color: {HEX_MUTED};")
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
        return w

    def _build_history_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QHBoxLayout()
        btn_ref = QtWidgets.QPushButton("Refresh")
        btn_ref.clicked.connect(self.refresh_history)
        top.addWidget(QtWidgets.QLabel("Past Conversations (offline read-only)"))
        top.addStretch(1)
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
        btn_cancel = QtWidgets.QPushButton("Cancel Selected Task")
        btn_cancel.clicked.connect(self._cancel_selected_task)
        lay.addWidget(btn_cancel)
        return w

    def _build_knowledge_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        btns = QtWidgets.QHBoxLayout()
        b_files = QtWidgets.QPushButton("+ Add Files...")
        b_files.clicked.connect(self._pick_files)
        b_zip = QtWidgets.QPushButton("+ Import ZIP...")
        b_zip.clicked.connect(self._pick_zip)
        b_ref = QtWidgets.QPushButton("Refresh")
        b_ref.clicked.connect(self.refresh_knowledge)
        btns.addWidget(b_files)
        btns.addWidget(b_zip)
        btns.addStretch(1)
        btns.addWidget(b_ref)
        lay.addLayout(btns)

        self.rag_prog = QtWidgets.QProgressBar()
        self.rag_prog.setFormat("Ready (files added offline auto-index on Berry start)")
        self.rag_prog.setValue(0)
        lay.addWidget(self.rag_prog)

        self.kb_list = QtWidgets.QListWidget()
        lay.addWidget(self.kb_list, 1)
        self.refresh_knowledge()
        return w

    def _build_settings_tab(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(inner)
        form.setSpacing(8)

        self.settings_banner = QtWidgets.QLabel(
            "Settings save immediately to berry_settings.json (works offline before starting Berry)."
        )
        self.settings_banner.setWordWrap(True)
        self.settings_banner.setStyleSheet(
            f"background: {HEX_BLUSH}; color: {HEX_DARK}; border-radius: 6px; padding: 6px; font-size: 11px;"
        )
        form.addRow(self.settings_banner)

        lbl_rt = QtWidgets.QLabel("— Instant (Real-Time, No Interruption) —")
        lbl_rt.setStyleSheet(f"color: {HEX_TEAL}; font-weight: 700; margin-top: 4px;")
        form.addRow(lbl_rt)

        self.s_confirm = QtWidgets.QCheckBox("Confirm important actions (repo/push/code/image)")
        self.s_transcribe = QtWidgets.QCheckBox("Live transcription (Gemini Transcribe)")
        self.s_wake = QtWidgets.QCheckBox("Voice 'wake up' spotter while sleeping")

        self.s_rag_model = QtWidgets.QComboBox()
        self.s_rag_model.addItems(["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"])
        self.s_coding_model = QtWidgets.QComboBox()
        self.s_coding_model.addItems(["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"])
        self.s_search_model = QtWidgets.QComboBox()
        self.s_search_model.addItems(["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"])
        self.s_image_model = QtWidgets.QComboBox()
        self.s_image_model.addItems([
            "gemini-3.1-flash-lite-image",
            "gemini-3.1-flash-image",
            "gemini-2.5-flash-image",
            "gemini-3-pro-image",
        ])
        self.s_audio_model = QtWidgets.QComboBox()
        self.s_audio_model.addItems(["lyria-3-clip-preview", "lyria-3-pro-preview", "lyria-3.5"])
        self.s_effort = QtWidgets.QComboBox()
        self.s_effort.addItems(["LOW", "MEDIUM", "HIGH"])

        form.addRow(self.s_confirm)
        form.addRow(self.s_transcribe)
        form.addRow(self.s_wake)
        form.addRow("RAG Model (live):", self.s_rag_model)
        form.addRow("Coding/AGY Model (live):", self.s_coding_model)
        form.addRow("Web Search Model (live):", self.s_search_model)
        form.addRow("Image Gen Model (live):", self.s_image_model)
        form.addRow("Audio Gen Model (live):", self.s_audio_model)
        form.addRow("Effort / Thinking (live):", self.s_effort)

        lcd_grid = QtWidgets.QGridLayout()
        self.s_lcd_checks = {}
        labels = {1: "1:Git", 2: "2:Task", 3: "3:Berry", 4: "4:Pi", 5: "5:RAG", 6: "6:Cost"}
        for idx, (pid, lbl) in enumerate(labels.items()):
            cb = QtWidgets.QCheckBox(lbl)
            cb.stateChanged.connect(self._emit_settings)
            self.s_lcd_checks[pid] = cb
            lcd_grid.addWidget(cb, idx // 3, idx % 3)
        form.addRow("LCD Pages (live):", lcd_grid)

        lbl_live = QtWidgets.QLabel("— Live Session Settings (Auto-Reconnects ~1s, Keeps Convo) —")
        lbl_live.setStyleSheet(f"color: {HEX_RED}; font-weight: 700; margin-top: 6px;")
        form.addRow(lbl_live)

        self.s_live_think = QtWidgets.QCheckBox("3.8 Live Extended Thinking (reconnects Live)")
        self.s_rag = QtWidgets.QCheckBox("RAG with Gemini File Search (reconnects Live)")
        self.s_maps = QtWidgets.QCheckBox("Google Maps Grounding (reconnects Live)")
        self.s_cu = QtWidgets.QCheckBox("Computer Use screen control (reconnects Live)")

        form.addRow(self.s_live_think)
        form.addRow(self.s_rag)
        form.addRow(self.s_maps)
        form.addRow(self.s_cu)

        for cb in (self.s_confirm, self.s_transcribe, self.s_live_think, self.s_rag, self.s_maps, self.s_cu, self.s_wake):
            cb.stateChanged.connect(self._emit_settings)
        for combo in (self.s_rag_model, self.s_coding_model, self.s_search_model, self.s_image_model, self.s_audio_model, self.s_effort):
            combo.currentTextChanged.connect(self._emit_settings)

        scroll.setWidget(inner)
        return scroll

    def _emit_settings(self, *_args):
        if self._suppress_settings_emit:
            return
        lcd_pages = [pid for pid, cb in self.s_lcd_checks.items() if cb.isChecked()] or [3]
        patch = {
            "redundancy_confirmation": self.s_confirm.isChecked(),
            "live_transcription": self.s_transcribe.isChecked(),
            "live_extended_thinking": self.s_live_think.isChecked(),
            "rag_enabled": self.s_rag.isChecked(),
            "maps_grounding": self.s_maps.isChecked(),
            "computer_use": self.s_cu.isChecked(),
            "wake_word_enabled": self.s_wake.isChecked(),
            "rag_model": self.s_rag_model.currentText(),
            "coding_model": self.s_coding_model.currentText(),
            "search_model": self.s_search_model.currentText(),
            "image_model": self.s_image_model.currentText(),
            "audio_model": self.s_audio_model.currentText(),
            "effort_level": self.s_effort.currentText(),
            "lcd_pages": lcd_pages,
        }
        if self.ctrl.is_agent_connected():
            self.ctrl.send_cmd("update_settings", settings=patch)
        else:
            save_settings_disk(patch)
            self.settings_banner.setText("Saved to berry_settings.json (will apply as soon as you Start Berry).")

    def apply_settings_from_agent(self, cfg: dict):
        self._suppress_settings_emit = True
        try:
            self.s_confirm.setChecked(bool(cfg.get("redundancy_confirmation", True)))
            self.s_transcribe.setChecked(bool(cfg.get("live_transcription", True)))
            self.s_live_think.setChecked(bool(cfg.get("live_extended_thinking", False)))
            self.s_rag.setChecked(bool(cfg.get("rag_enabled", True)))
            self.s_maps.setChecked(bool(cfg.get("maps_grounding", False)))
            self.s_cu.setChecked(bool(cfg.get("computer_use", False)))
            self.s_wake.setChecked(bool(cfg.get("wake_word_enabled", True)))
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
            pages = set(cfg.get("lcd_pages", [1, 2, 3]))
            for pid, cb in self.s_lcd_checks.items():
                cb.setChecked(pid in pages)
        finally:
            self._suppress_settings_emit = False

    def append_chat(self, who: str, text: str):
        color = HEX_RED if who == "user" else HEX_TEAL
        label = "You" if who == "user" else "Berry"
        self.chat_view.append(f'<p style="margin:4px 0;"><b style="color:{color}">{label}:</b> {linkify_html(text)}</p>')

    def append_links(self, heading: str, links: list[dict]):
        if not links:
            return
        items = []
        for lk in links:
            url = html.escape(lk.get("url", ""))
            title = html.escape(lk.get("title", url))
            items.append(f'• <a href="{url}" style="color:{HEX_RED};">{title}</a>')
        self.chat_view.append(
            f'<div style="background:{HEX_BLUSH}; padding:6px; margin:4px 0; border-radius:6px;">'
            f'<b>{html.escape(heading)}:</b><br>' + "<br>".join(items) + "</div>"
        )

    def show_citations(self, citations: list[dict]):
        if not citations:
            return
        lines, chat_items = [], []
        for c in citations[:5]:
            src = str(c.get("source", "document"))
            pg = c.get("page")
            pg_str = f" (p.{pg})" if pg else ""
            snip = str(c.get("snippet", ""))[:130]
            lines.append(f"• {src}{pg_str}: {snip}")
            chat_items.append(f"• <b>{html.escape(src)}{html.escape(pg_str)}</b>: {html.escape(snip)}")
        self.citation_box.setText("RAG Sources:\n" + "\n".join(lines))
        self.citation_box.show()
        self.chat_view.append(
            f'<div style="background:{HEX_BLUSH}; padding:6px; margin:4px 0; border-radius:6px;">'
            f'<b>📚 RAG Citations:</b><br>' + "<br>".join(chat_items) + "</div>"
        )

    def show_image(self, path: str):
        p = Path(path)
        if p.exists():
            pm = QtGui.QPixmap(str(p))
            if not pm.isNull():
                self.img_preview.setPixmap(pm.scaled(480, 240, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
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

    def refresh_knowledge(self):
        self.kb_list.clear()
        kb_dir = BASE_DIR / "knowledge"
        manifest_files = {}
        mp = kb_dir / ".manifest.json"
        if mp.exists():
            try:
                manifest_files = json.loads(mp.read_text(encoding="utf-8")).get("files", {})
            except Exception:
                pass
        if kb_dir.exists():
            for p in sorted(kb_dir.iterdir()):
                if p.name.startswith(".") or not p.is_file():
                    continue
                status = "indexed" if p.name in manifest_files else "staged (indexes on start)"
                size_kb = p.stat().st_size / 1024.0
                self.kb_list.addItem(f"{p.name}  ({size_kb:.1f} KB — {status})")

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
            [py_bin, str(AGENT_SCRIPT)],
            cwd=str(BASE_DIR),
            stdin=subprocess.DEVNULL,
            stdout=self._agent_log_f,
            stderr=subprocess.STDOUT,
        )
        self.dock.agent_running = True
        self.dock.state = "thinking"
        self.panel.set_agent_running_ui(True, state="starting…", power_state="active")
        self.panel.append_chat("berry", "Starting Berry Good Listener w/ RAG…")
        self.berry_bubble.set_text("Starting Berry Good Listener w/ RAG…", label="Berry", hold_s=6.0)

    def stop_agent_process(self):
        if self.ipc and self.ipc.connected:
            self.ipc.send_command("shutdown")
        proc, self._agent_proc = self._agent_proc, None
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.terminate()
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
        px = max(screen.left() + 8, (screen.width() - self.panel.width()) // 2)
        py = max(screen.top() + 8, (screen.height() - self.panel.height()) // 2)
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
            px = max(screen.left() + 8, self.dock.x() - self.panel.width() - 10)
            py = max(screen.top() + 8, min(screen.bottom() - self.panel.height() - 8, self.dock.y() - 320))
            self.panel.move(px, py)
            self.panel.refresh_history()
            self.panel.refresh_knowledge()
            self.panel.show()
            self.panel.raise_()
            self.panel.activateWindow()

    def _sync_bubbles_pos(self):
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        dock_geo = self.dock.geometry()

        bx = max(screen.left() + 8, dock_geo.left() - self.berry_bubble.width() - 10)
        by = max(screen.top() + 8, min(screen.bottom() - self.berry_bubble.height() - 8, dock_geo.bottom() - self.berry_bubble.height()))
        self.berry_bubble.move(bx, by)

        ux = max(screen.left() + 8, dock_geo.left() - self.user_bubble.width() - 10)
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
                self.user_bubble.set_listening(self.dock.state == "listening", spec)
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
                if who == "user" and op in ("interim", "add") and txt:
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
                self.panel.rag_prog.setValue(pct)
                self.panel.rag_prog.setFormat(f"Indexing {done}/{total}: {m.get('current', '')}")
                if done >= total:
                    self.panel.refresh_knowledge()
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
