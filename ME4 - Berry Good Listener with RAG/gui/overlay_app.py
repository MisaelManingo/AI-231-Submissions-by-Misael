#!/usr/bin/env python3
"""
Berry Good Listener w/ RAG (ME4) — Clippy-Style Always-On-Top Overlay GUI (PyQt5)

Features:
- Collapsed Dock: Small Berry icon (assets/logo.svg) docked at screen edge, always on top,
  transparent, non-focus-stealing, with state-colored animated ring
  (idle, listening, thinking, speaking, paused, error).
- Floating Speech Bubble: Auto-hiding, click-through, non-focus-stealing bubble showing
  short live transcript and a lightweight 12-bar live spectrogram while listening.
- Expanded Panel (click Berry): Minimalist white/pink interface with:
    * Chat (current conversation + full RAG citation details + generated images)
    * History (read-only past conversations from conversations/*.md)
    * Tasks (live background tasks with step, elapsed time, and Cancel button)
    * Knowledge (add files / import ZIP + live RAG indexing progress)
    * Settings (all toggles & model dropdowns, hot-applied over IPC)
    * Explicit Pause (Hide) and Stop (Full Shutdown) controls + live token/cost badge
- Lightweight Pi 5 rendering: 20 FPS max when animating, 2.5 FPS when idle/paused.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import signal
import sys
import time
from pathlib import Path
from typing import Optional

from PyQt5 import QtCore, QtGui, QtWidgets

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent.ipc import DEFAULT_IPC_SOCKET, GUIIPCClient


# Official Berry Good Listener minimalist white/pink palette
HEX_BG = "#FFFFFF"
HEX_BLUSH = "#F9E8ED"
HEX_ROSE = "#E87092"
HEX_RED = "#C51A4A"
HEX_DARK = "#1A2126"
HEX_MUTED = "#6B7280"
HEX_BORDER = "#F1D4DD"

STATE_COLORS = {
    "idle": QtGui.QColor("#E87092"),
    "listening": QtGui.QColor("#C51A4A"),
    "thinking": QtGui.QColor("#5B3FA8"),
    "speaking": QtGui.QColor("#1E88A8"),
    "paused": QtGui.QColor("#9CA3AF"),
    "error": QtGui.QColor("#DC2626"),
}

STYLESHEET = f"""
QWidget#ExpandedRoot {{
    background-color: {HEX_BG};
    border: 1.5px solid {HEX_BORDER};
    border-radius: 14px;
    color: {HEX_DARK};
    font-family: "Roboto Mono", "DejaVu Sans Mono", monospace;
    font-size: 11px;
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
    padding: 6px 12px;
    margin-right: 3px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    font-weight: 600;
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
    padding: 5px 10px;
    font-weight: 600;
}}
QPushButton:hover {{
    background-color: {HEX_ROSE};
    color: #FFFFFF;
}}
QPushButton#StopBtn {{
    background-color: {HEX_RED};
    color: #FFFFFF;
    border: none;
}}
QPushButton#StopBtn:hover {{
    background-color: #9F1239;
}}
QComboBox, QLineEdit, QTextEdit, QListWidget {{
    background-color: #FFFFFF;
    border: 1px solid {HEX_BORDER};
    border-radius: 6px;
    padding: 4px;
    color: {HEX_DARK};
}}
QProgressBar {{
    border: 1px solid {HEX_BORDER};
    border-radius: 5px;
    text-align: center;
    background: {HEX_BLUSH};
    height: 16px;
}}
QProgressBar::chunk {{
    background-color: {HEX_RED};
    border-radius: 4px;
}}
"""


def load_berry_pixmap(size: int = 56) -> QtGui.QPixmap:
    """Loads assets/logo.svg (extracting embedded high-res PNG if present) scaled crisply."""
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
    # Clean fallback vector badge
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


class SpeechBubbleWidget(QtWidgets.QWidget):
    """Click-through, non-focus-stealing speech bubble + 12-bar live spectrogram."""

    def __init__(self):
        super().__init__(
            None,
            QtCore.Qt.FramelessWindowHint
            | QtCore.Qt.WindowStaysOnTopHint
            | QtCore.Qt.Tool
            | QtCore.Qt.WindowDoesNotAcceptFocus
            | QtCore.Qt.WindowTransparentForInput,
        )
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WA_ShowWithoutActivating, True)
        self.setFixedSize(310, 92)
        self.text = ""
        self.who = "berry"
        self.state = "idle"
        self.spectrum = [0.0] * 12
        self.visible_until = 0.0

    def update_content(self, text: str, who: str = "berry", hold_s: float = 4.5):
        self.text = text.strip()[-180:]
        self.who = who
        self.visible_until = time.monotonic() + hold_s
        if not self.isVisible():
            self.show()
        self.update()

    def update_audio(self, state: str, spectrum: list[float]):
        self.state = state
        if len(spectrum) == 12:
            self.spectrum = list(spectrum)
        if state == "listening":
            self.visible_until = max(self.visible_until, time.monotonic() + 1.2)
            if not self.isVisible():
                self.show()
        elif self.isVisible() and time.monotonic() > self.visible_until:
            self.hide()
            return
        if self.isVisible():
            self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = self.rect().adjusted(4, 4, -4, -4)

        # Bubble card
        bg = QtGui.QColor(255, 255, 255, 242)
        border = STATE_COLORS.get(self.state, QtGui.QColor(HEX_ROSE))
        p.setBrush(bg)
        p.setPen(QtGui.QPen(border, 1.8))
        p.drawRoundedRect(rect, 12, 12)

        # Live 12-bar spectrogram while user is speaking
        text_bottom = rect.bottom() - 8
        if self.state == "listening":
            spec_h = 26
            spec_y = rect.bottom() - spec_h - 6
            text_bottom = spec_y - 4
            bar_area_w = rect.width() - 24
            bar_w = max(6, int(bar_area_w / 12) - 4)
            x0 = rect.left() + 12
            p.setPen(QtCore.Qt.NoPen)
            for i, val in enumerate(self.spectrum):
                h = max(3, int(val * spec_h))
                color = QtGui.QColor(HEX_RED if i % 2 == 0 else HEX_ROSE)
                p.setBrush(color)
                bx = x0 + i * (bar_w + 4)
                p.drawRoundedRect(bx, spec_y + (spec_h - h), bar_w, h, 2, 2)

        # Short status / transcript text
        display_text = self.text or ("Listening..." if self.state == "listening" else "")
        p.setPen(QtGui.QColor(HEX_DARK))
        p.setFont(QtGui.QFont("Roboto Mono", 9))
        text_rect = QtCore.QRect(rect.left() + 12, rect.top() + 8, rect.width() - 24, max(20, text_bottom - rect.top() - 8))
        p.drawText(text_rect, QtCore.Qt.TextWordWrap | QtCore.Qt.AlignVCenter, display_text)
        p.end()


class BerryDockWidget(QtWidgets.QWidget):
    """Collapsed always-on-top Clippy-style Berry icon docked at the screen edge."""

    clicked = QtCore.pyqtSignal()
    pause_toggled = QtCore.pyqtSignal()
    stop_requested = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__(
            None,
            QtCore.Qt.FramelessWindowHint
            | QtCore.Qt.WindowStaysOnTopHint
            | QtCore.Qt.Tool
            | QtCore.Qt.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WA_ShowWithoutActivating, True)
        self.setFixedSize(82, 82)
        self.setCursor(QtCore.Qt.PointingHandCursor)

        self.logo = load_berry_pixmap(52)
        self.state = "idle"
        self.power_state = "active"
        self.level = 0.0
        self.phase = 0.0
        self._drag_pos: Optional[QtCore.QPoint] = None
        self._dragged = False

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        ring_color = STATE_COLORS.get(self.state, QtGui.QColor(HEX_ROSE))

        # Subtle state-reactive pulse radius
        pulse = 0.0
        if self.state in ("listening", "speaking"):
            pulse = 5.0 * min(1.0, self.level * 2.5) + 1.5 * math.sin(self.phase * 2.2)
        elif self.state == "thinking":
            pulse = 2.5 * (0.5 + 0.5 * math.sin(self.phase * 1.6))
        elif self.state == "error":
            pulse = 3.0 * abs(math.sin(self.phase * 3.0))

        # Outer glow ring
        outer_r = 34.0 + pulse
        glow = QtGui.QColor(ring_color)
        glow.setAlpha(70 if self.state != "paused" else 35)
        p.setBrush(glow)
        p.setPen(QtCore.Qt.NoPen)
        p.drawEllipse(QtCore.QPointF(cx, cy), outer_r, outer_r)

        # Crisp white pill backing
        p.setBrush(QtGui.QColor("#FFFFFF" if self.power_state != "paused" else "#F3F4F6"))
        p.setPen(QtGui.QPen(ring_color, 2.6))
        p.drawEllipse(QtCore.QPointF(cx, cy), 31.0, 31.0)

        # Centered Berry icon
        if self.power_state == "paused":
            p.setOpacity(0.50)
        lx = int(cx - self.logo.width() / 2)
        ly = int(cy - self.logo.height() / 2)
        p.drawPixmap(lx, ly, self.logo)
        p.setOpacity(1.0)

        # Tiny status indicator badge
        if self.power_state == "paused":
            p.setBrush(QtGui.QColor("#6B7280"))
            p.setPen(QtCore.Qt.NoPen)
            p.drawRoundedRect(self.width() - 32, 4, 28, 16, 6, 6)
            p.setPen(QtGui.QColor("#FFFFFF"))
            p.setFont(QtGui.QFont("Sans", 7, QtGui.QFont.Bold))
            p.drawText(QtCore.QRect(self.width() - 32, 4, 28, 16), QtCore.Qt.AlignCenter, "Zzz")
        p.end()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self._drag_pos = event.globalPos() - self.frameGeometry().topLeft()
            self._dragged = False
        elif event.button() == QtCore.Qt.RightButton:
            menu = QtWidgets.QMenu(self)
            a_open = menu.addAction("Expand / Collapse")
            a_pause = menu.addAction("Wake Berry" if self.power_state == "paused" else "Pause Berry (Sleep)")
            menu.addSeparator()
            a_stop = menu.addAction("Stop Berry (Shutdown)")
            chosen = menu.exec_(event.globalPos())
            if chosen == a_open:
                self.clicked.emit()
            elif chosen == a_pause:
                self.pause_toggled.emit()
            elif chosen == a_stop:
                self.stop_requested.emit()

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and (event.buttons() & QtCore.Qt.LeftButton):
            new_pos = event.globalPos() - self._drag_pos
            if (new_pos - self.pos()).manhattanLength() > 5:
                self._dragged = True
            self.move(new_pos)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            was_drag = self._dragged
            self._drag_pos = None
            self._dragged = False
            if not was_drag:
                self.clicked.emit()


class ExpandedPanelWindow(QtWidgets.QWidget):
    """Expandable white/pink Berry workspace (Chat, History, Tasks, Knowledge, Settings)."""

    def __init__(self, send_cmd):
        super().__init__(
            None,
            QtCore.Qt.Window | QtCore.Qt.WindowStaysOnTopHint,
        )
        self.setObjectName("ExpandedRoot")
        self.setWindowTitle("Berry Good Listener w/ RAG")
        self.setStyleSheet(STYLESHEET)
        self.resize(520, 620)
        self.send_cmd = send_cmd
        self._suppress_settings_emit = False
        self._build_ui()

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Header
        hdr = QtWidgets.QHBoxLayout()
        icon_lbl = QtWidgets.QLabel()
        icon_lbl.setPixmap(load_berry_pixmap(32))
        hdr.addWidget(icon_lbl)

        title_box = QtWidgets.QVBoxLayout()
        title_lbl = QtWidgets.QLabel("Berry Good Listener w/ RAG")
        title_lbl.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {HEX_RED};")
        self.status_lbl = QtWidgets.QLabel("Status: idle | Online")
        self.status_lbl.setStyleSheet(f"font-size: 10px; color: {HEX_MUTED};")
        title_box.addWidget(title_lbl)
        title_box.addWidget(self.status_lbl)
        hdr.addLayout(title_box, 1)

        self.btn_pause = QtWidgets.QPushButton("Pause")
        self.btn_pause.clicked.connect(lambda: self.send_cmd("toggle_pause"))
        self.btn_hide = QtWidgets.QPushButton("Collapse")
        self.btn_hide.clicked.connect(self.hide)
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_stop.setObjectName("StopBtn")
        self.btn_stop.clicked.connect(lambda: self.send_cmd("shutdown"))
        hdr.addWidget(self.btn_pause)
        hdr.addWidget(self.btn_hide)
        hdr.addWidget(self.btn_stop)
        root.addLayout(hdr)

        # Tabs
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_chat_tab(), "Chat")
        self.tabs.addTab(self._build_history_tab(), "History")
        self.tabs.addTab(self._build_tasks_tab(), "Tasks")
        self.tabs.addTab(self._build_knowledge_tab(), "Knowledge")
        self.tabs.addTab(self._build_settings_tab(), "Settings")
        root.addWidget(self.tabs, 1)

        # Footer telemetry bar (Tokens / Cost / Health)
        ftr = QtWidgets.QHBoxLayout()
        self.cost_lbl = QtWidgets.QLabel("Session: 0 tokens | $0.0000")
        self.cost_lbl.setStyleSheet(f"font-size: 10px; color: {HEX_MUTED};")
        self.health_lbl = QtWidgets.QLabel("RTT: -- ms")
        self.health_lbl.setStyleSheet(f"font-size: 10px; color: {HEX_MUTED};")
        ftr.addWidget(self.cost_lbl, 1)
        ftr.addWidget(self.health_lbl)
        root.addLayout(ftr)

    def _build_chat_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.chat_view = QtWidgets.QTextEdit()
        self.chat_view.setReadOnly(True)
        lay.addWidget(self.chat_view, 1)

        self.citation_box = QtWidgets.QLabel("")
        self.citation_box.setWordWrap(True)
        self.citation_box.setStyleSheet(
            f"background: {HEX_BLUSH}; border-radius: 6px; padding: 6px; font-size: 10px; color: {HEX_DARK};"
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
        top.addWidget(QtWidgets.QLabel("Past Conversations (read-only)"))
        top.addStretch(1)
        top.addWidget(btn_ref)
        lay.addLayout(top)

        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.hist_list = QtWidgets.QListWidget()
        self.hist_list.currentItemChanged.connect(self._on_history_selected)
        self.hist_view = QtWidgets.QTextEdit()
        self.hist_view.setReadOnly(True)
        split.addWidget(self.hist_list)
        split.addWidget(self.hist_view)
        split.setSizes([150, 320])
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
        b_files = QtWidgets.QPushButton("Add Files...")
        b_files.clicked.connect(self._pick_files)
        b_zip = QtWidgets.QPushButton("Import ZIP...")
        b_zip.clicked.connect(self._pick_zip)
        b_ref = QtWidgets.QPushButton("Refresh")
        b_ref.clicked.connect(self.refresh_knowledge)
        btns.addWidget(b_files)
        btns.addWidget(b_zip)
        btns.addStretch(1)
        btns.addWidget(b_ref)
        lay.addLayout(btns)

        self.rag_prog = QtWidgets.QProgressBar()
        self.rag_prog.setFormat("Idle")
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

        self.s_confirm = QtWidgets.QCheckBox("Confirm important actions (repo/push/code/image)")
        self.s_confirm.setChecked(True)
        self.s_transcribe = QtWidgets.QCheckBox("Live transcription (Gemini Transcribe)")
        self.s_transcribe.setChecked(True)
        self.s_live_think = QtWidgets.QCheckBox("3.8 Live Extended Thinking (off = standard Live)")
        self.s_rag = QtWidgets.QCheckBox("RAG with Gemini File Search")
        self.s_rag.setChecked(True)
        self.s_maps = QtWidgets.QCheckBox("Google Maps Grounding")
        self.s_cu = QtWidgets.QCheckBox("Computer Use (Pi screen view & control)")
        self.s_wake = QtWidgets.QCheckBox("Voice 'wake up' spotter while paused")
        self.s_wake.setChecked(True)

        self.s_coding_model = QtWidgets.QComboBox()
        self.s_coding_model.addItems(["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"])
        self.s_coding_model.setCurrentText("gemini-3.8-flash")

        self.s_search_model = QtWidgets.QComboBox()
        self.s_search_model.addItems(["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"])
        self.s_search_model.setCurrentText("gemini-3.8-flash")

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
        self.s_effort.setCurrentText("MEDIUM")

        form.addRow(self.s_confirm)
        form.addRow(self.s_transcribe)
        form.addRow(self.s_live_think)
        form.addRow(self.s_rag)
        form.addRow(self.s_maps)
        form.addRow(self.s_cu)
        form.addRow(self.s_wake)
        form.addRow("Coding/AGY Model:", self.s_coding_model)
        form.addRow("Web Search Model:", self.s_search_model)
        form.addRow("Image Gen Model:", self.s_image_model)
        form.addRow("Audio Gen Model:", self.s_audio_model)
        form.addRow("Effort / Thinking:", self.s_effort)

        # LCD Dashboard page checkboxes (1..6)
        lcd_row = QtWidgets.QHBoxLayout()
        self.s_lcd_checks = {}
        labels = {1: "1:Git", 2: "2:Task", 3: "3:Berry", 4: "4:Pi", 5: "5:RAG", 6: "6:Cost"}
        for pid, lbl in labels.items():
            cb = QtWidgets.QCheckBox(lbl)
            cb.setChecked(pid in (1, 2, 3))
            cb.stateChanged.connect(self._emit_settings)
            self.s_lcd_checks[pid] = cb
            lcd_row.addWidget(cb)
        form.addRow("LCD Pages:", lcd_row)

        for cb in (self.s_confirm, self.s_transcribe, self.s_live_think, self.s_rag, self.s_maps, self.s_cu, self.s_wake):
            cb.stateChanged.connect(self._emit_settings)
        for combo in (self.s_coding_model, self.s_search_model, self.s_image_model, self.s_audio_model, self.s_effort):
            combo.currentTextChanged.connect(self._emit_settings)

        scroll.setWidget(inner)
        return scroll

    def _emit_settings(self, *_args):
        if self._suppress_settings_emit:
            return
        lcd_pages = [pid for pid, cb in self.s_lcd_checks.items() if cb.isChecked()] or [3]
        self.send_cmd(
            "update_settings",
            settings={
                "redundancy_confirmation": self.s_confirm.isChecked(),
                "live_transcription": self.s_transcribe.isChecked(),
                "live_extended_thinking": self.s_live_think.isChecked(),
                "rag_enabled": self.s_rag.isChecked(),
                "maps_grounding": self.s_maps.isChecked(),
                "computer_use": self.s_cu.isChecked(),
                "wake_word_enabled": self.s_wake.isChecked(),
                "coding_model": self.s_coding_model.currentText(),
                "search_model": self.s_search_model.currentText(),
                "image_model": self.s_image_model.currentText(),
                "audio_model": self.s_audio_model.currentText(),
                "effort_level": self.s_effort.currentText(),
                "lcd_pages": lcd_pages,
            },
        )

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

    def append_chat(self, who: str, text: str, citations: Optional[list] = None):
        color = HEX_RED if who == "user" else "#1E88A8"
        label = "You" if who == "user" else "Berry"
        esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.chat_view.append(f'<b style="color:{color}">{label}:</b> {esc}')
        if citations:
            lines = [f"• {c.get('source', 'doc')} (p.{c.get('page', '?')}): {c.get('snippet', '')[:120]}" for c in citations]
            self.citation_box.setText("Sources:\n" + "\n".join(lines))
            self.citation_box.show()

    def show_image(self, path: str):
        p = Path(path)
        if p.exists():
            pm = QtGui.QPixmap(str(p))
            if not pm.isNull():
                self.img_preview.setPixmap(pm.scaled(460, 240, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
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
                self.send_cmd("cancel_task", task_id=tid)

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
        if kb_dir.exists():
            for p in sorted(kb_dir.iterdir()):
                if p.name.startswith("."):
                    continue
                self.kb_list.addItem(p.name)

    def _pick_files(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Add Documents to Berry Knowledge Base",
            str(Path.home()),
            "Documents (*.pdf *.docx *.pptx *.md *.txt *.csv *.xlsx *.png *.jpg *.jpeg);;All Files (*)",
        )
        if files:
            self.send_cmd("import_files", paths=files)

    def _pick_zip(self):
        zpath, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Import ZIP Archive into Knowledge Base", str(Path.home()), "ZIP Archives (*.zip)"
        )
        if zpath:
            self.send_cmd("import_zip", path=zpath)


class BerryOverlayController(QtCore.QObject):
    """Coordinates Dock, SpeechBubble, ExpandedPanel, IPC polling, and adaptive FPS."""

    def __init__(self, socket_path: Path = DEFAULT_IPC_SOCKET, test_mode: bool = False):
        super().__init__()
        self.test_mode = test_mode
        self.ipc = None if test_mode else GUIIPCClient(socket_path)
        self.dock = BerryDockWidget()
        self.bubble = SpeechBubbleWidget()
        self.panel = ExpandedPanelWindow(self._send_cmd)

        self.dock.clicked.connect(self._on_dock_clicked)
        self.dock.pause_toggled.connect(lambda: self._send_cmd("toggle_pause"))
        self.dock.stop_requested.connect(self._request_stop)

        # Position dock at bottom-right screen edge
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        self.dock.move(screen.right() - self.dock.width() - 14, screen.bottom() - self.dock.height() - 40)
        self.dock.show()
        self._sync_bubble_pos()

        self._t0 = time.monotonic()
        self._ai_accum = ""
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(50)  # 20 FPS active; relaxes automatically when idle

    def _send_cmd(self, cmd: str, **kwargs):
        if cmd == "shutdown":
            self._request_stop()
            return
        if self.ipc:
            self.ipc.send_command(cmd, **kwargs)

    def _request_stop(self):
        if self.ipc:
            self.ipc.send_command("shutdown")
        QtWidgets.QApplication.quit()

    def _on_dock_clicked(self):
        if self.dock.power_state == "paused":
            self._send_cmd("set_power_state", state="active")
        if self.panel.isVisible():
            self.panel.hide()
        else:
            screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
            px = max(screen.left() + 10, self.dock.x() - self.panel.width() - 12)
            py = max(screen.top() + 10, min(screen.bottom() - self.panel.height() - 10, self.dock.y() - 300))
            self.panel.move(px, py)
            self.panel.refresh_history()
            self.panel.refresh_knowledge()
            self.panel.show()
            self.panel.raise_()
            self.panel.activateWindow()

    def _sync_bubble_pos(self):
        bx = max(10, self.dock.x() - self.bubble.width() - 10)
        by = max(10, self.dock.y() - 6)
        self.bubble.move(bx, by)

    def _tick(self):
        now = time.monotonic()
        if self.test_mode:
            cyc = (now - self._t0) % 12.0
            if cyc < 3:
                st, lvl, spec = "idle", 0.0, [0.0] * 12
            elif cyc < 6:
                st, lvl = "listening", 0.45
                spec = [round(0.3 + 0.5 * abs(math.sin(now * 6 + i * 0.5)), 2) for i in range(12)]
                self.bubble.update_content("Listening (test mode)...", "user", 1.5)
            elif cyc < 9:
                st, lvl, spec = "thinking", 0.0, [0.0] * 12
            else:
                st, lvl, spec = "speaking", 0.5, [0.0] * 12
                self.bubble.update_content("Berry speaking in Clippy overlay!", "berry", 1.5)
            self.dock.state, self.dock.level = st, lvl
            self.dock.phase += 0.15
            self._sync_bubble_pos()
            self.bubble.update_audio(st, spec)
            self.dock.update()
            return

        msgs = self.ipc.poll_messages() if self.ipc else []
        for m in msgs:
            mtype = m.get("type")
            if mtype == "state":
                self.dock.state = m.get("state", "idle")
                self.dock.power_state = m.get("power_state", "active")
                self.dock.level = float(m.get("level", 0.0))
                spec = m.get("spectrum") or [0.0] * 12
                self.bubble.update_audio(self.dock.state, spec)
                self.panel.btn_pause.setText("Wake" if self.dock.power_state == "paused" else "Pause")
                self.panel.status_lbl.setText(f"State: {self.dock.state} ({self.dock.power_state})")
            elif mtype == "power":
                ps = m.get("power_state", "active")
                self.dock.power_state = ps
                if ps == "stopped":
                    QtWidgets.QApplication.quit()
                    return
            elif mtype == "tr":
                who, op, txt = m.get("who", ""), m.get("op", ""), m.get("text", "")
                cits = m.get("citations")
                if who == "user" and op in ("interim", "add") and txt:
                    self.bubble.update_content(txt, "user", 4.0)
                    if op == "add":
                        self.panel.append_chat("user", txt)
                elif who == "ai":
                    if op == "append":
                        self._ai_accum += txt
                        self.bubble.update_content(self._ai_accum, "berry", 5.0)
                    elif op in ("end", "interrupt"):
                        if self._ai_accum:
                            self.panel.append_chat("berry", self._ai_accum + ("…" if op == "interrupt" else ""), cits)
                            self._ai_accum = ""
                    elif op == "ignore":
                        self._ai_accum = ""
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
                    self.bubble.update_content(m.get("message", f"Network {st}"), "berry", 6.0)
            elif mtype == "settings":
                self.panel.apply_settings_from_agent(m.get("settings", {}))
            elif mtype == "img":
                self.panel.show_image(m.get("path", ""))

        # Adaptive FPS: 20 FPS while animating, 2.5 FPS when idle/paused
        animating = self.dock.state in ("listening", "speaking", "thinking", "error")
        target_ms = 50 if animating else 400
        if self._timer.interval() != target_ms:
            self._timer.setInterval(target_ms)

        if animating:
            self.dock.phase += 0.22
        self._sync_bubble_pos()
        self.dock.update()


def main():
    parser = argparse.ArgumentParser(description="Berry Good Listener w/ RAG Overlay GUI")
    parser.add_argument("--test-mode", action="store_true", help="Run standalone visual animation cycle")
    parser.add_argument("--socket", type=str, default=str(DEFAULT_IPC_SOCKET))
    args = parser.parse_args()

    # Use XCB (X11/Xwayland) when DISPLAY is available so always-on-top & screen-edge move() work reliably
    if os.environ.get("DISPLAY") and not os.environ.get("QT_QPA_PLATFORM"):
        os.environ["QT_QPA_PLATFORM"] = "xcb"

    app = QtWidgets.QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())

    _ctrl = BerryOverlayController(socket_path=Path(args.socket), test_mode=args.test_mode)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
