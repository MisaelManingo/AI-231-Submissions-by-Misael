#!/usr/bin/env python3
"""
Pluggable Rotating 20x4 I2C LCD Dashboard for Berry Good Listener w/ RAG (ME4).

Section 16 pages (user-selectable in settings; default pages 1-3 + state icon):
  1. Git      : repo/branch/dirty flag + last push / GitHub Pages status
  2. Task     : running task name, current step, elapsed time
  3. Berry    : state icon + Berry state, Live connection status, Wi-Fi/API RTT
  4. Pi Health: CPU temp (vcgencmd), throttle flag, 1-min load average
  5. RAG      : indexing progress (done/total) + last cited source
  6. Economy  : session total tokens + estimated USD cost

Uses ME3's non-blocking async LCD writer thread so I2C writes never affect audio.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from tools.github_tools import get_cached_git_summary


# HD44780 5x8 CGRAM custom state icons (slots 0..5)
CGRAM_ICONS: dict[str, tuple[int, list[int]]] = {
    "idle": (0, [0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E, 0x00, 0x00]),       # calm circle
    "listening": (1, [0x04, 0x0E, 0x0E, 0x0E, 0x1F, 0x04, 0x0E, 0x00]),  # mic
    "thinking": (2, [0x00, 0x00, 0x15, 0x00, 0x15, 0x00, 0x00, 0x00]),   # dots
    "speaking": (3, [0x02, 0x06, 0x1E, 0x1E, 0x06, 0x02, 0x00, 0x00]),   # speaker
    "paused": (4, [0x1F, 0x02, 0x04, 0x08, 0x1F, 0x00, 0x00, 0x00]),     # Zzz
    "error": (5, [0x04, 0x04, 0x04, 0x04, 0x00, 0x04, 0x00, 0x00]),      # !
}

ASCII_STATE_BADGE = {
    "idle": "o",
    "listening": "*",
    "thinking": "~",
    "speaking": ">",
    "paused": "Z",
    "error": "!",
}


def _read_pi_health() -> tuple[str, str, str]:
    """Reads Pi 5 CPU temp, throttle hex, and 1-min load average safely."""
    temp_str = "--.-C"
    throt_str = "OK"
    try:
        out = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True, timeout=1.5).stdout
        m = re.search(r"temp=([0-9.]+)", out)
        if m:
            temp_str = f"{float(m.group(1)):.1f}C"
    except Exception:
        try:
            raw = Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()
            temp_str = f"{int(raw)/1000.0:.1f}C"
        except Exception:
            pass

    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=1.5).stdout
        m = re.search(r"throttled=(0x[0-9a-fA-F]+)", out)
        if m:
            val = int(m.group(1), 16)
            throt_str = "OK" if val == 0 else f"THR:{m.group(1)}"
    except Exception:
        pass

    try:
        load1 = os.getloadavg()[0]
        load_str = f"{load1:.2f}"
    except Exception:
        load_str = "--"
    return temp_str, throt_str, load_str


class LCDDashboard:
    """Pluggable rotating 20x4 I2C LCD dashboard."""

    def __init__(
        self,
        lcd,
        settings_mgr=None,
        task_mgr=None,
        token_tracker=None,
        rag_engine=None,
        workspace_dir: Optional[Path] = None,
        agent_ref=None,
    ):
        self.lcd = lcd
        self.settings_mgr = settings_mgr
        self.task_mgr = task_mgr
        self.token_tracker = token_tracker
        self.rag_engine = rag_engine
        self.workspace_dir = workspace_dir
        self.agent_ref = agent_ref

        self._pages: dict[int, Callable[[], list[str]]] = {
            1: self._render_git_page,
            2: self._render_task_page,
            3: self._render_berry_page,
            4: self._render_pi_health_page,
            5: self._render_rag_page,
            6: self._render_economy_page,
        }
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._page_cursor = 0
        self._cgram_loaded = False
        self._init_cgram()

    def _init_cgram(self) -> None:
        raw_lcd = getattr(self.lcd, "lcd", None)
        if raw_lcd is not None and not getattr(self.lcd, "mock", True):
            try:
                for _state, (slot, bitmap) in CGRAM_ICONS.items():
                    raw_lcd.create_char(slot, bitmap)
                self._cgram_loaded = True
            except Exception:
                self._cgram_loaded = False

    def register_page(self, page_id: int, renderer: Callable[[], list[str]]) -> None:
        self._pages[int(page_id)] = renderer

    def _state_glyph(self, state: str) -> str:
        st = (state or "idle").lower()
        if self._cgram_loaded and st in CGRAM_ICONS:
            return chr(CGRAM_ICONS[st][0])
        return ASCII_STATE_BADGE.get(st, "o")

    def _get_berry_state(self) -> str:
        if self.agent_ref is not None:
            pctrl = getattr(self.agent_ref, "power_ctrl", None)
            if pctrl is not None and getattr(pctrl.state, "value", "") == "paused":
                return "paused"
            if getattr(self.agent_ref, "offline_mode", False):
                return "error"
            ipc = getattr(self.agent_ref, "ipc", None)
            if ipc is not None:
                return getattr(ipc, "_state", "idle")
        return "idle"

    def _header(self, title: str, page_id: int) -> str:
        glyph = self._state_glyph(self._get_berry_state())
        return f"{glyph} {title:<14} P{page_id}"[:20]

    def _render_git_page(self) -> list[str]:
        g = get_cached_git_summary(self.workspace_dir)
        repo = (g.get("repo") or "ME4")[:14]
        branch = (g.get("branch") or "main")[:12]
        dirty = "*" if g.get("dirty") else "clean"
        push = g.get("last_push") or "--"
        pages = "Pages:ON" if g.get("pages_url") else "Pages:--"
        return [
            self._header("GIT STATUS", 1),
            f"Repo:{repo}",
            f"Br:{branch} ({dirty})",
            f"Push:{push:<4} {pages}",
        ]

    def _render_task_page(self) -> list[str]:
        active = self.task_mgr.active_task() if self.task_mgr else None
        if active:
            return [
                self._header("ACTIVE TASK", 2),
                f"{active['name'][:20]}",
                f"{active['step'][:20]}",
                f"Elapsed: {active['elapsed_s']:.0f}s",
            ]
        tasks = self.task_mgr.list_tasks() if self.task_mgr else []
        last = tasks[-1] if tasks else None
        return [
            self._header("TASKS", 2),
            "No running tasks",
            f"Last:{last['name'][:15]}" if last else "Ready for jobs",
            f"Status:{last['status']}" if last else "Idle",
        ]

    def _render_berry_page(self) -> list[str]:
        st = self._get_berry_state().upper()
        llm = getattr(self.agent_ref, "llm", None) if self.agent_ref else None
        live = "CONNECTED" if (llm and getattr(llm, "live_connected", False)) else "OFFLINE"
        hr = getattr(self.agent_ref, "health_report", None) if self.agent_ref else None
        rtt = (hr.live_rtt_ms or hr.rest_rtt_ms) if hr else None
        rtt_s = f"{rtt:.0f}ms" if rtt is not None else "--ms"
        return [
            self._header("BERRY LIVE", 3),
            f"State: {st[:13]}",
            f"Live : {live[:13]}",
            f"Wi-Fi RTT: {rtt_s}",
        ]

    def _render_pi_health_page(self) -> list[str]:
        temp_s, throt_s, load_s = _read_pi_health()
        return [
            self._header("PI 5 HEALTH", 4),
            f"CPU Temp: {temp_s}",
            f"Throttle: {throt_s}",
            f"Load 1m : {load_s}",
        ]

    def _render_rag_page(self) -> list[str]:
        rag = self.rag_engine
        done = getattr(rag, "indexing_done", 0) if rag else 0
        total = getattr(rag, "indexing_total", 0) if rag else 0
        cited = (getattr(rag, "last_cited_source", "") or "none")[:14]
        files_n = len(rag.manifest.get("files", {})) if (rag and getattr(rag, "manifest", None)) else 0
        return [
            self._header("RAG INDEX", 5),
            f"Docs: {files_n} ({done}/{total})",
            f"Cite: {cited}",
            "Store: embedding-2",
        ]

    def _render_economy_page(self) -> list[str]:
        snap = self.token_tracker.snapshot() if self.token_tracker else {"total_tokens": 0, "cost_usd": 0.0, "cached_tokens": 0}
        return [
            self._header("SESSION COST", 6),
            f"Tok: {snap['total_tokens']:,}"[:20],
            f"Cached: {snap['cached_tokens']:,}"[:20],
            f"Est: ${snap['cost_usd']:.4f} USD",
        ]

    def render_page(self, page_id: int) -> list[str]:
        fn = self._pages.get(int(page_id), self._render_berry_page)
        lines = fn()
        padded = [f"{str(line):<20}"[:20] for line in lines[:4]]
        while len(padded) < 4:
            padded.append(" " * 20)
        return padded

    def active_page_ids(self) -> list[int]:
        if self.settings_mgr is not None:
            pages = [p for p in self.settings_mgr.current.lcd_pages if p in self._pages]
            if pages:
                return pages
        return [1, 2, 3]

    def step_once(self) -> int:
        pages = self.active_page_ids()
        pid = pages[self._page_cursor % len(pages)]
        self._page_cursor = (self._page_cursor + 1) % len(pages)
        lines = self.render_page(pid)
        for row, text in enumerate(lines):
            self.lcd.set_line(row, text)
        self.lcd.flush(force=True)
        return pid

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="lcd-dashboard", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            try:
                self.step_once()
            except Exception as exc:
                print(f"⚠️ [LCD DASHBOARD]: {exc}", flush=True)
            interval = self.settings_mgr.current.lcd_rotate_s if self.settings_mgr else 5.0
            end = time.monotonic() + max(1.5, float(interval))
            while self._running and time.monotonic() < end:
                time.sleep(0.25)

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
