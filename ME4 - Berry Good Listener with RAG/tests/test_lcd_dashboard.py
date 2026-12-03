#!/usr/bin/env python3
"""Unit tests for Phase 6: Pluggable 6-page rotating 20x4 LCD Dashboard."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.settings import SettingsManager
from core.task_manager import TaskManager
from core.token_tracker import TokenCostTracker
from hardware.displays import LCDDisplay
from hardware.lcd_dashboard import LCDDashboard


def test_lcd_dashboard_all_six_pages_fit_20x4():
    with tempfile.TemporaryDirectory() as td:
        sm = SettingsManager(Path(td) / "s.json")
        lcd = LCDDisplay(mock=True)
        tm = TaskManager()
        tr = TokenCostTracker()
        tr.record_tokens("gemini-3.8-flash", input_tokens=5000, output_tokens=1200)

        dash = LCDDashboard(lcd=lcd, settings_mgr=sm, task_mgr=tm, token_tracker=tr)
        for pid in range(1, 7):
            lines = dash.render_page(pid)
            assert len(lines) == 4
            assert all(len(line) == 20 for line in lines), f"Page {pid} exceeded 20 chars: {lines}"

        # Default pages are 1, 2, 3
        assert dash.active_page_ids() == [1, 2, 3]
        seen = [dash.step_once(), dash.step_once(), dash.step_once()]
        assert seen == [1, 2, 3]

        # Custom subset selection via settings
        sm.update({"lcd_pages": [4, 6]})
        assert dash.active_page_ids() == [4, 6]
        lcd.close()
