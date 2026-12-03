#!/usr/bin/env python3
"""Unit tests for Phase 3: Tool Registry, Settings, Prompt, TokenTracker, TaskManager, Location/Weather."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.prompt import build_personalization_block, build_system_instruction
from core.settings import BerrySettings, SettingsManager
from core.task_manager import TaskManager, TaskStatus
from core.token_tracker import TokenCostTracker
from tools.location_weather import LocationWeatherService, WeatherInfo
from tools.registry import ToolContext, ToolRegistry, register_tool


def test_personalization_under_150_tokens_and_zero_tools_in_prompt():
    block = build_personalization_block("UP Diliman, Quezon City, PH")
    # Conservative word->token ratio (~1.35 tok/word)
    est_tokens = int(len(block.split()) * 1.35)
    assert est_tokens < 150, f"Personalization block too long: ~{est_tokens} tokens"
    assert "Misael Andre D. Maningo" in block
    assert "UP Diliman" in block
    assert "Asia/Manila" in block

    prompt = build_system_instruction()
    # Must NEVER hardcode tool identifiers
    for forbidden in (
        "search_documents",
        "analyze_table",
        "web_search",
        "control_lights",
        "delegate_long_task",
        "execute_bash_command",
        "github_create_repo",
    ):
        assert forbidden not in prompt, f"Tool name '{forbidden}' must not be hardcoded in system prompt!"


def test_settings_persistence_and_hot_apply():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "berry_settings.json"
        mgr = SettingsManager(p)
        assert mgr.current.coding_model == "gemini-3.8-flash"
        assert mgr.current.effort_level == "MEDIUM"
        assert mgr.current.live_extended_thinking is False
        assert mgr.current.maps_grounding is False
        assert mgr.current.computer_use is False
        assert mgr.current.rag_enabled is True

        events = []
        mgr.subscribe(lambda snap, changed: events.append((snap.computer_use, changed)))
        changed = mgr.update({"computer_use": True, "effort_level": "HIGH"})
        assert changed == {"computer_use", "effort_level"}
        assert events[-1][0] is True

        # Reload from disk verifies atomic persistence
        mgr2 = SettingsManager(p)
        assert mgr2.current.computer_use is True
        assert mgr2.current.effort_level == "HIGH"


@pytest.mark.asyncio
async def test_tool_registry_group_filtering_confirm_and_ack():
    with tempfile.TemporaryDirectory() as td:
        sm = SettingsManager(Path(td) / "s.json")
        class _DummyIPC:
            def __init__(self):
                self.events = []
            def publish_transcript(self, who, op, text="", citations=None):
                self.events.append((who, op, text))

        dummy_ipc = _DummyIPC()
        ctx = ToolContext(settings_mgr=sm, ipc_server=dummy_ipc)
        reg = ToolRegistry(ctx=ctx)
        reg.autodiscover_package("tools")

        # Computer Use & Maps off by default -> not declared
        default_groups = sm.current.enabled_tool_groups(offline=False)
        names_off = {s.name for s in reg.get_schemas(default_groups)}
        assert "sleep_assistant" in names_off
        assert "get_weather" in names_off
        assert "web_search" in names_off

        # Redundancy confirmation blocks unconfirmed generate_image
        res = await reg.invoke("generate_image", {"prompt": "a red berry"})
        assert "CONFIRMATION REQUIRED" in res

        # Slow tool emits immediate ack to GUI bubble without interrupting Live session
        @register_tool(name="_test_slow_dummy", group="core", slow=True, ack_phrase="Checking now")
        def _dummy_slow(x: int) -> str:
            """Test slow tool. x: value."""
            return f"val={x}"

        reg.load_decorated_tools()
        out = await reg.invoke("_test_slow_dummy", {"x": 42})
        assert out == "val=42"
        assert any("Checking now" in t for _, _, t in dummy_ipc.events)


def test_token_cost_tracker():
    tr = TokenCostTracker()
    tr.record_tokens("gemini-3.8-flash", input_tokens=1_000_000, output_tokens=1_000_000)
    tr.record_unit("gemini-3.1-flash-lite-image", kind="image", count=1)
    snap = tr.snapshot()
    assert snap["total_tokens"] == 2_000_000
    assert abs(snap["cost_usd"] - (0.75 + 3.75 + 0.034)) < 1e-4


@pytest.mark.asyncio
async def test_task_manager_buzzer_and_non_interrupting_announcement():
    beeps = []

    class _DummyBuzzer:
        def beep(self, duration=0.2):
            beeps.append(duration)

    class _DummyHW:
        alarm_timer = type("A", (), {"buzzer": _DummyBuzzer()})()

    speaking_flag = [True]
    spoken = []
    tm = TaskManager(
        hw_mgr=_DummyHW(),
        is_busy_speaking=lambda: speaking_flag[0],
        speak_announcement=lambda msg: spoken.append(msg),
    )
    tm.start(asyncio.get_running_loop())

    t = tm.submit("Quick Job", "test", lambda task: "all good")
    await asyncio.sleep(0.3)
    # Buzzer fires immediately even while speaking!
    assert len(beeps) == 1
    # Voice announcement MUST wait while user/Berry is speaking
    assert len(spoken) == 0

    # Once both are quiet, announcement is delivered
    speaking_flag[0] = False
    await asyncio.sleep(1.1)
    assert len(spoken) == 1 and "Quick Job" in spoken[0]

    # Cancellation test
    t2 = tm.submit("Long Job", "test", lambda task: (task.cancel_event.wait(5), "done")[1])
    await asyncio.sleep(0.05)
    msg = tm.cancel(t2.id)
    assert "Cancelled" in msg
    assert t2.status == TaskStatus.CANCELLED
    tm.stop()


def test_weather_cache_and_fallback(monkeypatch):
    svc = LocationWeatherService(google_cloud_api_key="", weather_cache_s=900.0)
    calls = []

    def fake_om(lat, lon, label):
        calls.append(1)
        return WeatherInfo(29.5, 32.0, 72, 8.0, "Partly cloudy", None, label, "open_meteo", time.time())

    monkeypatch.setattr(svc, "_fetch_open_meteo", fake_om)
    w1 = svc.get_weather()
    w2 = svc.get_weather()
    assert w1.source == "open_meteo"
    assert w2.temp_c == 29.5
    assert len(calls) == 1, "Second call within 15 min should hit cache!"
