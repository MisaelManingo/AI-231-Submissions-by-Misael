#!/usr/bin/env python3
"""Unit tests for Phase 2: Power states, IPC server/client, ConversationLogger secret scrubbing."""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent.conversation_log import ConversationLogger, scrub_secrets
from agent.ipc import AgentIPCServer, GUIIPCClient
from agent.power import PowerController, PowerState


class _DummyVAD:
    def __init__(self):
        self.paused = False
        self.wake_audio_callback = None

    def set_paused(self, p: bool):
        self.paused = p


class _DummyAudio:
    def __init__(self):
        self.cancelled = 0

    def cancel_playback_immediately(self):
        self.cancelled += 1


def test_power_state_transitions():
    vad = _DummyVAD()
    audio = _DummyAudio()
    stopped_called = []
    pc = PowerController(
        vad_processor=vad,
        audio_system=audio,
        on_stop=lambda: stopped_called.append(True),
        wake_word_enabled=False,
        auto_download_vosk=False,
    )
    assert pc.state == PowerState.ACTIVE

    pc.pause("voice")
    assert pc.state == PowerState.PAUSED
    assert vad.paused is True
    assert audio.cancelled == 1

    pc.wake("hotkey")
    assert pc.state == PowerState.ACTIVE
    assert vad.paused is False
    assert vad.wake_audio_callback is None

    pc.stop("ui_button")
    assert pc.state == PowerState.STOPPED
    assert vad.paused is True
    assert stopped_called == [True]


def test_conversation_logger_scrubs_secrets():
    with tempfile.TemporaryDirectory() as td:
        log = ConversationLogger(Path(td))
        log.log_turn("user", "My key is AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz123456 and ghp_abcdefghijklmnopqrstuvwxyz1234")
        log.log_turn("berry", "Got it, per paper.pdf page 4.", citations=[{"source": "paper.pdf", "page": 4}])
        log.log_tool_call("search_documents", {"token": "supersecretvalue123"}, "OK", 123.4)

        text = log.path.read_text(encoding="utf-8")
        assert "AIzaSy" not in text
        assert "ghp_" not in text
        assert "supersecretvalue123" not in text
        assert "[REDACTED_GOOGLE_KEY]" in text
        assert "[REDACTED_GH_TOKEN]" in text
        assert "paper.pdf (p.4)" in text
        assert len(ConversationLogger.list_sessions(Path(td))) == 1


@pytest.mark.asyncio
async def test_ipc_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        sock_path = Path(td) / "berry_test.sock"
        cmds = []
        srv = AgentIPCServer(socket_path=sock_path, on_command=lambda m: cmds.append(m))
        srv.start(asyncio.get_running_loop())
        await asyncio.sleep(0.15)

        cli = GUIIPCClient(socket_path=sock_path)
        assert cli.ensure_connected() is True
        await asyncio.sleep(0.1)

        srv.publish_transcript("berry", "append", "Hello Misael")
        assert cli.send_command("set_power_state", state="paused") is True
        await asyncio.sleep(0.15)

        msgs = cli.poll_messages()
        assert any(m.get("type") == "tr" and m.get("text") == "Hello Misael" for m in msgs)
        assert any(c.get("cmd") == "set_power_state" and c.get("state") == "paused" for c in cmds)

        cli.close()
        srv.close()
