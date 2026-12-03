#!/usr/bin/env python3
"""
Berry Good Listener w/ RAG (ME4) — Full-Duplex Voice Agent Pipeline Coordinator

Integrates:
- Startup Health Check (RTT & throughput -> online / slow / offline)
- Redesigned AEC-backed GMarkAudioSystem (PipeWire WebRTC AEC3 default, zero listen-probes)
- Silero VAD hysteresis barge-in (<= 200 ms playback stop)
- PowerController (ACTIVE / PAUSED with local Vosk wake-word / STOPPED)
- BerryLiveService (ContextWindowCompression, SessionResumption + explicit GoAway reconnect,
  3.8 Live standard vs Extended Thinking with Medium default effort, live captions toggle)
- Scalable ToolRegistry (self-registering Python modules + ME3 MCP tools, settings-gated)
- Persisted Hot-Apply Settings, TokenCostTracker, TaskManager (buzzer + non-interrupting voice),
  ConversationLogger, LocationWeatherService, RAG Engine, CodingBackend, and LCD Dashboard.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from google.genai import types as gtypes
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import InterruptionFrame, LLMTextFrame, TTSAudioRawFrame, TTSTextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContext,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
    UserTurnStrategies,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService, GeminiModalities, GeminiVADParams
from pipecat.turns.user_start.external_user_turn_start_strategy import ExternalUserTurnStartStrategy
from pipecat.turns.user_stop.external_user_turn_stop_strategy import ExternalUserTurnStopStrategy

from benchmark import BenchmarkLogger
from config import ATTENTION_ENABLED, AUDIO_MODEL_RATE, BILINGUAL, GEMINI_LANGUAGE, GEMINI_VOICE_ID, GOOGLE_API_KEY
from core.prompt import build_system_instruction
from core.settings import SettingsManager
from core.task_manager import TaskManager
from core.token_tracker import TokenCostTracker
from hardware import HardwareManager
from mcp_server import create_mcp_server
from tools.location_weather import LocationWeatherService
from tools.registry import ToolContext, ToolRegistry

from .audio_transport import GMarkAudioSystem
from .conversation_log import ConversationLogger
from .health_check import run_startup_health_check
from .ipc import AgentIPCServer, DEFAULT_IPC_SOCKET
from .live_captions import LiveCaptionTap
from .power import PowerController, PowerState
from .vad import LocalVADBargeInProcessor


class BerryLiveService(GeminiLiveLLMService):
    """
    ME4 Gemini Live service adding:
    1. Explicit GoAway handling -> proactive transparent reconnection with SessionResumption handle.
    2. ContextWindowCompressionConfig (sliding window) for indefinite session duration.
    3. Medium default thinking level when Extended Thinking model is active.
    4. Live transcription (Gemini Transcribe) hot toggle.
    5. Token/audio cost telemetry & safe non-interrupting text injection for task announcements.
    """

    def __init__(
        self,
        *args,
        hw_mgr=None,
        audio_system=None,
        settings_mgr: Optional[SettingsManager] = None,
        token_tracker: Optional[TokenCostTracker] = None,
        conv_logger: Optional[ConversationLogger] = None,
        ipc_server: Optional[AgentIPCServer] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.hw_mgr = hw_mgr
        self.audio_system = audio_system
        self.settings_mgr = settings_mgr
        self.token_tracker = token_tracker
        self.conv_logger = conv_logger
        self.publisher = ipc_server

        self._ignore_turn = False
        self._keepalive_s = float(os.getenv("ME4_KEEPALIVE_S", "45"))
        self._last_io = time.monotonic()
        self._ai_turn_buf: list[str] = []
        self._go_away_reconnecting = False
        self.live_connected = False

        captions_on = bool(settings_mgr.current.live_transcription) if settings_mgr else True
        self._captions = LiveCaptionTap(GOOGLE_API_KEY, lambda: self.publisher) if (captions_on and GOOGLE_API_KEY) else None

    def set_live_transcription(self, enabled: bool) -> None:
        if enabled and self._captions is None and GOOGLE_API_KEY:
            self._captions = LiveCaptionTap(GOOGLE_API_KEY, lambda: self.publisher)
            try:
                self._captions.start(self.create_task)
            except Exception:
                pass
        elif (not enabled) and self._captions is not None:
            cap, self._captions = self._captions, None
            try:
                asyncio.create_task(cap.stop(self.cancel_task))
            except Exception:
                pass

    async def inject_spoken_text(self, text: str) -> None:
        """Asks Berry to speak a short status/announcement aloud when channel is quiet."""
        if not self._session or not text:
            return
        try:
            await self._session.send_client_content(
                turns=gtypes.Content(
                    role="user",
                    parts=[gtypes.Part(text=f"[System notification — speak concisely aloud]: {text}")],
                ),
                turn_complete=True,
            )
            self._last_io = time.monotonic()
        except Exception as exc:
            print(f"⚠️ [BERRY LIVE]: Could not inject spoken notice ({exc})", flush=True)

    async def send_user_text_prompt(self, text: str) -> None:
        """Sends a typed user chat prompt directly into the active Gemini Live session."""
        clean = (text or "").strip()
        if not self._session or not clean:
            return
        try:
            if self.conv_logger:
                self.conv_logger.log_user(clean)
            if self.hw_mgr:
                self.hw_mgr.on_thinking("Thinking...")
            if self.publisher:
                self.publisher.publish_state("thinking")
            # Use realtime_input text when ready (synchronized with audio); fall back to client_content
            if getattr(self, "_ready_for_realtime_input", False):
                await self._session.send_realtime_input(text=clean)
            else:
                await self._session.send_client_content(
                    turns=gtypes.Content(role="user", parts=[gtypes.Part(text=clean)]),
                    turn_complete=True,
                )
            self._last_io = time.monotonic()
        except Exception as exc:
            print(f"⚠️ [BERRY LIVE]: Could not send typed prompt ({exc})", flush=True)
            if self.publisher:
                self.publisher.publish_event("notice", {"text": f"Could not send text prompt: {exc}"})

    async def _connection_task_handler(self, config):
        # 1. Enable Context Window Compression (sliding window)
        config.context_window_compression = gtypes.ContextWindowCompressionConfig(
            trigger_tokens=24000,
            sliding_window=gtypes.SlidingWindow(target_tokens=12000),
        )
        # 2. Enable transparent Session Resumption
        config.session_resumption = gtypes.SessionResumptionConfig(
            handle=getattr(self, "_session_resumption_handle", None),
        )
        # 3. Configure Thinking Level (Medium default) ONLY on Extended Thinking Live model
        model_id = str(getattr(self._settings, "model", "") or "")
        if "extended-thinking" in model_id:
            effort = self.settings_mgr.current.effort_level if self.settings_mgr else "MEDIUM"
            config.thinking_config = gtypes.ThinkingConfig(thinking_level=effort)

        # 4. SMART input transcription (English + Filipino)
        config.input_audio_transcription = gtypes.AudioTranscriptionConfig(
            language_codes=["en-US", "fil-PH"] if BILINGUAL else ["en-US"],
            mode=gtypes.AudioTranscriptionConfigMode.SMART,
            custom_vocabulary=["Berry", "Hey Berry", "Berry sleep", "UP Diliman", "GitHub Pages", "GPIO"],
        )

        self.live_connected = True
        ka_task = self.create_task(self._keepalive_loop()) if self._keepalive_s > 0 else None
        if self._captions:
            self._captions.start(self.create_task)
        try:
            await super()._connection_task_handler(config)
        finally:
            self.live_connected = False
            if self._captions:
                await self._captions.stop(self.cancel_task)
            if ka_task:
                await self.cancel_task(ka_task)

    async def _keepalive_loop(self):
        """Sends 100 ms silence while idle or PAUSED so the Live WebSocket never drops."""
        silence = b"\x00" * 3200
        while True:
            await asyncio.sleep(5)
            try:
                if (
                    time.monotonic() - self._last_io < self._keepalive_s
                    or self._user_is_speaking
                    or self._disconnecting
                    or not self._session
                    or not self._ready_for_realtime_input
                ):
                    continue
                await self._session.send_realtime_input(
                    audio=gtypes.Blob(data=silence, mime_type="audio/pcm;rate=16000")
                )
                self._last_io = time.monotonic()
            except asyncio.CancelledError:
                raise
            except Exception:
                self._last_io = time.monotonic()

    async def _handle_server_message(self, message):
        self._last_io = time.monotonic()

        # Explicit GoAway handler (missing in Pipecat 1.15.0) -> proactive transparent resume
        go_away = getattr(message, "go_away", None)
        if go_away is not None and not self._go_away_reconnecting:
            self._go_away_reconnecting = True
            tl = getattr(go_away, "time_left", "soon")
            print(f"🔄 [LIVE GOAWAY]: Server GoAway received (time_left={tl}); reconnecting with session handle...", flush=True)
            asyncio.create_task(self._graceful_resume())

        # Track usage metadata for cost estimator
        um = getattr(message, "usage_metadata", None)
        if um is not None and self.token_tracker is not None:
            model_id = str(getattr(self._settings, "model", "gemini-3.8-live"))
            self.token_tracker.record_usage_metadata(model_id, um)
            if self.publisher:
                self.publisher.publish_event("token_stats", self.token_tracker.snapshot())

        # Forward speculative interim transcription if present
        sc = getattr(message, "server_content", None)
        interim = getattr(sc, "interim_input_transcription", None) if sc else None
        if interim and interim.text and self.publisher:
            self.publisher.publish_transcript("user", "interim", interim.text)

        await super()._handle_server_message(message)

    async def _graceful_resume(self):
        try:
            await asyncio.sleep(0.5)
            handle = getattr(self, "_session_resumption_handle", None)
            await self._disconnect()
            await self._connect(session_resumption_handle=handle)
            print("✅ [LIVE RESUMED]: Reconnected transparently after GoAway.", flush=True)
        except Exception as exc:
            print(f"⚠️ [LIVE RESUME ERROR]: {exc}", flush=True)
        finally:
            self._go_away_reconnecting = False

    async def _send_user_audio(self, frame):
        self._last_io = time.monotonic()
        if self._captions and frame.audio:
            self._captions.feed(frame.audio, frame.sample_rate, self._user_is_speaking)
        if self.token_tracker and self._user_is_speaking and frame.audio:
            secs = len(frame.audio) / (2.0 * max(frame.sample_rate, 16000))
            self.token_tracker.record_audio_seconds(str(getattr(self._settings, "model", "gemini-3.8-live")), in_seconds=secs)
        await super()._send_user_audio(frame)

    async def push_frame(self, frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        if (
            self._ignore_turn
            and direction == FrameDirection.DOWNSTREAM
            and isinstance(frame, (TTSAudioRawFrame, TTSTextFrame, LLMTextFrame))
        ):
            return
        if isinstance(frame, TTSAudioRawFrame) and self.token_tracker and frame.audio:
            secs = len(frame.audio) / (2.0 * max(frame.sample_rate, 24000))
            self.token_tracker.record_audio_seconds(str(getattr(self._settings, "model", "gemini-3.8-live")), out_seconds=secs)
        await super().push_frame(frame, direction)

    async def _handle_user_started_speaking(self, frame):
        self._ignore_turn = False
        await super()._handle_user_started_speaking(frame)

    async def _push_user_transcription(self, text: str, *, result=None):
        print(f'\n🗣️  [USER]: "{text}"', flush=True)
        if self.publisher:
            self.publisher.publish_transcript("user", "add", text)
        if self.conv_logger:
            self.conv_logger.log_turn("user", text)
        await super()._push_user_transcription(text, result=result)

    async def _handle_msg_output_transcription(self, message):
        if self._ignore_turn:
            return
        if message.server_content and message.server_content.output_transcription:
            text = message.server_content.output_transcription.text
            if text:
                self._ai_turn_buf.append(text)
                if self.publisher:
                    self.publisher.publish_transcript("ai", "append", text)
        await super()._handle_msg_output_transcription(message)

    async def _handle_msg_turn_complete(self, message):
        await super()._handle_msg_turn_complete(message)
        full_ai = "".join(self._ai_turn_buf).strip()
        self._ai_turn_buf.clear()
        if full_ai:
            print(f"🤖 [BERRY]: {full_ai}", flush=True)
            if self.conv_logger:
                self.conv_logger.log_turn("berry", full_ai)
        if self.publisher:
            self.publisher.publish_transcript("ai", "end")
            if self.token_tracker:
                self.publisher.publish_event("token_stats", self.token_tracker.snapshot())
        if self.hw_mgr and self.audio_system:
            async def _check_idle():
                await asyncio.sleep(0.8)
                if not self.audio_system.is_playing:
                    self.hw_mgr.on_idle()
            asyncio.create_task(_check_idle())

    async def _handle_interruption(self):
        self._ignore_turn = False
        self._ai_turn_buf.clear()
        if self.publisher:
            self.publisher.publish_transcript("ai", "interrupt")
        await super()._handle_interruption()


class FullDuplexVoiceAgent:
    """Top-level ME4 Berry Good Listener w/ RAG coordinator."""

    def __init__(self, mock_hardware: bool = False):
        print("=" * 68)
        print("INITIALIZING BERRY GOOD LISTENER w/ RAG (ME4)")
        print("=" * 68)

        self.settings_mgr = SettingsManager(BASE_DIR / "berry_settings.json")
        self.token_tracker = TokenCostTracker()
        self.conv_logger = ConversationLogger(BASE_DIR / "conversations")
        self.location_svc = LocationWeatherService()
        self.hw_mgr = HardwareManager(mock=mock_hardware)
        self.benchmark = BenchmarkLogger()
        self.health_report = None
        self.offline_mode = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        # IPC server (bidirectional with PyQt5 overlay)
        self.ipc = AgentIPCServer(socket_path=DEFAULT_IPC_SOCKET, on_command=self._handle_gui_command)
        self.hw_mgr.publisher = self.ipc

        # Audio transport (PipeWire WebRTC AEC3 default, zero listen-probes)
        s = self.settings_mgr.current
        self.audio_system = GMarkAudioSystem(
            hardware_manager=self.hw_mgr,
            benchmark_logger=self.benchmark,
            aec_backend=s.aec_backend,
            speaker_mixer_pct=s.speaker_mixer_pct,
            mic_mixer_pct=s.mic_mixer_pct,
        )
        self.hw_mgr.music_player = self.audio_system.music_player
        self.audio_system.output.publisher = self.ipc

        # Silero VAD + AEC barge-in
        self.vad_processor = LocalVADBargeInProcessor(
            audio_transport=self.audio_system,
            hardware_manager=self.hw_mgr,
            benchmark_logger=self.benchmark,
        )
        self.vad_processor.publisher = self.ipc

        # Power state controller (ACTIVE / PAUSED / STOPPED)
        self.power_ctrl = PowerController(
            vad_processor=self.vad_processor,
            audio_system=self.audio_system,
            hw_mgr=self.hw_mgr,
            ipc_server=self.ipc,
            on_stop=self._trigger_async_stop,
            wake_word_enabled=s.wake_word_enabled,
        )

        # Task Manager (buzzer + non-interrupting voice announcements)
        self.task_mgr = TaskManager(
            hw_mgr=self.hw_mgr,
            ipc_server=self.ipc,
            is_busy_speaking=lambda: self.vad_processor.user_speaking or self.audio_system.is_playing,
            speak_announcement=self._speak_when_quiet,
        )

        # Optional subsystems attached dynamically (RAG Engine, CodingBackend, LCD Dashboard)
        self.rag_engine = None
        self.coding_backend = None
        self.lcd_dashboard = None
        self._init_optional_subsystems()

        # Scalable Tool Registry (Python modules + ME3 MCP server)
        self.tool_ctx = ToolContext(
            settings_mgr=self.settings_mgr,
            hw_mgr=self.hw_mgr,
            task_mgr=self.task_mgr,
            power_ctrl=self.power_ctrl,
            token_tracker=self.token_tracker,
            ipc_server=self.ipc,
            conv_logger=self.conv_logger,
            rag_engine=self.rag_engine,
            coding_backend=self.coding_backend,
            location_svc=self.location_svc,
            speak_immediate=self._speak_immediate,
        )
        self.registry = ToolRegistry(ctx=self.tool_ctx)
        self.registry.autodiscover_package("tools")
        self.mcp = create_mcp_server(self.hw_mgr)
        self.registry.register_mcp_server(self.mcp)

        self.llm: Optional[BerryLiveService] = None
        self.runner: Optional[PipelineRunner] = None
        self.task: Optional[PipelineTask] = None

        # Subscribe to hot-apply settings updates
        self.settings_mgr.subscribe(self._on_settings_changed)

    def _init_optional_subsystems(self):
        # RAG engine (Phase 4)
        try:
            from rag.indexer import RAGIndexer
            self.rag_engine = RAGIndexer(
                knowledge_dir=BASE_DIR / "knowledge",
                api_key=GOOGLE_API_KEY,
                task_mgr=self.task_mgr,
                ipc_server=self.ipc,
                token_tracker=self.token_tracker,
            )
        except Exception as exc:
            print(f"ℹ️  [RAG]: Not initialized yet ({exc})", flush=True)

        # Coding backend (Phase 5)
        try:
            from coding.backend import create_coding_backend
            self.coding_backend = create_coding_backend(
                workspace_root=BASE_DIR / "workspace",
                settings_mgr=self.settings_mgr,
                token_tracker=self.token_tracker,
            )
        except Exception as exc:
            print(f"ℹ️  [CODING]: Not initialized yet ({exc})", flush=True)

        # Pluggable LCD Dashboard (Phase 6)
        try:
            from hardware.lcd_dashboard import LCDDashboard
            self.lcd_dashboard = LCDDashboard(
                lcd=self.hw_mgr.lcd,
                settings_mgr=self.settings_mgr,
                task_mgr=self.task_mgr,
                token_tracker=self.token_tracker,
                rag_engine=self.rag_engine,
                workspace_dir=BASE_DIR / "workspace",
                agent_ref=self,
            )
        except Exception as exc:
            print(f"ℹ️  [LCD DASHBOARD]: Using base LCD ({exc})", flush=True)

    async def _speak_immediate(self, phrase: str):
        if self.llm and phrase:
            await self.llm.inject_spoken_text(phrase)

    async def _speak_when_quiet(self, msg: str):
        if self.llm and self.power_ctrl.state == PowerState.ACTIVE:
            await self.llm.inject_spoken_text(msg)

    def _trigger_async_stop(self):
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.stop(), self._loop)

    def _on_settings_changed(self, snap, changed: set[str]):
        if "wake_word_enabled" in changed:
            self.power_ctrl.set_wake_word_enabled(snap.wake_word_enabled)
        if "live_transcription" in changed and self.llm:
            self.llm.set_live_transcription(snap.live_transcription)
        if "lcd_pages" in changed and self.lcd_dashboard is not None:
            try:
                self.lcd_dashboard._page_cursor = 0
                self.lcd_dashboard.step_once()
            except Exception:
                pass
        if self.ipc:
            self.ipc.publish_event("settings", {"settings": self.settings_mgr.to_dict()})
        # Settings that alter Live model ID or declared tool schemas reconnect Live (~1s, keeping session handle)
        live_keys = changed & {"live_extended_thinking", "rag_enabled", "maps_grounding", "computer_use"}
        if live_keys:
            print(f"⚙️  [SETTINGS]: Hot-applied {sorted(changed)} (reconnecting Live session seamlessly).", flush=True)
            if self.ipc:
                self.ipc.publish_event(
                    "notice",
                    {"text": f"Applied {', '.join(sorted(live_keys))}: refreshing Live session (~1s, conversation continues)..."},
                )
            if self.llm and self._loop and self._loop.is_running():
                asyncio.run_coroutine_threadsafe(self._refresh_live_session(), self._loop)
        elif changed and self.ipc:
            self.ipc.publish_event(
                "notice",
                {"text": f"Applied instantly (real-time): {', '.join(sorted(changed))}."},
            )

    async def _refresh_live_session(self):
        if not self.llm:
            return
        s = self.settings_mgr.current
        self.llm._settings.model = s.live_model_id
        groups = s.enabled_tool_groups(offline=self.offline_mode)
        schemas = self.registry.bind_to_pipecat(self.llm, enabled_groups=groups, benchmark_logger=self.benchmark)
        if ATTENTION_ENABLED:
            schemas.append(self._ignore_speech_schema())
        self.llm._tools = schemas
        await self.llm._graceful_resume()

    async def _handle_gui_command(self, msg: dict):
        cmd = msg.get("cmd", "")
        if cmd == "sync_full_state":
            self.ipc.publish_event("settings", {"settings": self.settings_mgr.to_dict()})
            self.ipc.publish_event("tasks", {"tasks": self.task_mgr.list_tasks()})
            self.ipc.publish_event("token_stats", self.token_tracker.snapshot())
            if self.health_report:
                self.ipc.publish_event("health", self.health_report.to_dict())
        elif cmd == "set_power_state":
            st = msg.get("state", "active")
            if st == "paused":
                self.power_ctrl.pause("gui")
            elif st == "active":
                self.power_ctrl.wake("gui")
            elif st == "stopped":
                self.power_ctrl.stop("gui")
        elif cmd == "toggle_pause":
            if self.power_ctrl.state == PowerState.PAUSED:
                self.power_ctrl.wake("gui")
            else:
                self.power_ctrl.pause("gui")
        elif cmd == "update_settings":
            self.settings_mgr.update(msg.get("settings") or {})
        elif cmd == "reset_settings":
            self.settings_mgr.reset_defaults()
            self.ipc.publish_event("settings", {"settings": self.settings_mgr.to_dict()})
            self.ipc.publish_event("notice", {"text": "All settings reset to defaults."})
        elif cmd == "cancel_task":
            self.task_mgr.cancel(msg.get("task_id", ""))
        elif cmd == "import_files" and self.rag_engine:
            self.rag_engine.import_files(msg.get("paths") or [])
        elif cmd == "import_zip" and self.rag_engine:
            self.rag_engine.import_zip(msg.get("path", ""))
        elif cmd == "rag_sync_now" and self.rag_engine:
            def _do_sync(_t):
                res = self.rag_engine.sync_now()
                if res.get("failed", 0) > 0 or res.get("errors"):
                    err_txt = "; ".join(res.get("errors") or ["Unknown indexing error"])
                    self.ipc.publish_event("rag_sync_done", {"ok": False, "error": err_txt, **res})
                    return f"RAG sync failed: {err_txt}"
                self.ipc.publish_event("rag_sync_done", {"ok": True, **res})
                return f"RAG synced: {res.get('uploaded', 0)} new, {res.get('skipped', 0)} up to date"
            self.task_mgr.submit(name="Manual RAG Index", kind="rag_index", fn=_do_sync, announce=False)
        elif cmd == "rag_set_enabled" and self.rag_engine:
            self.rag_engine.set_doc_enabled(str(msg.get("rel_path", "")), bool(msg.get("enabled", True)))
        elif cmd == "rag_delete_doc" and self.rag_engine:
            rel = str(msg.get("rel_path", ""))
            def _do_del(_t):
                res = self.rag_engine.delete_document(rel)
                self.ipc.publish_event("rag_deleted", res)
                return f"Deleted {rel}" if res.get("ok") else f"Delete failed: {res.get('error')}"
            self.task_mgr.submit(name=f"Delete {Path(rel).name}", kind="rag_index", fn=_do_del, announce=False)
        elif cmd == "send_text":
            txt = str(msg.get("text", "")).strip()
            if txt and self.llm and self._loop:
                if self.power_ctrl.state == PowerState.PAUSED:
                    self.power_ctrl.wake("typed_chat")
                asyncio.run_coroutine_threadsafe(self.llm.send_user_text_prompt(txt), self._loop)
        elif cmd == "shutdown":
            self.power_ctrl.stop("gui_stop_button")

    @staticmethod
    def _ignore_speech_schema() -> FunctionSchema:
        return FunctionSchema(
            name="ignore_speech",
            description="Call silently instead of replying when heard speech is not directed at Berry.",
            properties={},
            required=[],
        )

    async def run(self):
        self._loop = asyncio.get_running_loop()
        s = self.settings_mgr.current

        # 1. Startup Health Check
        self.health_report = await run_startup_health_check(
            api_key=GOOGLE_API_KEY,
            warn_rtt_ms=s.health_warn_rtt_ms,
            warn_kbps=s.health_warn_kbps,
            timeout_s=s.health_timeout_s,
        )
        self.offline_mode = self.health_report.status == "offline"
        print(f"🩺 [HEALTH CHECK]: {self.health_report.message}", flush=True)

        # 2. Resolve startup location (cached until Wi-Fi changes)
        loc = await asyncio.to_thread(self.location_svc.get_location)
        print(f"📍 [LOCATION]: {loc.label} ({loc.source})", flush=True)

        # 3. Start IPC, TaskManager, RAG watcher, LCD dashboard, and AudioSystem
        self.ipc.start(self._loop)
        self.ipc.publish_event("health", self.health_report.to_dict())
        self.ipc.publish_event("settings", {"settings": self.settings_mgr.to_dict()})
        self.task_mgr.start(self._loop)
        if self.rag_engine and s.rag_enabled and not self.offline_mode:
            self.rag_engine.start()
        if self.lcd_dashboard:
            self.lcd_dashboard.start()
        await self.audio_system.start(self._loop)

        # 4. Build dynamic system instruction (zero tool lists) & enabled tool schemas
        sys_inst = build_system_instruction(
            location_label=loc.label,
            bilingual=BILINGUAL,
            empathy=True,
            attention_gate=ATTENTION_ENABLED,
            redundancy_confirmation=s.redundancy_confirmation,
            offline=self.offline_mode,
        )
        enabled_groups = s.enabled_tool_groups(offline=self.offline_mode)
        schemas = self.registry.get_schemas(enabled_groups, redundancy_confirmation=s.redundancy_confirmation)
        if ATTENTION_ENABLED:
            schemas.append(self._ignore_speech_schema())

        if self.offline_mode:
            print("📴 [OFFLINE MODE]: Gemini unreachable; local tools/GUI/LCD remain active.", flush=True)
            self.hw_mgr.on_error("Offline (local)")
            try:
                while self.power_ctrl.state != PowerState.STOPPED:
                    await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                pass
            finally:
                self.cleanup()
            return

        # 5. Create BerryLiveService
        live_settings = GeminiLiveLLMService.Settings(
            model=s.live_model_id,
            voice=GEMINI_VOICE_ID,
            modalities=GeminiModalities.AUDIO,
            language=None if BILINGUAL else GEMINI_LANGUAGE,
            system_instruction=sys_inst,
            vad=GeminiVADParams(disabled=True),
        )
        self.llm = BerryLiveService(
            api_key=GOOGLE_API_KEY,
            settings=live_settings,
            tools=schemas,
            inference_on_context_initialization=False,
            user_audio_preroll_secs=0.0,
            hw_mgr=self.hw_mgr,
            audio_system=self.audio_system,
            settings_mgr=self.settings_mgr,
            token_tracker=self.token_tracker,
            conv_logger=self.conv_logger,
            ipc_server=self.ipc,
        )
        self.registry.bind_to_pipecat(self.llm, enabled_groups=enabled_groups, benchmark_logger=self.benchmark)
        if ATTENTION_ENABLED:
            async def _ignore(params):
                self.llm._ignore_turn = True
                self.ipc.publish_transcript("ai", "ignore")
                self.ipc.publish_transcript("user", "ignore")
                await params.result_callback("ignored")
            self.llm.register_function("ignore_speech", _ignore)

        # 6. Build Pipecat Pipeline
        context = LLMContext()
        user_agg, assistant_agg = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    start=[ExternalUserTurnStartStrategy()],
                    stop=[ExternalUserTurnStopStrategy(wait_for_transcript=False)],
                )
            ),
        )
        self.llm._context = context

        pipeline = Pipeline([
            self.audio_system.input,
            self.vad_processor,
            user_agg,
            self.llm,
            self.audio_system.output,
            assistant_agg,
        ])

        # Hardware GPIO 5 button: silence alarm + instant barge-in
        def on_hw_btn():
            self.hw_mgr.alarm_timer.silence_alert()
            if self.audio_system.is_playing:
                self.audio_system.cancel_playback_immediately()
                if self._loop and self._loop.is_running():
                    asyncio.run_coroutine_threadsafe(
                        self.vad_processor.push_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM),
                        self._loop,
                    )

        if hasattr(self.hw_mgr.alarm_timer, "button") and self.hw_mgr.alarm_timer.button:
            self.hw_mgr.alarm_timer.button.set_callback(on_hw_btn)

        self.task = PipelineTask(
            pipeline,
            params=PipelineParams(audio_in_sample_rate=AUDIO_MODEL_RATE, audio_out_sample_rate=AUDIO_MODEL_RATE),
        )
        self.runner = PipelineRunner()
        self.hw_mgr.on_idle()

        # Warn by voice if startup health check was slow
        if self.health_report.status == "slow":
            async def _warn_slow():
                await asyncio.sleep(2.5)
                await self._speak_when_quiet(self.health_report.message)
            asyncio.create_task(_warn_slow())

        try:
            await self.runner.add_workers(self.task)
            await self.runner.run()
        except asyncio.CancelledError:
            pass
        finally:
            self.cleanup()

    async def stop(self):
        if self.runner:
            await self.runner.cancel()

    def cleanup(self):
        print("\n[ME4 AGENT]: Shutting down subsystems cleanly...", flush=True)
        if self.lcd_dashboard:
            self.lcd_dashboard.stop()
        if self.rag_engine:
            self.rag_engine.stop()
        self.task_mgr.stop()
        self.power_ctrl.wake_spotter.stop()
        self.ipc.close()
        self.audio_system.close()
        self.hw_mgr.cleanup()
        print("[ME4 AGENT]: Shutdown complete.", flush=True)
