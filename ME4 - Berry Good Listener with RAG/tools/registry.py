#!/usr/bin/env python3
"""
Scalable Self-Registering Tool Registry for Berry Good Listener w/ RAG (ME4).

Architecture (Section 2):
- Zero tools hardcoded in the system prompt; all declarations are generated
  directly from Python type hints and docstrings (plus MCP servers as another source).
- Settings toggles filter which tool groups are declared at session start, saving
  prompt tokens when features (e.g., Computer Use, Maps, RAG) are off.
- Non-blocking async execution: tools marked `slow=True` emit an immediate short
  spoken acknowledgement when extended thinking is off, then deliver results.
- Redundancy confirmation gate: when enabled in settings, tools marked `confirm=True`
  require `confirmed=True` (otherwise returning a prompt asking Berry to confirm
  the exact action with the user first).
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import pkgutil
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union, get_args, get_origin, get_type_hints

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.services.llm_service import FunctionCallParams


_PY_TYPE_TO_JSON = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _annotation_to_json_type(ann: Any) -> str:
    if ann in _PY_TYPE_TO_JSON:
        return _PY_TYPE_TO_JSON[ann]
    origin = get_origin(ann)
    if origin in (list, tuple, set):
        return "array"
    if origin is dict:
        return "object"
    if origin is Union:
        args = [a for a in get_args(ann) if a is not type(None)]
        if args:
            return _annotation_to_json_type(args[0])
    return "string"


def _parse_docstring_params(doc: str) -> tuple[str, dict[str, str]]:
    """Extracts summary description and parameter descriptions from Google/plain docstrings."""
    if not doc:
        return "", {}
    lines = [l.rstrip() for l in inspect.cleandoc(doc).splitlines()]
    param_descs: dict[str, str] = {}
    summary_lines: list[str] = []
    in_args = False
    for line in lines:
        stripped = line.strip()
        if re.match(r"^(Args|Parameters|Params)\s*:$", stripped, re.IGNORECASE):
            in_args = True
            continue
        if re.match(r"^(Returns|Raises|Notes)\s*:$", stripped, re.IGNORECASE):
            in_args = False
            continue
        m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\([^)]*\))?\s*:\s*(.+)$", stripped)
        if m and (in_args or not summary_lines or stripped.startswith(m.group(1) + ":")):
            param_descs[m.group(1)] = m.group(2).strip()
        elif not in_args and stripped:
            summary_lines.append(stripped)
    return " ".join(summary_lines).strip(), param_descs


@dataclass
class ToolEntry:
    name: str
    fn: Callable[..., Any]
    description: str
    properties: dict[str, dict[str, Any]]
    required: list[str]
    group: str = "core"
    slow: bool = False
    ack_phrase: str = "On it."
    filler_category: str = "general"
    confirm: bool = False
    confirm_label: str = ""
    source: str = "python"  # "python" | "mcp"

    def to_function_schema(self, include_confirmed_param: bool = False) -> FunctionSchema:
        props = dict(self.properties)
        desc = self.description
        if self.confirm and include_confirmed_param and "confirmed" not in props:
            props["confirmed"] = {
                "type": "boolean",
                "description": "Set true ONLY after the user explicitly confirmed this action.",
                "default": False,
            }
            desc += " Requires user confirmation first (set confirmed=true only after user says yes)."
        return FunctionSchema(
            name=self.name,
            description=desc,
            properties=props,
            required=list(self.required),
        )


# Module-level auto-registration collector
_DECORATED_TOOLS: list[ToolEntry] = []


def register_tool(
    *,
    name: Optional[str] = None,
    group: str = "core",
    slow: bool = False,
    ack_phrase: str = "On it.",
    filler_category: str = "general",
    confirm: bool = False,
    confirm_label: str = "",
):
    """Decorator marking a Python function as a self-registering Berry tool."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        tname = name or fn.__name__
        summary, param_descs = _parse_docstring_params(fn.__doc__ or "")
        sig = inspect.signature(fn)
        try:
            hints = get_type_hints(fn)
        except Exception:
            hints = {}

        properties: dict[str, dict[str, Any]] = {}
        required: list[str] = []
        for pname, param in sig.parameters.items():
            if pname in ("ctx", "context", "self", "cls"):
                continue
            ann = hints.get(pname, param.annotation)
            jtype = _annotation_to_json_type(ann)
            prop: dict[str, Any] = {
                "type": jtype,
                "description": param_descs.get(pname, pname.replace("_", " ")),
            }
            if param.default is inspect._empty:
                required.append(pname)
            elif param.default is not None:
                prop["default"] = param.default
            properties[pname] = prop

        entry = ToolEntry(
            name=tname,
            fn=fn,
            description=summary or f"Tool {tname}",
            properties=properties,
            required=required,
            group=group,
            slow=slow,
            ack_phrase=ack_phrase,
            filler_category=filler_category,
            confirm=confirm,
            confirm_label=confirm_label or tname.replace("_", " "),
            source="python",
        )
        # Replace if re-imported
        _DECORATED_TOOLS[:] = [e for e in _DECORATED_TOOLS if e.name != tname]
        _DECORATED_TOOLS.append(entry)
        return fn

    return decorator


class ToolContext:
    """Shared runtime dependencies injected into Python tools that accept a `ctx` param."""

    def __init__(
        self,
        settings_mgr=None,
        hw_mgr=None,
        task_mgr=None,
        power_ctrl=None,
        token_tracker=None,
        ipc_server=None,
        conv_logger=None,
        rag_engine=None,
        coding_backend=None,
        location_svc=None,
        speak_immediate: Optional[Callable[[str], Any]] = None,
        filler_player=None,
    ):
        self.settings_mgr = settings_mgr
        self.hw_mgr = hw_mgr
        self.task_mgr = task_mgr
        self.power_ctrl = power_ctrl
        self.token_tracker = token_tracker
        self.ipc = ipc_server
        self.conv_logger = conv_logger
        self.rag_engine = rag_engine
        self.coding_backend = coding_backend
        self.location_svc = location_svc
        self.speak_immediate = speak_immediate
        self.filler_player = filler_player


# Default group mapping for reused ME3 MCP tools
_ME3_MCP_GROUPS = {
    "control_media": "media",
    "spotify_search": "media",
    "spotify_play": "media",
    "spotify_control": "media",
    "control_lights": "smart_home",
    "set_timer": "smart_home",
    "cancel_timer": "smart_home",
    "set_alarm": "smart_home",
    "get_alarm_status": "smart_home",
    "cancel_alarm": "smart_home",
    "control_thermostat": "smart_home",
    "get_thermostat_status": "smart_home",
    "add_reminder": "smart_home",
    "list_reminders": "smart_home",
    "clear_reminder": "smart_home",
    "get_time_date": "core_local",
    "make_phone_call": "smart_home",
    "send_sms": "smart_home",
    "create_simple_website": "coding",
}

# ME3 MCP tools superseded by ME4's upgraded native tools
_ME3_MCP_SKIP = {
    "get_weather",
    "execute_bash_command",
    "manage_file",
    "delegate_long_task",
    "get_background_task_status",
    "web_search",
    "generate_image",
    "generate_sound",
    "create_simple_website",
}


MAX_TOOL_RETURN_CHARS = 900
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")


def sanitize_tool_return(text: str, max_chars: int = MAX_TOOL_RETURN_CHARS) -> str:
    """
    Tool return hygiene for Gemini Live context economy:
    - Strips fenced code blocks (code belongs on disk, not in Live conversation history).
    - Collapses excessive whitespace and bounds total return size to <= max_chars.
    """
    clean = _CODE_FENCE_RE.sub("[code saved on disk]", str(text or "")).strip()
    clean = re.sub(r"[ \t]+\n", "\n", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    if len(clean) <= max_chars:
        return clean
    cut = clean[: max_chars - 3]
    # Prefer cutting on a sentence or space boundary
    for sep in (". ", "\n", " "):
        idx = cut.rfind(sep)
        if idx > int(max_chars * 0.65):
            cut = cut[: idx + (1 if sep == ". " else 0)]
            break
    return cut.rstrip() + "..."


class ToolRegistry:
    """Central registry uniting self-registered Python modules and MCP servers."""

    def __init__(self, ctx: Optional[ToolContext] = None):
        self.ctx = ctx or ToolContext()
        self._entries: dict[str, ToolEntry] = {}
        self._in_flight: set[str] = set()
        self._in_flight_tools: set[str] = set()
        self._recent_calls: dict[str, tuple[float, str]] = {}
        self._tool_call_times: dict[str, list[float]] = {}

    def register(self, entry: ToolEntry) -> None:
        self._entries[entry.name] = entry

    def load_decorated_tools(self) -> int:
        count = 0
        for e in _DECORATED_TOOLS:
            self._entries[e.name] = e
            count += 1
        return count

    def autodiscover_package(self, package_name: str = "tools") -> int:
        """Imports all modules in `tools/` so their @register_tool decorators fire."""
        pkg = importlib.import_module(package_name)
        for mod_info in pkgutil.iter_modules(pkg.__path__, prefix=f"{package_name}."):
            if mod_info.name.endswith(".registry"):
                continue
            try:
                importlib.import_module(mod_info.name)
            except Exception as exc:
                print(f"⚠️ [TOOL REGISTRY]: Skipping {mod_info.name} ({exc})", flush=True)
        return self.load_decorated_tools()

    def register_mcp_server(self, mcp_server, skip_names: Optional[set[str]] = None) -> int:
        """Imports tools from an MCPServer instance into the unified registry."""
        skip = _ME3_MCP_SKIP if skip_names is None else skip_names
        tools = mcp_server._tool_manager.list_tools()
        added = 0
        for t in tools:
            if t.name in skip or t.name in self._entries:
                continue
            raw_params = getattr(t, "parameters", {}) or {}
            properties = raw_params.get("properties", {})
            required = raw_params.get("required", [])
            clean_props = {}
            for pname, pval in properties.items():
                clean_props[pname] = {
                    "type": pval.get("type", "string"),
                    "description": pval.get("description", pval.get("title", pname)),
                }
                if "default" in pval:
                    clean_props[pname]["default"] = pval["default"]
            entry = ToolEntry(
                name=t.name,
                fn=t.fn,
                description=t.description or f"MCP tool {t.name}",
                properties=clean_props,
                required=required,
                group=_ME3_MCP_GROUPS.get(t.name, "smart_home"),
                source="mcp",
            )
            self._entries[t.name] = entry
            added += 1
        return added

    def list_entries(self, enabled_groups: Optional[set[str]] = None) -> list[ToolEntry]:
        if enabled_groups is None:
            return list(self._entries.values())
        return [e for e in self._entries.values() if e.group in enabled_groups]

    def get_schemas(
        self,
        enabled_groups: Optional[set[str]] = None,
        redundancy_confirmation: bool = True,
    ) -> list[FunctionSchema]:
        return [
            e.to_function_schema(include_confirmed_param=redundancy_confirmation)
            for e in self.list_entries(enabled_groups)
        ]

    async def invoke(self, name: str, arguments: Optional[dict] = None) -> str:
        entry = self._entries.get(name)
        if entry is None:
            return f"Unknown tool '{name}'."

        kwargs = dict(arguments or {})
        settings = self.ctx.settings_mgr.current if self.ctx.settings_mgr else None
        confirm_on = bool(settings.redundancy_confirmation) if settings else True
        ext_thinking = bool(settings.live_extended_thinking) if settings else False

        # Redundancy confirmation gate
        confirmed_flag = bool(kwargs.pop("confirmed", False))
        if entry.confirm and confirm_on and not confirmed_flag:
            return (
                f"CONFIRMATION REQUIRED: Before executing '{entry.confirm_label}', briefly restate "
                f"what you are about to do with arguments {kwargs} and ask the user for confirmation. "
                f"Only call '{entry.name}' again with confirmed=true after they say yes."
            )

        # In-flight & runaway-loop circuit breaker (prevents slow tool storms even with varied query wording)
        call_sig = f"{name}:{sorted((k, str(v)) for k, v in kwargs.items())}"
        now_m = time.monotonic()
        if entry.slow:
            if call_sig in self._in_flight or name in self._in_flight_tools:
                return f"'{name}' is already running; wait for the current result."
            prev = self._recent_calls.get(call_sig)
            if prev is not None and (now_m - prev[0]) < 4.0:
                return prev[1]
            # Sliding-window rate limit: max 3 invocations of the same slow tool within 15 s
            hist = [ts for ts in self._tool_call_times.get(name, []) if (now_m - ts) < 15.0]
            if len(hist) >= 3:
                return f"Rate limit reached for '{name}'; summarize the result you already received."
            hist.append(now_m)
            self._tool_call_times[name] = hist
            self._in_flight.add(call_sig)
            self._in_flight_tools.add(name)

        # Slow tool immediate spoken + GUI filler via pre-recorded local WAV bank (<25 ms, $0.00 API cost)
        # Never sends mid-turn client_content to Gemini Live (prevents Live interruptions & duplicate loops).
        if entry.slow:
            spoken_ack = entry.ack_phrase
            if self.ctx.filler_player is not None:
                try:
                    spoken_ack, _played = self.ctx.filler_player.play(
                        entry.filler_category,
                        fallback_text=entry.ack_phrase,
                    )
                except Exception:
                    spoken_ack = entry.ack_phrase
            if not ext_thinking and self.ctx.ipc is not None and spoken_ack:
                try:
                    self.ctx.ipc.publish_transcript("ai", "append", f"{spoken_ack} ")
                except Exception:
                    pass

        if self.ctx.hw_mgr:
            try:
                self.ctx.hw_mgr.on_thinking(f"Tool: {name[:12]}")
            except Exception:
                pass

        t0 = time.perf_counter()
        sig = inspect.signature(entry.fn)
        if "ctx" in sig.parameters:
            kwargs["ctx"] = self.ctx

        out = ""
        try:
            if inspect.iscoroutinefunction(entry.fn):
                result = await entry.fn(**kwargs)
            else:
                result = await asyncio.to_thread(entry.fn, **kwargs)
            out = sanitize_tool_return(str(result))
            if entry.slow:
                self._recent_calls[call_sig] = (time.monotonic(), out)
        except Exception as exc:
            out = sanitize_tool_return(f"Error executing '{name}': {exc}")
        finally:
            self._in_flight.discard(call_sig)
            self._in_flight_tools.discard(name)
            dur_ms = (time.perf_counter() - t0) * 1000.0
            if self.ctx.conv_logger:
                safe_args = {k: v for k, v in kwargs.items() if k != "ctx"}
                self.ctx.conv_logger.log_tool_call(name, safe_args, out, dur_ms)
        return out

    def bind_to_pipecat(
        self,
        llm_service,
        enabled_groups: Optional[set[str]] = None,
        benchmark_logger=None,
    ) -> list[FunctionSchema]:
        """Registers all enabled tools onto a Pipecat GeminiLiveLLMService."""
        settings = self.ctx.settings_mgr.current if self.ctx.settings_mgr else None
        confirm_on = bool(settings.redundancy_confirmation) if settings else True
        entries = self.list_entries(enabled_groups)

        for entry in entries:
            tname = entry.name

            def _make(tool_name: str):
                async def _handler(params: FunctionCallParams):
                    t0 = time.perf_counter()
                    if benchmark_logger:
                        benchmark_logger.record_tool_start(tool_name, t0)
                    res = await self.invoke(tool_name, dict(params.arguments or {}))
                    if benchmark_logger:
                        benchmark_logger.record_tool_finish(tool_name, time.perf_counter())
                    await params.result_callback(res)

                return _handler

            llm_service.register_function(tname, _make(tname))

        return self.get_schemas(enabled_groups, redundancy_confirmation=confirm_on)
