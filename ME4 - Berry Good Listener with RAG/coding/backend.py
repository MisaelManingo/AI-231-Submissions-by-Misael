#!/usr/bin/env python3
"""
Unified CodingBackend Interface for Berry Good Listener w/ RAG (ME4).

Phase 0 empirically verified that Google's hosted Antigravity Interactions API
(`antigravity-preview-latest`) returns 400 Missing required field 'environment'
when called without a remote sandbox. Therefore:
  1. GeminiCodingBackend (DEFAULT ACTIVE): Stateful multi-turn Gemini function-calling
     loop using the user's selected AGY/coding model (default gemini-3.8-flash,
     effort MEDIUM) bound directly to our WorkspaceSandbox local tools.
  2. AntigravityLocalSDKBackend (optional): Wraps installed `google-antigravity`
     LocalAgentConfig over the same workspace.
  3. AntigravityRemoteBackend (optional): Hosted Antigravity Interactions API
     with environment='remote' + previous_interaction_id + max_total_tokens.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .sandbox import WorkspaceSandbox


@dataclass
class CodingResult:
    ok: bool
    summary: str
    project_dir: Path
    files_written: list[str] = field(default_factory=list)
    steps_taken: int = 0
    tokens_used: int = 0


class CodingBackend(ABC):
    name: str = "base"

    @abstractmethod
    def run_task(
        self,
        task_name: str,
        instructions: str,
        cancel_event: Optional[threading.Event] = None,
        on_step: Optional[Callable[[str], None]] = None,
    ) -> CodingResult:
        """Executes a coding task inside the local workspace."""


class GeminiCodingBackend(CodingBackend):
    """
    Default local coding agent: Gemini function-calling loop over WorkspaceSandbox tools.
    Honors selected coding_model (3.5 Flash Lite / 3.8 Flash / 4 Hydrogen) and effort_level (MEDIUM).
    """

    name = "gemini_local_loop"

    def __init__(
        self,
        workspace_root: Path,
        settings_mgr=None,
        token_tracker=None,
        api_key: str = "",
        max_steps: int = 18,
        max_total_tokens: int = 80_000,
    ):
        self.workspace_root = Path(workspace_root).resolve()
        self.sandbox = WorkspaceSandbox(self.workspace_root)
        self.settings_mgr = settings_mgr
        self.token_tracker = token_tracker
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
        self.max_steps = max_steps
        self.max_total_tokens = max_total_tokens

    def _build_declarations(self):
        from google.genai import types

        return [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="read_file",
                        description="Read a text file inside the workspace.",
                        parameters={
                            "type": "OBJECT",
                            "properties": {"path": {"type": "STRING", "description": "Relative path inside workspace."}},
                            "required": ["path"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="write_file",
                        description="Create or overwrite a file inside the workspace.",
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "path": {"type": "STRING", "description": "Relative path inside workspace."},
                                "content": {"type": "STRING", "description": "Full file contents."},
                            },
                            "required": ["path", "content"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="list_files",
                        description="List files and folders in a relative workspace directory.",
                        parameters={
                            "type": "OBJECT",
                            "properties": {"path": {"type": "STRING", "description": "Relative subdir (default '')."}},
                        },
                    ),
                    types.FunctionDeclaration(
                        name="search_files",
                        description="Regex search inside workspace files.",
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "pattern": {"type": "STRING"},
                                "path": {"type": "STRING"},
                            },
                            "required": ["pattern"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="run_command",
                        description="Run an allowlisted command (pytest, python3, git status, etc.) inside workspace. No shell.",
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "argv": {"type": "ARRAY", "items": {"type": "STRING"}},
                                "cwd": {"type": "STRING", "description": "Relative working dir inside workspace."},
                            },
                            "required": ["argv"],
                        },
                    ),
                ]
            )
        ]

    def _exec_tool(self, name: str, args: dict, files_written: list[str]) -> str:
        try:
            if name == "read_file":
                return self.sandbox.read_file(args.get("path", ""))
            if name == "write_file":
                rel = args.get("path", "")
                res = self.sandbox.write_file(rel, args.get("content", ""))
                if rel not in files_written:
                    files_written.append(rel)
                return res
            if name == "list_files":
                return json.dumps(self.sandbox.list_dir(args.get("path", "")))
            if name == "search_files":
                return "\n".join(self.sandbox.search_files(args.get("pattern", ""), args.get("path", ""))) or "(no matches)"
            if name == "run_command":
                res = self.sandbox.run_command(list(args.get("argv") or []), cwd_rel=args.get("cwd", ""))
                return json.dumps(res)
            return f"Unknown tool: {name}"
        except Exception as exc:
            return f"TOOL_ERROR ({type(exc).__name__}): {exc}"

    def run_task(
        self,
        task_name: str,
        instructions: str,
        cancel_event: Optional[threading.Event] = None,
        on_step: Optional[Callable[[str], None]] = None,
    ) -> CodingResult:
        from google import genai
        from google.genai import types

        slug = re.sub(r"[^a-z0-9]+", "_", task_name.lower()).strip("_")[:40] or "project"
        project_dir = self.workspace_root / slug
        project_dir.mkdir(parents=True, exist_ok=True)

        s = self.settings_mgr.current if self.settings_mgr else None
        model = s.coding_model if s else "gemini-3.8-flash"
        effort = s.effort_level if s else "MEDIUM"

        client = genai.Client(api_key=self.api_key)
        tools = self._build_declarations()
        sys_inst = (
            f"You are Berry's local software engineer on Raspberry Pi 5. "
            f"Put all project files inside relative folder '{slug}/'. "
            f"Write complete, clean, working code with no placeholders, then verify syntax/tests with run_command. "
            f"End with a concise 1-2 sentence plain-text summary (read aloud)."
        )

        contents: list[Any] = [
            types.Content(
                role="user",
                parts=[types.Part(text=f"Project folder: {slug}/\nTask: {task_name}\nInstructions:\n{instructions}")],
            )
        ]

        files_written: list[str] = []
        total_tokens = 0
        final_text = ""

        for step in range(1, self.max_steps + 1):
            if cancel_event and cancel_event.is_set():
                return CodingResult(False, "Coding task cancelled.", project_dir, files_written, step, total_tokens)
            if total_tokens >= self.max_total_tokens:
                return CodingResult(
                    True,
                    f"Stopped at token budget ({total_tokens:,} tokens). Files saved in workspace/{slug}/.",
                    project_dir,
                    files_written,
                    step,
                    total_tokens,
                )

            if on_step:
                on_step(f"Step {step}/{self.max_steps} ({model})")

            cfg_kwargs: dict[str, Any] = {"system_instruction": sys_inst, "tools": tools}
            try:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=effort)
            except Exception:
                pass

            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            um = getattr(resp, "usage_metadata", None)
            if um:
                total_tokens += int(getattr(um, "total_token_count", 0) or 0)
                if self.token_tracker:
                    self.token_tracker.record_usage_metadata(model, um)

            cand = resp.candidates[0] if getattr(resp, "candidates", None) else None
            if cand is None or cand.content is None:
                break
            contents.append(cand.content)

            fcalls = [p.function_call for p in (cand.content.parts or []) if getattr(p, "function_call", None)]
            if not fcalls:
                final_text = (resp.text or "").strip()
                break

            resp_parts = []
            for fc in fcalls:
                if on_step:
                    on_step(f"{fc.name} ({step})")
                out = self._exec_tool(fc.name, dict(fc.args or {}), files_written)
                resp_parts.append(
                    types.Part(function_response=types.FunctionResponse(name=fc.name, response={"result": out}))
                )
            contents.append(types.Content(role="user", parts=resp_parts))

        summary = final_text or f"Finished coding '{task_name}' in workspace/{slug}/ ({len(files_written)} files)."
        return CodingResult(True, summary, project_dir, files_written, step, total_tokens)


class AntigravityLocalSDKBackend(CodingBackend):
    """Secondary local backend using installed `google-antigravity` LocalAgentConfig."""

    name = "antigravity_local_sdk"

    def __init__(self, workspace_root: Path, settings_mgr=None, api_key: str = ""):
        self.workspace_root = Path(workspace_root).resolve()
        self.settings_mgr = settings_mgr
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")

    def run_task(self, task_name: str, instructions: str, cancel_event=None, on_step=None) -> CodingResult:
        from google.antigravity import (
            Agent,
            BuiltinTools,
            CapabilitiesConfig,
            GeminiAPIEndpoint,
            GeminiModelOptions,
            LocalAgentConfig,
            ModelTarget,
            ThinkingLevel,
        )
        from google.antigravity.hooks import policy as agy_policy

        slug = re.sub(r"[^a-z0-9]+", "_", task_name.lower()).strip("_")[:40] or "project"
        project_dir = self.workspace_root / slug
        project_dir.mkdir(parents=True, exist_ok=True)
        s = self.settings_mgr.current if self.settings_mgr else None
        model = (s.coding_model if s else "gemini-3.8-flash").replace("models/", "")
        effort = (s.effort_level if s else "MEDIUM").upper()
        lvl = getattr(ThinkingLevel, effort, ThinkingLevel.MEDIUM)

        async def _run():
            cfg = LocalAgentConfig(
                system_instructions=f"Write all files inside {project_dir}. Never touch anything outside {self.workspace_root}.",
                capabilities=CapabilitiesConfig(
                    enable_subagents=False,
                    disabled_tools=[BuiltinTools.RUN_COMMAND, BuiltinTools.SCHEDULE, BuiltinTools.INVOKE_SUBAGENT],
                ),
                workspaces=[str(self.workspace_root)],
                policies=[*agy_policy.workspace_only([str(self.workspace_root)])],
                model=ModelTarget(
                    name=model,
                    endpoint=GeminiAPIEndpoint(api_key=self.api_key, options=GeminiModelOptions(thinking_level=lvl)),
                ),
            )
            async with Agent(cfg) as ag:
                resp = await ag.chat(instructions)
                chunks = [tok async for tok in resp]
                return "".join(chunks)

        if on_step:
            on_step("Running Antigravity Local SDK")
        text = asyncio.run(_run())
        return CodingResult(True, text or f"Built '{task_name}' in workspace/{slug}/.", project_dir)


class AntigravityRemoteBackend(CodingBackend):
    """Hosted Antigravity Interactions API backend (requires remote sandbox environment)."""

    name = "antigravity_remote_api"

    def __init__(self, workspace_root: Path, settings_mgr=None, api_key: str = "", max_total_tokens: int = 60_000):
        self.workspace_root = Path(workspace_root).resolve()
        self.settings_mgr = settings_mgr
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
        self.max_total_tokens = max_total_tokens

    def run_task(self, task_name: str, instructions: str, cancel_event=None, on_step=None) -> CodingResult:
        from google import genai

        slug = re.sub(r"[^a-z0-9]+", "_", task_name.lower()).strip("_")[:40] or "project"
        project_dir = self.workspace_root / slug
        project_dir.mkdir(parents=True, exist_ok=True)
        s = self.settings_mgr.current if self.settings_mgr else None
        model = s.coding_model if s else "gemini-3.8-flash"

        if on_step:
            on_step("Running Hosted Antigravity API")
        client = genai.Client(api_key=self.api_key)
        inter = client.interactions.create(
            agent="antigravity-preview-latest",
            input=instructions,
            environment="remote",
            agent_config={"type": "antigravity", "model": model, "max_total_tokens": self.max_total_tokens},
        )
        out = getattr(inter, "output_text", None) or str(getattr(inter, "outputs", "Completed"))
        (project_dir / "REMOTE_RESULT.md").write_text(out, encoding="utf-8")
        return CodingResult(True, out[:300], project_dir, ["REMOTE_RESULT.md"])


def create_coding_backend(
    workspace_root: Path,
    settings_mgr=None,
    token_tracker=None,
    backend_kind: str = "gemini_local_loop",
) -> CodingBackend:
    k = os.getenv("ME4_CODING_BACKEND", backend_kind).lower().strip()
    if k == "antigravity_local_sdk":
        return AntigravityLocalSDKBackend(workspace_root, settings_mgr=settings_mgr)
    if k == "antigravity_remote_api":
        return AntigravityRemoteBackend(workspace_root, settings_mgr=settings_mgr)
    return GeminiCodingBackend(workspace_root, settings_mgr=settings_mgr, token_tracker=token_tracker)
