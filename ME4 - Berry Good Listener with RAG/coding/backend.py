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
import shutil
import subprocess
import sys
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from core.retry import call_with_retry
from .sandbox import (
    SCRUBBED_ENV_KEYS,
    WorkspaceSandbox,
    check_text_for_dangerous_commands,
)

_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_QUOTA_OR_AUTH_MARKERS = (
    "429",
    "quota",
    "rate limit",
    "rate_limit",
    "resource_exhausted",
    "exhausted",
    "capacity",
    "too many requests",
    "unauthenticated",
    "not logged in",
    "login required",
    "sign in",
    "authentication",
)


def _format_concise_coding_summary(
    raw_text: str,
    slug: str,
    files_written: list[str],
    *,
    max_chars: int = 320,
) -> str:
    """Enforces 2-3 sentence tool-return hygiene: strips raw code blocks and caps summary length."""
    cleaned = _CODE_FENCE_RE.sub("", str(raw_text or "")).strip()
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        flist = ", ".join(files_written[:4]) if files_written else "project files"
        return f"Finished coding in workspace/{slug}/ ({len(files_written)} files: {flist})."
    # Keep at most 3 sentences and <= max_chars
    sents = re.split(r"(?<=[.!?])\s+", cleaned)
    short = " ".join(sents[:3])
    if len(short) > max_chars:
        short = short[: max_chars - 3].rsplit(" ", 1)[0].rstrip(".,;:") + "..."
    if files_written and slug not in short:
        flist = ", ".join(Path(f).name for f in files_written[:4])
        suffix = f" Saved in workspace/{slug}/ ({flist})."
        if len(short) + len(suffix) <= max_chars + 60:
            short = short.rstrip(".") + "." + suffix
    return short


def resolve_agy_model(agy_model: str = "gemini-4-hydrogen", effort_level: str = "MEDIUM") -> str:
    """Combines the dedicated AGY CLI model setting + Effort level into a valid `agy --model` ID.

    `agy models` encodes effort directly into model IDs (e.g. `gemini-4-hydrogen-medium`,
    `gemini-4-carbon-high`, `claude-sonnet-5-5-medium`).
    """
    m = (agy_model or "gemini-4-hydrogen").replace("models/", "").strip().lower()
    eff = (effort_level or "MEDIUM").strip().lower()
    if eff not in ("low", "medium", "high"):
        eff = "medium"
    if any(m.endswith(sfx) for sfx in ("-low", "-medium", "-high", "-xhigh")):
        return m
    if m in ("gemini-4-hydrogen", "gemini-4-carbon", "gemini-4-neon", "claude-sonnet-5-5", "claude-opus-5-5"):
        return f"{m}-{eff}"
    if m == "gemini-3.5-flash-lite":
        return "gemini-4-hydrogen-low"
    return f"gemini-4-hydrogen-{eff}"


def find_agy_binary() -> Optional[str]:
    """Locates the installed Antigravity CLI (`agy`) binary on Raspberry Pi 5."""
    candidates = [
        os.getenv("ME4_AGY_BIN", ""),
        os.getenv("ANTIGRAVITY_AGENTAPI_EXE", ""),
        shutil.which("agy") or "",
        str(Path.home() / ".gemini" / "bin" / "agy"),
        str(Path.home() / ".gemini" / "antigravity" / "bin" / "agy"),
        str(Path.home() / ".local" / "bin" / "agy"),
        "/usr/local/bin/agy",
    ]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    return None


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

    def _exec_tool(self, name: str, args: dict, files_written: list[str], default_cwd: str = "") -> str:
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
                cwd_arg = (args.get("cwd") or "").strip() or default_cwd
                res = self.sandbox.run_command(list(args.get("argv") or []), cwd_rel=cwd_arg)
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
        token_budget = int(getattr(s, "coding_max_tokens", self.max_total_tokens) or self.max_total_tokens) if s else self.max_total_tokens

        client = genai.Client(api_key=self.api_key, http_options=types.HttpOptions(timeout=60_000))
        tools = self._build_declarations()
        sys_inst = (
            f"You are Berry's local software engineer on Raspberry Pi 5. "
            f"Put all project files inside relative folder '{slug}/' (run_command defaults cwd to '{slug}/'). "
            f"If '{slug}/sources/' exists, treat it as READ-ONLY reference material from the user's knowledge base "
            f"(never modify files inside sources/; write any updated spreadsheet/document at '{slug}/<filename>'). "
            f"For websites: build a clean, polished, visually engaging, responsive single-page index.html "
            f"(embedded CSS/JS, well-structured sections/cards/filters, concise ~15-35 KB and under ~700 lines so it "
            f"completes quickly and cleanly — never bloat into a 100+ KB file). Always include the footer "
            f"'Created by Berry Good Listener on Raspberry Pi 5'. "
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
            if total_tokens >= token_budget:
                return CodingResult(
                    True,
                    f"Stopped at token budget ({total_tokens:,}/{token_budget:,} tokens). Files saved in workspace/{slug}/.",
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

            resp = call_with_retry(
                lambda: client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                ),
                max_attempts=3,
                base_delay=1.2,
                label=f"Coding({model})",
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
                out = self._exec_tool(fc.name, dict(fc.args or {}), files_written, default_cwd=slug)
                resp_parts.append(
                    types.Part(function_response=types.FunctionResponse(name=fc.name, response={"result": out}))
                )
            contents.append(types.Content(role="user", parts=resp_parts))

        summary = _format_concise_coding_summary(final_text, slug, files_written)
        return CodingResult(True, summary, project_dir, files_written, step, total_tokens)


class AgyCLICodingBackend(CodingBackend):
    """
    Primary $0.00 API-credit coding backend delegating to headless Antigravity CLI (`agy -p`)
    using the user's authenticated Google AI Pro subscription quota.

    Security & fallback guarantees:
    - Runs pre-flight dangerous-command screening on task instructions.
    - Executes strictly inside `cwd=workspace/<slug>/` with `--mode auto` (never
      `--dangerously-skip-permissions`) and strips GEMINI_API_KEY / GOOGLE_API_KEY /
      GH_TOKEN / GITHUB_TOKEN from child env so Pro OAuth quota is always used ($0 API burn)
      and secrets/GitHub push remain guarded by `tools/github_tools.py`.
    - Verifies no escaping symlinks were created inside `workspace/<slug>/`.
    - Automatically falls back to `GeminiCodingBackend` (`gemini-3.8-flash`) if `agy` is
      unavailable, unauthenticated, times out, or hits Pro quota/rate limits.
    """

    name = "agy_cli"

    def __init__(
        self,
        workspace_root: Path,
        settings_mgr=None,
        token_tracker=None,
        fallback_backend: Optional[CodingBackend] = None,
        timeout_s: int = 180,
    ):
        self.workspace_root = Path(workspace_root).resolve()
        self.sandbox = WorkspaceSandbox(self.workspace_root)
        self.settings_mgr = settings_mgr
        self.token_tracker = token_tracker
        self.timeout_s = max(30, int(timeout_s))
        self.fallback = fallback_backend or GeminiCodingBackend(
            self.workspace_root,
            settings_mgr=settings_mgr,
            token_tracker=token_tracker,
        )

    def _build_child_env(self) -> dict[str, str]:
        """
        Preserves HOME/PATH and desktop D-Bus keyring access for Google AI Pro OAuth
        credentials while scrubbing all API keys/secrets and SSH_* vars (so `agy`
        always reads the desktop keyring token store consistently).
        """
        env = {}
        for k, v in os.environ.items():
            if k in SCRUBBED_ENV_KEYS or any(tok in k.upper() for tok in ("API_KEY", "SECRET", "TOKEN")):
                continue
            if k in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"):
                continue
            env[k] = v
        # Ensure desktop keyring D-Bus socket is reachable for Pro OAuth token lookup
        dbus_sock = Path(f"/run/user/{os.getuid()}/bus")
        if "DBUS_SESSION_BUS_ADDRESS" not in env and dbus_sock.exists():
            env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={dbus_sock}"
        # Ensure active Python venv (openpyxl, pandas, pymupdf) and agy binary dirs are first in PATH
        venv_bin = str(Path(sys.executable).resolve().parent)
        extra_paths = [
            venv_bin,
            str(Path.home() / ".gemini" / "bin"),
            str(Path.home() / ".gemini" / "antigravity" / "bin"),
            str(Path.home() / ".local" / "bin"),
        ]
        cur_path = env.get("PATH", "")
        env["PATH"] = ":".join(p for p in [*extra_paths, cur_path] if p)
        return env

    @staticmethod
    def _snapshot_files(project_dir: Path) -> dict[str, float]:
        snap: dict[str, float] = {}
        if not project_dir.exists():
            return snap
        for p in project_dir.rglob("*"):
            if any(part == ".git" or part.startswith(".lo_prof") for part in p.parts):
                continue
            if p.is_file():
                try:
                    snap[str(p.relative_to(project_dir))] = p.stat().st_mtime
                except OSError:
                    pass
        return snap

    def _verify_no_escaping_symlinks(self, project_dir: Path) -> None:
        """Removes any symlink pointing outside workspace_root as defense-in-depth."""
        for p in project_dir.rglob("*"):
            if p.is_symlink():
                real_p = Path(os.path.realpath(p))
                try:
                    real_p.relative_to(self.workspace_root)
                except ValueError:
                    try:
                        p.unlink()
                    except OSError:
                        pass

    def _run_fallback(
        self,
        reason: str,
        task_name: str,
        instructions: str,
        cancel_event: Optional[threading.Event],
        on_step: Optional[Callable[[str], None]],
    ) -> CodingResult:
        s = self.settings_mgr.current if self.settings_mgr else None
        fb_model = s.coding_model if s else "gemini-3.8-flash"
        print(f"↪️  [AGY CLI]: {reason}; falling back to GeminiCodingBackend ({fb_model}).", flush=True)
        if on_step:
            on_step(f"Fallback -> {fb_model}")
        return self.fallback.run_task(
            task_name=task_name,
            instructions=instructions,
            cancel_event=cancel_event,
            on_step=on_step,
        )

    def run_task(
        self,
        task_name: str,
        instructions: str,
        cancel_event: Optional[threading.Event] = None,
        on_step: Optional[Callable[[str], None]] = None,
    ) -> CodingResult:
        # Pre-flight defense-in-depth safety check before launching any coding agent
        check_text_for_dangerous_commands(instructions)

        agy_bin = find_agy_binary()
        if not agy_bin:
            return self._run_fallback("`agy` CLI binary not found", task_name, instructions, cancel_event, on_step)

        slug = re.sub(r"[^a-z0-9]+", "_", task_name.lower()).strip("_")[:40] or "project"
        project_dir = self.workspace_root / slug
        project_dir.mkdir(parents=True, exist_ok=True)
        before_snap = self._snapshot_files(project_dir)

        s = self.settings_mgr.current if self.settings_mgr else None
        agy_base_model = getattr(s, "agy_model", "gemini-4-hydrogen") if s else "gemini-4-hydrogen"
        effort = s.effort_level if s else "MEDIUM"
        agy_model = resolve_agy_model(agy_base_model, effort)

        py_exe = str(Path(sys.executable).resolve())
        scoped_prompt = (
            f"You are Berry's sandboxed software engineer working strictly inside the current directory ({project_dir}).\n"
            "STRICT SAFETY & TOOL RULES:\n"
            "- Only create, read, edit, or test files inside this current project directory.\n"
            "- NEVER read or modify parent folders, .env, ~/.ssh, /etc, or any file outside this folder.\n"
            "- NEVER run sudo, rm -rf /, curl|sh, git push --force, or gh repo delete.\n"
            "- Do NOT push to GitHub yourself (Berry's dedicated GitHub tools handle commits/pushes after user confirmation).\n"
            f"- IMPORTANT: Use file tools (list_dir, view_file, write_to_file, replace_file_content) for reading/writing "
            f"text, HTML, and source code. When running Python scripts that need openpyxl, pandas, or pymupdf, invoke "
            f"`{py_exe}` directly (system /usr/bin/python3 does not have those libraries).\n"
            "- If a `sources/` subfolder exists in this project directory, treat it as READ-ONLY reference material extracted "
            "from the user's knowledge base. Read `sources/` for accurate facts/tables/schemas; NEVER modify files inside `sources/` "
            "(write any new or updated output files to the project root instead).\n"
            "- For websites: create a clean, polished, visually engaging, responsive single-page index.html "
            "(embedded CSS/JS, well-structured sections, interactive filters/cards — substantial and informative, "
            "concise ~15-35 KB / under ~700 lines so it finishes rapidly without bloating to 100+ KB).\n"
            "- For any webpage footer, display 'Created by Berry Good Listener on Raspberry Pi 5'.\n"
            "- Write clean, complete, working code to disk before finishing.\n"
            "- End with a concise 2-3 sentence plain-text summary (no code blocks) suitable to be read aloud.\n\n"
            f"Task: {task_name}\n"
            f"Instructions:\n{instructions}"
        )

        # Session-only permission policy: allow safe read/test/spreadsheet commands inside --sandbox while denying dangerous ops.
        session_settings = json.dumps(
            {
                "permissions": {
                    "allow": [
                        "Bash(ls:*)",
                        "Bash(python3:*)",
                        f"Bash({py_exe}:*)",
                        "Bash(pytest:*)",
                        "Bash(node:*)",
                        "Bash(libreoffice:*)",
                        "Bash(git status:*)",
                        "Bash(git diff:*)",
                    ],
                    "deny": [
                        "Bash(sudo:*)",
                        "Bash(rm -rf /*)",
                        "Bash(curl:*)",
                        "Bash(wget:*)",
                        "Bash(git push:*)",
                        "Bash(gh repo delete:*)",
                    ],
                }
            }
        )

        argv = [
            agy_bin,
            "-p",
            scoped_prompt,
            "--mode",
            "auto",
            "--sandbox",
            "--disable-slash-commands",
            "--output-format",
            "stream-json",
            "--model",
            agy_model,
            "--settings",
            session_settings,
            "--print-timeout",
            f"{self.timeout_s}s",
        ]

        if on_step:
            on_step(f"Running agy ({agy_model}, Pro $0)")

        proc: Optional[subprocess.Popen] = None
        stdout_lines: list[str] = []
        stderr_chunks: list[str] = []
        final_chunks: list[str] = []
        denied_actions: list[str] = []
        steps = 0

        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(project_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=self._build_child_env(),
            )

            def _read_stderr():
                if proc and proc.stderr:
                    stderr_chunks.append(proc.stderr.read())

            t_err = threading.Thread(target=_read_stderr, daemon=True)
            t_err.start()

            assert proc.stdout is not None
            for raw_line in proc.stdout:
                if cancel_event and cancel_event.is_set():
                    proc.terminate()
                    return CodingResult(False, "Coding task cancelled.", project_dir, [], steps, 0)
                line = raw_line.strip()
                if not line:
                    continue
                stdout_lines.append(line)
                try:
                    ev = json.loads(line)
                    if isinstance(ev, dict):
                        # Parse agy stream-json v2 events (`event`: `step_update` / `result`) AND flat events
                        su = ev.get("step_update") if isinstance(ev.get("step_update"), dict) else None
                        res_obj = ev.get("result") if isinstance(ev.get("result"), dict) else None

                        if su is not None:
                            if su.get("step_type") == "tool" and su.get("state") == "ACTIVE":
                                steps += 1
                                tname = su.get("tool_name") or "tool"
                                if on_step:
                                    on_step(f"agy: {str(tname)[:20]} ({steps})")
                        elif res_obj is not None:
                            resp_txt = res_obj.get("response")
                            if isinstance(resp_txt, str) and resp_txt.strip():
                                final_chunks = [resp_txt.strip()]
                            for da in res_obj.get("denied_actions") or []:
                                if isinstance(da, dict):
                                    denied_actions.append(str(da.get("display_name") or da.get("action") or "tool"))
                                else:
                                    denied_actions.append(str(da))
                        else:
                            etype = str(ev.get("type", "")).lower()
                            if "tool" in etype or ev.get("tool_name") or ev.get("name"):
                                steps += 1
                                tname = ev.get("tool_name") or ev.get("name") or etype
                                if on_step:
                                    on_step(f"agy: {str(tname)[:20]} ({steps})")
                            for key in ("result", "text", "response", "output", "message", "delta"):
                                val = ev.get(key)
                                if isinstance(val, str) and val.strip():
                                    if key in ("result", "response", "output"):
                                        final_chunks = [val.strip()]
                                    else:
                                        final_chunks.append(val.strip())
                                    break
                except json.JSONDecodeError:
                    final_chunks.append(line)

            rc = proc.wait(timeout=15)
            t_err.join(timeout=2)
        except subprocess.TimeoutExpired:
            if proc:
                proc.kill()
            return self._run_fallback("agy CLI timed out", task_name, instructions, cancel_event, on_step)
        except Exception as exc:
            if proc and proc.poll() is None:
                proc.kill()
            return self._run_fallback(f"agy CLI launch error ({exc})", task_name, instructions, cancel_event, on_step)

        stderr_txt = "".join(stderr_chunks).strip()
        combined_err = (stderr_txt + " " + " ".join(stdout_lines[-5:])).lower()

        if rc != 0:
            if any(m in combined_err for m in _QUOTA_OR_AUTH_MARKERS):
                return self._run_fallback(
                    "agy Pro quota/auth limit reached",
                    task_name,
                    instructions,
                    cancel_event,
                    on_step,
                )
            # If agy timed out AFTER already writing non-empty files, keep its work ($0)
            # instead of throwing it away and burning paid fallback tokens.
            if rc == 3 or "timeout" in combined_err:
                self._verify_no_escaping_symlinks(project_dir)
                after_snap = self._snapshot_files(project_dir)
                partial_files = sorted(
                    f"{slug}/{rel}"
                    for rel, mtime in after_snap.items()
                    if (rel not in before_snap or mtime > before_snap[rel])
                    and (project_dir / rel).is_file()
                    and (project_dir / rel).stat().st_size > 0
                )
                if partial_files:
                    flist = ", ".join(Path(f).name for f in partial_files[:4])
                    return CodingResult(
                        ok=True,
                        summary=f"Generated {len(partial_files)} file(s) ({flist}) in workspace/{slug}/ before agy hit its time limit.",
                        project_dir=project_dir,
                        files_written=partial_files,
                        steps_taken=max(1, steps),
                        tokens_used=0,
                    )
            return self._run_fallback(
                f"agy exited {rc} ({stderr_txt[:120] or 'error'})",
                task_name,
                instructions,
                cancel_event,
                on_step,
            )

        self._verify_no_escaping_symlinks(project_dir)
        after_snap = self._snapshot_files(project_dir)
        files_written = sorted(
            f"{slug}/{rel}"
            for rel, mtime in after_snap.items()
            if rel not in before_snap or mtime > before_snap[rel]
        )

        # If agy exited 0 but wrote NO files (e.g. a command was auto-denied in headless mode),
        # automatically fall back instead of silently reporting an empty folder as success!
        if not files_written and (denied_actions or not final_chunks):
            reason = (
                f"agy produced no files (denied: {', '.join(denied_actions)})"
                if denied_actions
                else "agy exited with no files created"
            )
            return self._run_fallback(reason, task_name, instructions, cancel_event, on_step)

        raw_final = " ".join(final_chunks).strip()
        summary = _format_concise_coding_summary(raw_final, slug, files_written)
        return CodingResult(
            ok=True,
            summary=summary,
            project_dir=project_dir,
            files_written=files_written,
            steps_taken=max(1, steps),
            tokens_used=0,  # $0.00 Gemini API credits (Pro subscription)
        )


class SmartCodingBackend(CodingBackend):
    """Dispatches coding tasks based on live Settings (`agy_cli` default -> Flash fallback, or `gemini_api`)."""

    name = "smart_coding"

    def __init__(self, workspace_root: Path, settings_mgr=None, token_tracker=None):
        self.workspace_root = Path(workspace_root).resolve()
        self.settings_mgr = settings_mgr
        self.token_tracker = token_tracker
        self.gemini_backend = GeminiCodingBackend(
            self.workspace_root, settings_mgr=settings_mgr, token_tracker=token_tracker
        )
        self.agy_backend = AgyCLICodingBackend(
            self.workspace_root,
            settings_mgr=settings_mgr,
            token_tracker=token_tracker,
            fallback_backend=self.gemini_backend,
        )

    def run_task(
        self,
        task_name: str,
        instructions: str,
        cancel_event: Optional[threading.Event] = None,
        on_step: Optional[Callable[[str], None]] = None,
    ) -> CodingResult:
        s = self.settings_mgr.current if self.settings_mgr else None
        choice = (s.coding_backend if s else "agy_cli").lower().strip()
        if choice == "gemini_api":
            return self.gemini_backend.run_task(task_name, instructions, cancel_event=cancel_event, on_step=on_step)
        return self.agy_backend.run_task(task_name, instructions, cancel_event=cancel_event, on_step=on_step)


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
    backend_kind: str = "smart_coding",
) -> CodingBackend:
    k = os.getenv("ME4_CODING_BACKEND", backend_kind).lower().strip()
    if k == "agy_cli":
        return AgyCLICodingBackend(workspace_root, settings_mgr=settings_mgr, token_tracker=token_tracker)
    if k == "gemini_local_loop" or k == "gemini_api":
        return GeminiCodingBackend(workspace_root, settings_mgr=settings_mgr, token_tracker=token_tracker)
    if k == "antigravity_local_sdk":
        return AntigravityLocalSDKBackend(workspace_root, settings_mgr=settings_mgr)
    if k == "antigravity_remote_api":
        return AntigravityRemoteBackend(workspace_root, settings_mgr=settings_mgr)
    return SmartCodingBackend(workspace_root, settings_mgr=settings_mgr, token_tracker=token_tracker)
