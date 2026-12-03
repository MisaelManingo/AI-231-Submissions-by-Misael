#!/usr/bin/env python3
"""Self-registering local coding & workspace file tools for Berry Good Listener (ME4)."""

from __future__ import annotations

import json
from config import BASE_DIR
from coding.sandbox import WorkspaceSandbox
from tools.registry import ToolContext, register_tool


@register_tool(
    group="coding",
    slow=True,
    ack_phrase="On it, starting the coding task in the background.",
    confirm=True,
    confirm_label="start a coding task",
)
def start_coding_task(ctx: ToolContext, task_name: str, instructions: str) -> str:
    """
    Starts a background coding job inside the sandboxed local workspace/ folder using the
    configured CodingBackend (default GeminiCodingBackend with selected coding model).
    task_name: Short name for the project (used as subfolder under workspace/).
    instructions: Complete specification of what to build, test, and verify.
    """
    backend = ctx.coding_backend
    if backend is None:
        from coding.backend import create_coding_backend
        backend = create_coding_backend(BASE_DIR / "workspace", ctx.settings_mgr, ctx.token_tracker)

    def _run(task):
        res = backend.run_task(
            task_name=task_name,
            instructions=instructions,
            cancel_event=task.cancel_event,
            on_step=lambda st: ctx.task_mgr.update_step(task.id, st) if ctx.task_mgr else None,
        )
        return res.summary

    if ctx.task_mgr is not None:
        t = ctx.task_mgr.submit(name=f"Code: {task_name[:24]}", kind="coding", fn=_run, announce=True)
        return f"Coding task '{task_name}' started in background (id={t.id}). Files will appear in workspace/."
    return _run(type("T", (), {"cancel_event": None, "id": "inline"})())


@register_tool(group="core_local")
def workspace_file(ctx: ToolContext, action: str, path: str = "", content: str = "") -> str:
    """
    Reads, writes, lists, or searches files strictly inside the local workspace/ sandbox.
    action: 'read', 'write', 'list', or 'search'.
    path: Relative path inside workspace/ (or regex pattern when action='search').
    content: File text when action='write'.
    """
    sb = WorkspaceSandbox(BASE_DIR / "workspace")
    act = (action or "").lower().strip()
    try:
        if act == "read":
            return sb.read_file(path, max_chars=2500)
        if act == "write":
            return sb.write_file(path, content)
        if act == "list":
            return json.dumps(sb.list_dir(path))
        if act == "search":
            return "\n".join(sb.search_files(path)) or "(no matches)"
        return f"Unknown workspace_file action: {action}"
    except Exception as exc:
        return f"Workspace sandbox error: {exc}"
