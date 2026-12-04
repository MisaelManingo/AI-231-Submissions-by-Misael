#!/usr/bin/env python3
"""Self-registering local coding & workspace file tools for Berry Good Listener (ME4)."""

from __future__ import annotations

import functools
import http.server
import json
import socketserver
import threading
from pathlib import Path
from config import BASE_DIR
from coding.sandbox import WorkspaceSandbox
from tools.registry import ToolContext, register_tool

_WORKSPACE_HTTP_SERVER = None
_WORKSPACE_HTTP_LOCK = threading.Lock()
_WORKSPACE_HTTP_PORT = 8080


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def ensure_workspace_preview_server(workspace_root: Path, port: int = _WORKSPACE_HTTP_PORT) -> int:
    """Starts a lightweight local HTTP server over workspace/ so generated websites open immediately."""
    global _WORKSPACE_HTTP_SERVER, _WORKSPACE_HTTP_PORT
    with _WORKSPACE_HTTP_LOCK:
        if _WORKSPACE_HTTP_SERVER is not None:
            return _WORKSPACE_HTTP_PORT
        handler = functools.partial(_QuietHandler, directory=str(workspace_root))
        for candidate in (port, 8081, 8082):
            try:
                socketserver.TCPServer.allow_reuse_address = True
                srv = socketserver.ThreadingTCPServer(("127.0.0.1", candidate), handler)
                srv.daemon_threads = True
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                _WORKSPACE_HTTP_SERVER = srv
                _WORKSPACE_HTTP_PORT = candidate
                print(f"🌐 [WORKSPACE PREVIEW]: Hosting {workspace_root} at http://localhost:{candidate}/", flush=True)
                return candidate
            except OSError:
                continue
        return port


@register_tool(
    group="coding",
    slow=True,
    ack_phrase="On it, starting the coding task in the background.",
    filler_category="coding",
    confirm=True,
    confirm_label="start a coding task",
)
def start_coding_task(ctx: ToolContext, task_name: str, instructions: str) -> str:
    """
    Starts a background coding job inside the sandboxed local workspace/ folder using the
    configured CodingBackend (default agy CLI with Gemini 4 Hydrogen on Pro quota, with Gemini API fallback).
    ALWAYS use this whenever the user asks to create, build, update, or redesign ANY website,
    webpage, GitHub Pages project, or code project inside workspace/ — never write raw HTML yourself.
    When an index.html is generated, a local preview URL on http://localhost:8080/<project>/index.html is served automatically.
    task_name: Short name for the project (used as subfolder under workspace/).
    instructions: Complete specification of what to build, test, and verify.
    """
    workspace_root = BASE_DIR / "workspace"
    backend = ctx.coding_backend
    if backend is None:
        from coding.backend import create_coding_backend
        backend = create_coding_backend(workspace_root, ctx.settings_mgr, ctx.token_tracker)

    def _run(task):
        res = backend.run_task(
            task_name=task_name,
            instructions=instructions,
            cancel_event=task.cancel_event,
            on_step=lambda st: ctx.task_mgr.update_step(task.id, st) if ctx.task_mgr else None,
        )
        summary = res.summary
        try:
            proj = Path(res.project_dir)
            idx_html = proj / "index.html"
            html_target = idx_html if idx_html.is_file() else next(iter(sorted(proj.glob("*.html"))), None)
            if res.ok and html_target is not None:
                port = ensure_workspace_preview_server(workspace_root)
                rel_url = f"http://localhost:{port}/{proj.name}/{html_target.name}"
                if rel_url not in summary:
                    summary = f"{summary.rstrip('.')} Preview ready at {rel_url} (or ask to publish to GitHub Pages)."
                if ctx.ipc is not None:
                    ctx.ipc.publish_links(
                        f"Website Ready: {proj.name}",
                        [{"title": f"Preview {proj.name}", "url": rel_url}],
                    )
        except Exception:
            pass
        return summary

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
            full = sb.read_file(path, max_chars=24000)
            lines = full.splitlines()
            excerpt = full[:700]
            note = f" (truncated; {len(lines)} lines / {len(full)} chars total on disk)" if len(full) > 700 else ""
            return f"File '{path}'{note}:\n{excerpt}"
        if act == "write":
            return sb.write_file(path, content)
        if act == "list":
            items = sb.list_dir(path)
            suffix = f" ... (+{len(items) - 20} more)" if len(items) > 20 else ""
            return json.dumps(items[:20]) + suffix
        if act == "search":
            hits = sb.search_files(path, max_hits=10)
            return "\n".join(hits)[:700] or "(no matches)"
        return f"Unknown workspace_file action: {action}"
    except Exception as exc:
        return f"Workspace sandbox error: {exc}"
