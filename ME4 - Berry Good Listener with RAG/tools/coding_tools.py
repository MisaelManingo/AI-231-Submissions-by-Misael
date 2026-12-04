#!/usr/bin/env python3
"""Self-registering local coding & workspace file tools for Berry Good Listener (ME4)."""

from __future__ import annotations

import difflib
import functools
import http.server
import json
import re
import shutil
import socketserver
import sys
import threading
from pathlib import Path
from typing import Optional
from config import BASE_DIR
from coding.sandbox import WorkspaceSandbox
from rag.preprocessor import (
    ALL_SUPPORTED_EXTS,
    extract_plain_text_for_coding,
    recalculate_xlsx,
    xlsx_needs_recalc,
)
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


_AUTO_STAGE_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "your", "our",
    "file", "files", "tab", "tabs", "sheet", "sheets", "page", "pages", "site",
    "website", "webpage", "html", "pdf", "docx", "xlsx", "pptx", "csv", "txt",
    "make", "create", "build", "update", "edit", "fill", "check", "verify",
    "github", "repo", "repository", "project", "folder", "workspace", "copy",
    "using", "based", "about", "data", "excel", "workbook", "document", "documents",
})


def _load_disabled_knowledge(knowledge_dir: Path, rag_engine=None) -> set[str]:
    if rag_engine is not None and hasattr(rag_engine, "get_disabled_set"):
        try:
            return set(rag_engine.get_disabled_set())
        except Exception:
            pass
    dp = knowledge_dir / ".rag_disabled.json"
    if dp.exists():
        try:
            raw = json.loads(dp.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return {str(x) for x in raw}
        except Exception:
            pass
    return set()


def _sig_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(tok) >= 3 and tok not in _AUTO_STAGE_STOPWORDS
    }


def _match_enabled_knowledge_files(
    knowledge_dir: Path,
    source_files: str,
    context_text: str,
    disabled_set: set[str],
) -> list[Path]:
    """
    Resolves enabled reference documents from `knowledge/` for read-only staging into a coding
    project's `sources/` subfolder. Honors `.rag_disabled.json` strictly.
    """
    kb = Path(knowledge_dir).resolve()
    if not kb.exists():
        return []
    enabled: list[Path] = []
    for p in sorted(kb.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in ALL_SUPPORTED_EXTS:
            continue
        rel = p.relative_to(kb)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if str(rel) in disabled_set:
            continue
        enabled.append(p)
    if not enabled:
        return []

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", Path(s).stem.lower())

    norm_map = {_norm(p.name): p for p in enabled}
    chosen: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path):
        if p not in seen:
            seen.add(p)
            chosen.append(p)

    # 1. Explicit comma/semicolon-separated source_files hints (fuzzy-matched)
    explicit_items = [x.strip() for x in re.split(r"[,;]+", source_files or "") if x.strip()]
    for raw in explicit_items:
        raw_low = raw.lower()
        exact = next((p for p in enabled if p.name.lower() == raw_low or str(p.relative_to(kb)).lower() == raw_low), None)
        if exact:
            _add(exact)
            continue
        qn = _norm(raw)
        if qn in norm_map:
            _add(norm_map[qn])
            continue
        sub = [p for kn, p in norm_map.items() if qn and (qn in kn or kn in qn)]
        if sub:
            for p in sub:
                _add(p)
            continue
        if qn:
            close = difflib.get_close_matches(qn, list(norm_map.keys()), n=1, cutoff=0.45)
            if close:
                _add(norm_map[close[0]])

    # 2. Conservative auto-matching from task_name + instructions when no explicit files were matched
    if not chosen and context_text.strip():
        ctx_low = context_text.lower()
        ctx_norm = re.sub(r"[^a-z0-9]+", "", ctx_low)
        ctx_toks = _sig_tokens(context_text)
        for p in enabled:
            p_norm = _norm(p.name)
            if p.name.lower() in ctx_low or (len(p_norm) >= 6 and p_norm in ctx_norm):
                _add(p)
                continue
            file_toks = _sig_tokens(p.stem)
            overlap = file_toks & ctx_toks
            if len(overlap) >= 2 or (len(file_toks) == 1 and len(overlap) == 1 and len(next(iter(overlap))) >= 5):
                _add(p)

    return chosen[:8]


def _ensure_project_gitignore(project_dir: Path) -> None:
    """Ensures staged knowledge sources and temp LibreOffice profiles are never committed/pushed to GitHub."""
    gi = project_dir / ".gitignore"
    required = ["sources/", ".lo_prof*/"]
    existing = gi.read_text(encoding="utf-8", errors="ignore").splitlines() if gi.exists() else []
    missing = [line for line in required if line not in existing]
    if missing:
        new_lines = existing + ([""] if existing and existing[-1].strip() else []) + ["# Read-only staged reference docs & temp caches"] + missing
        gi.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def stage_knowledge_sources(
    project_dir: Path,
    knowledge_dir: Path,
    source_files: str = "",
    task_name: str = "",
    instructions: str = "",
    rag_engine=None,
) -> list[str]:
    """
    Stages read-only copies of matched enabled knowledge/ documents into `workspace/<slug>/sources/`
    (plus `.extracted.txt` sidecars for PDF/DOCX and `.eval.xlsx` for formula workbooks).
    Never modifies any file in `knowledge/`.
    """
    disabled = _load_disabled_knowledge(knowledge_dir, rag_engine=rag_engine)
    matched = _match_enabled_knowledge_files(
        knowledge_dir,
        source_files=source_files,
        context_text=f"{task_name} {instructions}",
        disabled_set=disabled,
    )
    if not matched:
        return []

    src_dir = project_dir / "sources"
    src_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(knowledge_dir) / ".cache"
    staged_rel: list[str] = []

    for orig in matched:
        dst = src_dir / orig.name
        shutil.copy2(orig, dst)
        staged_rel.append(f"sources/{dst.name}")
        ext = orig.suffix.lower()
        if ext in (".pdf", ".docx"):
            txt = extract_plain_text_for_coding(orig)
            if txt:
                txt_dst = src_dir / f"{orig.stem}.extracted.txt"
                txt_dst.write_text(txt, encoding="utf-8")
                staged_rel.append(f"sources/{txt_dst.name}")
        elif ext == ".xlsx" and xlsx_needs_recalc(orig):
            eval_p = recalculate_xlsx(orig, cache_dir)
            if eval_p != orig and eval_p.is_file():
                eval_dst = src_dir / f"{orig.stem}.eval.xlsx"
                shutil.copy2(eval_p, eval_dst)
                staged_rel.append(f"sources/{eval_dst.name}")

    _ensure_project_gitignore(project_dir)
    return staged_rel


@register_tool(
    group="coding",
    slow=True,
    ack_phrase="On it, starting the coding task in the background.",
    filler_category="coding",
    confirm=True,
    confirm_label="start a coding task",
)
def start_coding_task(
    ctx: ToolContext,
    task_name: str,
    instructions: str,
    source_files: str = "",
) -> str:
    """
    Starts a background coding job inside the sandboxed local workspace/ folder using the
    configured CodingBackend (default agy CLI with Gemini 4 Hydrogen on Pro quota, with Gemini API fallback).
    ALWAYS use this whenever the user asks to create, build, update, or redesign ANY website,
    webpage, GitHub Pages project, spreadsheet editing/completion task, or code project inside workspace/ —
    never write raw HTML or code yourself.
    When building a website, report, or modified spreadsheet based on documents in knowledge/, list the
    relevant filenames in source_files so read-only copies (plus extracted text) are staged into workspace/<project>/sources/
    while keeping knowledge/ untouched.
    When an index.html is generated, a local preview URL on http://localhost:8080/<project>/index.html is served automatically.
    task_name: Short name for the project (used as subfolder under workspace/).
    instructions: Complete specification of what to build, edit, test, and verify.
    source_files: Optional comma-separated filenames from knowledge/ to stage read-only into sources/ (fuzzy-matched).
    """
    workspace_root = BASE_DIR / "workspace"
    knowledge_dir = BASE_DIR / "knowledge"
    backend = ctx.coding_backend
    if backend is None:
        from coding.backend import create_coding_backend
        backend = create_coding_backend(workspace_root, ctx.settings_mgr, ctx.token_tracker)

    def _run(task):
        slug = re.sub(r"[^a-z0-9]+", "_", task_name.lower()).strip("_")[:40] or "project"
        project_dir = workspace_root / slug
        project_dir.mkdir(parents=True, exist_ok=True)

        staged = stage_knowledge_sources(
            project_dir=project_dir,
            knowledge_dir=knowledge_dir,
            source_files=source_files,
            task_name=task_name,
            instructions=instructions,
            rag_engine=ctx.rag_engine,
        )
        effective_instructions = instructions
        if staged:
            staged_list = "\n".join(f"- {rel}" for rel in staged)
            py_exe = str(Path(sys.executable).resolve())
            effective_instructions = (
                f"{instructions}\n\n"
                "[Staged Read-Only Reference Files in ./sources/]\n"
                f"{staged_list}\n"
                "Rules for staged sources:\n"
                f"- Read these files directly (use `.extracted.txt` for fast verbatim PDF/DOCX text, and `.xlsx` / `.eval.xlsx` via `{py_exe}` with openpyxl/pandas) so every fact, table, code, and number is 100% accurate.\n"
                "- NEVER modify files inside `sources/`. If asked to edit, fill, or fix a spreadsheet or document, ALWAYS save the completed working copy at the root of this project folder (e.g. `./<filename>.xlsx`) — do NOT leave the project root empty.\n"
                "- After writing or updating an `.xlsx` file with formulas, recalculate and verify cached values using headless LibreOffice (`libreoffice -env:UserInstallation=file://$PWD/.lo_prof --headless --norestore --convert-to xlsx --outdir . <file.xlsx>`) or Python verification, and remove `.lo_prof` when done."
            )

        res = backend.run_task(
            task_name=task_name,
            instructions=effective_instructions,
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
            elif res.ok:
                # Highlight generated spreadsheet/document deliverables saved at project root
                deliverables = [
                    p.name
                    for p in sorted(proj.iterdir())
                    if p.is_file() and p.suffix.lower() in (".xlsx", ".csv", ".pdf", ".docx", ".md")
                ]
                if deliverables and all(d not in summary for d in deliverables):
                    summary = f"{summary.rstrip('.')} Saved output in workspace/{proj.name}/ ({', '.join(deliverables[:4])})."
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
