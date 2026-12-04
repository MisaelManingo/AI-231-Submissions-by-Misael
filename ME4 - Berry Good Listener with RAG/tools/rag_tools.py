#!/usr/bin/env python3
"""
RAG & Tabular Analysis Self-Registering Tools for Berry Good Listener w/ RAG (ME4):
- search_documents : Separate File Search call on cheapest adequate model + spoken & GUI citations
                     + explicit instruction to fall back to web_search when unsupported.
- analyze_table    : Read-only sandboxed local pandas execution over CSV/XLSX files in
                     knowledge/ or workspace/ for exact sums, filters, stats, and joins.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from tools.registry import ToolContext, register_tool


@register_tool(group="rag")
def list_documents(ctx: ToolContext) -> str:
    """
    Lists all reference documents currently in the knowledge/ folder and whether they are indexed
    in Gemini File Search. Call this whenever the user asks what files, PDFs, slides, or notes
    are available in the knowledge base.
    """
    if ctx.rag_engine is None:
        return "Document knowledge base is not initialized."
    files = ctx.rag_engine.list_indexed_files()
    if not files:
        return "The knowledge/ folder currently has no supported documents."
    lines = []
    enabled_count = 0
    for f in files:
        en = f.get("enabled", True)
        if en:
            enabled_count += 1
        idx_lbl = "indexed" if f["indexed"] else "not indexed"
        en_lbl = "enabled" if en else "DISABLED"
        lines.append(f"{f['filename']} ({f['size_kb']} KB, {idx_lbl}, {en_lbl})")
    return (
        f"Knowledge base documents ({len(files)} total, {enabled_count} enabled for RAG): "
        + "; ".join(lines)
        + "."
    )


@register_tool(
    group="rag",
    slow=True,
    ack_phrase="Let me check the documents.",
    filler_category="rag",
)
def search_documents(ctx: ToolContext, query: str, source_filter: str = "") -> str:
    """
    Searches or summarizes the user's indexed reference documents in the knowledge/ folder
    (PDF, DOCX, PPTX, MD, TXT, CSV, XLSX, extracted images) via Gemini File Search and returns
    a grounded answer with file and page/slide citations.
    Use whenever the user asks to summarize, explain, or look up anything from their PDFs,
    notes, lectures, papers, or knowledge folder — leave source_filter empty unless narrowing
    to one specific file.
    query: Question or summary request to answer from the reference documents.
    source_filter: Optional filename hint (fuzzy-matched automatically; leave empty to search all).
    """
    if ctx.rag_engine is None:
        return "Document search is not available right now."

    s = ctx.settings_mgr.current if ctx.settings_mgr else None
    model = s.rag_model if s else "gemini-3.8-flash"
    effort = s.effort_level if s else "MEDIUM"

    res = ctx.rag_engine.query(query, model=model, effort=effort, source_filter=source_filter)
    if not res.found:
        return (
            "NOT FOUND IN DOCUMENTS: Your local reference documents do not contain supporting evidence for this. "
            "Tell the user clearly that the documents did not cover it, then call web_search to look it up on the web "
            "and clearly state that the answer came from the web."
        )

    if ctx.ipc is not None and res.citations:
        ctx.ipc.publish_event("citations", {"citations": res.citations})

    cite_spoken = res.format_spoken_citations()
    cite_suffix = f" ({cite_spoken})" if cite_spoken else ""
    answer_concise = " ".join((res.answer or "").split())[:620]
    return f"[From Reference Documents]{cite_suffix}: {answer_concise}"


def _resolve_table_path(filename: str, roots: list[Path]) -> Path:
    """Strictly resolves a CSV/XLSX path inside allowed read-only roots (no traversal)."""
    raw = (filename or "").strip()
    if not raw or ".." in Path(raw).parts or Path(raw).is_absolute():
        raise PermissionError("Invalid filename: relative filename inside knowledge/ or workspace/ required.")
    for root in roots:
        r_res = root.resolve()
        # Check direct relative path or basename match inside root
        cand = (r_res / raw).resolve()
        try:
            cand.relative_to(r_res)
            if cand.is_file():
                return cand
        except ValueError:
            pass
        for hit in r_res.rglob(Path(raw).name):
            h_res = hit.resolve()
            try:
                h_res.relative_to(r_res)
                if h_res.is_file():
                    return h_res
            except ValueError:
                continue
    raise FileNotFoundError(f"Table file '{filename}' not found in knowledge/ or workspace/.")


@register_tool(group="rag")
def analyze_table(
    ctx: ToolContext,
    filename: str,
    operation: str = "summary",
    column: str = "",
    filter_expr: str = "",
    group_by: str = "",
    sheet_name: str = "",
    join_filename: str = "",
    join_on: str = "",
) -> str:
    """
    Runs read-only local pandas analysis on a CSV or XLSX spreadsheet inside knowledge/ or workspace/
    for exact numeric calculations (sums, averages, filters, groupby, joins) with file, sheet, and row citations.
    Use ONLY when exact table math or filtering is needed.
    filename: CSV or XLSX filename in knowledge/ or workspace/.
    operation: One of 'summary', 'sum', 'mean', 'min', 'max', 'count', 'filter', 'groupby_sum', 'groupby_mean', 'join'.
    column: Numeric column name for sum/mean/min/max/groupby.
    filter_expr: Optional safe pandas query filter (e.g., "Region == 'NCR' and Sales > 100").
    group_by: Optional column name to group by.
    sheet_name: Optional Excel sheet name (defaults to first sheet).
    join_filename: Optional second CSV/XLSX file for 'join' operation.
    join_on: Join key column name when operation='join'.
    """
    import pandas as pd
    from config import BASE_DIR

    roots = [BASE_DIR / "knowledge", BASE_DIR / "workspace"]
    try:
        path = _resolve_table_path(filename, roots)
    except Exception as exc:
        return f"Table error: {exc}"

    # Honor per-document disabled toggle when the table is inside knowledge/
    kb_root = (BASE_DIR / "knowledge").resolve()
    try:
        rel_kb = str(path.resolve().relative_to(kb_root))
        if ctx.rag_engine is not None and rel_kb in ctx.rag_engine.get_disabled_set():
            return f"Table '{path.name}' is currently disabled in the Knowledge tab. Enable its checkbox to query it."
    except ValueError:
        pass

    ext = path.suffix.lower()
    if ext not in (".csv", ".xlsx", ".xls"):
        return f"Unsupported table format '{ext}'. Only .csv and .xlsx are supported."

    used_sheet = "CSV"
    if ext == ".csv":
        df = pd.read_csv(path)
    else:
        xl = pd.ExcelFile(path)
        used_sheet = sheet_name if (sheet_name and sheet_name in xl.sheet_names) else xl.sheet_names[0]
        df = pd.read_excel(path, sheet_name=used_sheet)

    # Track original 1-based spreadsheet row numbers (header = row 1, first data row = row 2)
    df = df.copy()
    df["_row_num"] = range(2, len(df) + 2)

    if join_filename and operation.lower() == "join":
        path2 = _resolve_table_path(join_filename, roots)
        df2 = pd.read_csv(path2) if path2.suffix.lower() == ".csv" else pd.read_excel(path2)
        if not join_on or join_on not in df.columns or join_on not in df2.columns:
            return f"Join key '{join_on}' not found in both tables."
        df = df.merge(df2, on=join_on, how="inner")

    if filter_expr.strip():
        # Block dunder / code injection in pandas query expression
        bad_tokens = ("__", "import", "exec", "eval", "os.", "sys.", "@", "open(")
        if any(b in filter_expr for b in bad_tokens):
            return "Blocked unsafe filter_expr."
        try:
            df = df.query(filter_expr, engine="python")
        except Exception as exc:
            return f"Invalid filter_expr '{filter_expr}': {exc}"

    rows_used = df["_row_num"].tolist()
    row_cite = (
        f"rows {rows_used[0]}-{rows_used[-1]} ({len(rows_used)} rows)"
        if rows_used
        else "0 matching rows"
    )
    source_cite = f"[Table: {path.name}, sheet='{used_sheet}', {row_cite}]"
    op = (operation or "summary").lower().strip()
    data_cols = [c for c in df.columns if c != "_row_num"]

    if op == "summary":
        return f"{source_cite} Columns: {data_cols}. Matching rows: {len(df)}."
    if op == "count":
        return f"{source_cite} Count = {len(df)}."
    if op == "filter":
        preview = df[data_cols].head(5).to_dict(orient="records")
        return f"{source_cite} Matched {len(df)} rows. Top rows: {preview}"[:650]
    if op in ("sum", "mean", "min", "max"):
        if not column or column not in df.columns:
            return f"{source_cite} Column '{column}' not found. Available: {data_cols}"
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        val = getattr(series, op)()
        return f"{source_cite} {op}({column}) = {val:.4f}" if isinstance(val, float) else f"{source_cite} {op}({column}) = {val}"
    if op in ("groupby_sum", "groupby_mean"):
        if not group_by or group_by not in df.columns or not column or column not in df.columns:
            return f"{source_cite} Need valid group_by and column from {data_cols}."
        agg = "sum" if op == "groupby_sum" else "mean"
        grouped = df.groupby(group_by)[column].agg(agg).round(4).to_dict()
        return f"{source_cite} {agg}({column}) by {group_by}: {grouped}"
    if op == "join":
        preview = df[data_cols].head(5).to_dict(orient="records")
        return f"{source_cite} Joined with {join_filename} on '{join_on}': {len(df)} rows. Top: {preview}"[:650]

    return f"{source_cite} Unsupported operation '{operation}'."
