#!/usr/bin/env python3
"""
RAG & Tabular Analysis Self-Registering Tools for Berry Good Listener w/ RAG (ME4):
- search_documents : Separate File Search call on cheapest adequate model + spoken & GUI citations
                     + explicit instruction to fall back to web_search when unsupported.
- analyze_table    : Read-only sandboxed local pandas execution over CSV/XLSX files in
                     knowledge/ or workspace/ for exact sums, filters, stats, and joins.
"""

from __future__ import annotations

import difflib
import os
import re
from pathlib import Path
from typing import Optional

from rag.preprocessor import recalculate_xlsx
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
    answer_concise = " ".join((res.answer or "").split())[:800]
    return f"[From Reference Documents]{cite_suffix}: {answer_concise}"


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", Path(s).stem.lower())


def _resolve_table_path(filename: str, roots: list[Path]) -> Path:
    """
    Strictly resolves a CSV/XLSX path inside allowed read-only roots (no traversal).
    Supports exact relative paths, case-insensitive basenames, and fuzzy matching for voice STT.
    """
    raw = (filename or "").strip()
    if not raw or ".." in Path(raw).parts or Path(raw).is_absolute():
        raise PermissionError("Invalid filename: relative filename inside knowledge/ or workspace/ required.")

    # Support explicit leading 'workspace/' or 'knowledge/' prefix by prioritizing that root
    ordered_roots = list(roots)
    low_raw = raw.lower()
    if low_raw.startswith("workspace/"):
        raw = raw[len("workspace/") :]
        ordered_roots = sorted(roots, key=lambda r: 0 if r.name == "workspace" else 1)
    elif low_raw.startswith("knowledge/"):
        raw = raw[len("knowledge/") :]
        ordered_roots = sorted(roots, key=lambda r: 0 if r.name == "knowledge" else 1)

    table_exts = {".csv", ".xlsx", ".xls"}
    candidates: list[Path] = []
    for root in ordered_roots:
        r_res = root.resolve()
        if not r_res.exists():
            continue
        # 1. Direct relative path check
        cand = (r_res / raw).resolve()
        try:
            cand.relative_to(r_res)
            if cand.is_file():
                return cand
        except ValueError:
            pass
        for hit in sorted(r_res.rglob("*")):
            if not hit.is_file() or hit.suffix.lower() not in table_exts:
                continue
            try:
                rel = hit.relative_to(r_res)
            except ValueError:
                continue
            if any(part.startswith(".") for part in rel.parts):
                continue
            # Skip read-only staged sources/ inside workspace projects unless explicitly requested
            if root.name == "workspace" and "sources" in rel.parts and "sources/" not in low_raw:
                continue
            h_res = hit.resolve()
            try:
                h_res.relative_to(r_res)
                candidates.append(h_res)
            except ValueError:
                continue

    if not candidates:
        raise FileNotFoundError(f"Table file '{filename}' not found in knowledge/ or workspace/.")

    # 2. Exact case-insensitive basename match
    raw_base = Path(raw).name.lower()
    for c in candidates:
        if c.name.lower() == raw_base:
            return c

    # 3. Normalized alphanumeric stem match (handles spaces/underscores/omitted extension)
    q_norm = _norm_token(raw)
    norm_map = {_norm_token(c.name): c for c in candidates}
    if q_norm and q_norm in norm_map:
        return norm_map[q_norm]
    if q_norm:
        for kn, path_c in norm_map.items():
            if q_norm in kn or kn in q_norm:
                return path_c

    # 4. difflib fuzzy match for voice STT typos
    if q_norm:
        matches = difflib.get_close_matches(q_norm, list(norm_map.keys()), n=1, cutoff=0.45)
        if matches:
            return norm_map[matches[0]]

    avail = ", ".join(c.name for c in candidates[:8])
    raise FileNotFoundError(f"Table file '{filename}' not found. Available tables: {avail}")


def _resolve_sheet_name(sheet_names: list[str], requested: str) -> Optional[str]:
    req = (requested or "").strip()
    if not req:
        return sheet_names[0] if sheet_names else None
    if req in sheet_names:
        return req
    low = req.lower()
    for s in sheet_names:
        if s.lower() == low:
            return s
    req_norm = re.sub(r"[^a-z0-9]+", "", low)
    norm_map = {re.sub(r"[^a-z0-9]+", "", s.lower()): s for s in sheet_names}
    if req_norm in norm_map:
        return norm_map[req_norm]
    for kn, orig in norm_map.items():
        if req_norm and (req_norm in kn or kn in req_norm):
            return orig
    matches = difflib.get_close_matches(req_norm, list(norm_map.keys()), n=1, cutoff=0.55)
    return norm_map[matches[0]] if matches else None


def _read_excel_smart(path: Path, sheet_name: str):
    """
    Reads an Excel sheet while auto-detecting title/banner rows above the real header row
    and annotating each row with its exact 1-based Excel row number in `_row_num`.
    """
    import pandas as pd

    raw_df = pd.read_excel(path, sheet_name=sheet_name, header=None)
    if raw_df.empty:
        raw_df["_row_num"] = []
        return raw_df

    # Scan top 6 rows to locate the best header row (handles sheets with title banners on rows 1-3)
    best_hdr = 0
    best_score = -1
    for r_idx in range(min(6, len(raw_df))):
        vals = [v for v in raw_df.iloc[r_idx].tolist() if pd.notna(v) and str(v).strip() != ""]
        str_vals = [v for v in vals if isinstance(v, str)]
        if len(vals) >= 2 and len(str_vals) >= max(2, int(len(vals) * 0.7)):
            score = len(vals) * 2 + (2 if r_idx == 0 else 0)
            if score > best_score:
                best_score = score
                best_hdr = r_idx

    # For 2-column key-value sheets (e.g., Store Info / Dashboard) where row 0 is a title banner
    # and subsequent rows are key-value pairs (only 2 cols), keep col names clean.
    if best_score < 0:
        header_vals = [f"Col{i + 1}" for i in range(raw_df.shape[1])]
        df = raw_df.copy()
        df.columns = header_vals
        df["_row_num"] = range(1, len(df) + 1)
        return df.dropna(how="all", subset=header_vals).reset_index(drop=True)

    raw_hdr = raw_df.iloc[best_hdr].tolist()
    seen: dict[str, int] = {}
    cols: list[str] = []
    for ci, v in enumerate(raw_hdr):
        base = str(v).strip() if (pd.notna(v) and str(v).strip()) else f"Col{ci + 1}"
        if base in seen:
            seen[base] += 1
            cols.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 1
            cols.append(base)

    data = raw_df.iloc[best_hdr + 1 :].copy()
    data.columns = cols
    data["_row_num"] = range(best_hdr + 2, best_hdr + 2 + len(data))
    data = data.dropna(how="all", subset=cols).reset_index(drop=True)
    return data


def _to_numeric_clean(series):
    import pandas as pd

    num = pd.to_numeric(series, errors="coerce")
    if num.notna().any():
        return num.dropna()
    cleaned = series.astype(str).str.replace(r"[₱$,%\s,]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce").dropna()


def _resolve_column(df_cols: list[str], requested: str) -> Optional[str]:
    req = (requested or "").strip()
    if not req:
        return None
    if req in df_cols:
        return req
    low = req.lower()
    for c in df_cols:
        if c.lower() == low:
            return c
    req_norm = re.sub(r"[^a-z0-9]+", "", low)
    norm_map = {re.sub(r"[^a-z0-9]+", "", c.lower()): c for c in df_cols}
    if req_norm in norm_map:
        return norm_map[req_norm]
    matches = difflib.get_close_matches(req_norm, list(norm_map.keys()), n=1, cutoff=0.6)
    return norm_map[matches[0]] if matches else None


def _load_table_df(path: Path, sheet_name: str, cache_dir: Path):
    import pandas as pd

    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(path).copy()
        df["_row_num"] = range(2, len(df) + 2)
        return df, "CSV", ["CSV"]

    eval_path = recalculate_xlsx(path, cache_dir) if ext == ".xlsx" else path
    xl = pd.ExcelFile(eval_path)
    sheets = list(xl.sheet_names)
    resolved_sheet = _resolve_sheet_name(sheets, sheet_name)
    if resolved_sheet is None:
        raise ValueError(f"Sheet '{sheet_name}' not found in {path.name}. Available sheets: {sheets}")
    df = _read_excel_smart(eval_path, resolved_sheet)
    return df, resolved_sheet, sheets


def _publish_table_citation(ctx: ToolContext, path: Path, sheet: str, row_cite: str, snippet: str) -> None:
    """Publishes a clickable/visible Source citation card in the Chat UI for CSV/XLSX table lookups."""
    if ctx is None or ctx.ipc is None:
        return
    try:
        loc_lbl = f"sheet '{sheet}', {row_cite}" if sheet and sheet != "CSV" else row_cite
        ctx.ipc.publish_event(
            "citations",
            {
                "citations": [
                    {
                        "source": path.name,
                        "page": loc_lbl,
                        "snippet": " ".join(str(snippet or "").split())[:200],
                    }
                ]
            },
        )
    except Exception:
        pass


def _inspect_sheet_formulas(path: Path, sheet_name: str, cache_dir: Path) -> str:
    """Lists Excel formula cells alongside their row labels and recalculated values."""
    import openpyxl

    eval_path = recalculate_xlsx(path, cache_dir)
    wb_f = openpyxl.load_workbook(path, data_only=False, read_only=True)
    wb_v = openpyxl.load_workbook(eval_path, data_only=True, read_only=True)
    try:
        resolved = _resolve_sheet_name(list(wb_f.sheetnames), sheet_name)
        if not resolved:
            return f"Sheet '{sheet_name}' not found in {path.name}. Available sheets: {wb_f.sheetnames}"
        ws_f = wb_f[resolved]
        ws_v = wb_v[resolved]
        entries: list[str] = []
        for r_idx, (rf, rv) in enumerate(
            zip(ws_f.iter_rows(values_only=True), ws_v.iter_rows(values_only=True)), start=1
        ):
            row_label = str(rf[0]).strip() if (rf and rf[0] is not None and str(rf[0]).strip()) else f"Row{r_idx}"
            for c_idx, (vf, vv) in enumerate(zip(rf, rv), start=1):
                if isinstance(vf, str) and vf.startswith("="):
                    col_l = openpyxl.utils.get_column_letter(c_idx)
                    val_s = f"{vv:.4f}".rstrip("0").rstrip(".") if isinstance(vv, float) else str(vv)
                    entries.append(f"{col_l}{r_idx} ({row_label}): {vf} => {val_s}")
                    if len(entries) >= 35:
                        break
            if len(entries) >= 35:
                break
        if not entries:
            return f"[Table: {path.name}, sheet='{resolved}'] No formula cells found on this sheet."
        return f"[Table: {path.name}, sheet='{resolved}'] Formulas ({len(entries)} shown): " + "; ".join(entries)
    finally:
        wb_f.close()
        wb_v.close()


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
    join_sheet_name: str = "",
    join_how: str = "inner",
) -> str:
    """
    Runs read-only local pandas/openpyxl analysis on a CSV or XLSX spreadsheet inside knowledge/ or workspace/
    for exact numeric calculations, searches, rankings, filters, formula audits, groupby, and cross-workbook joins
    with file, sheet, and row citations (automatically recalculating uncached Excel formulas).
    Use whenever exact spreadsheet math, filtering, sorting, formula checking, or multi-sheet inspection is needed.
    filename: CSV or XLSX filename in knowledge/ or workspace/ (fuzzy-matched; may prefix with workspace/ or subfolder).
    operation: One of 'sheets', 'summary', 'formulas', 'sum', 'mean', 'median', 'min', 'max', 'count', 'filter', 'search', 'top_n', 'bottom_n', 'groupby_sum', 'groupby_mean', 'groupby_count', 'value_counts', 'join'.
    column: Target column name for math, sorting, search, groupby, or value_counts.
    filter_expr: Optional safe pandas query filter (e.g. "Category == 'Beverages'") or search text when operation='search'.
    group_by: Optional column name to group by.
    sheet_name: Optional Excel sheet name (case-insensitive / fuzzy matched; defaults to first sheet).
    join_filename: Optional second CSV/XLSX file for 'join' operation.
    join_on: Join key column name when operation='join'.
    join_sheet_name: Optional Excel sheet name for join_filename.
    join_how: Join type when operation='join': 'inner', 'left', or 'outer' (default 'inner').
    """
    import pandas as pd
    from config import BASE_DIR

    roots = [BASE_DIR / "knowledge", BASE_DIR / "workspace"]
    cache_dir = BASE_DIR / "knowledge" / ".cache"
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

    op = (operation or "summary").lower().strip()

    if op == "sheets":
        if ext == ".csv":
            df = pd.read_csv(path)
            res_s = f"[Table: {path.name}] Single CSV table ({len(df)} rows x {len(df.columns)} cols). Columns: {list(df.columns)}"
            _publish_table_citation(ctx, path, "CSV", f"{len(df)} rows", res_s)
            return res_s
        eval_path = recalculate_xlsx(path, cache_dir) if ext == ".xlsx" else path
        xl = pd.ExcelFile(eval_path)
        info = []
        for s in xl.sheet_names:
            try:
                sdf = pd.read_excel(eval_path, sheet_name=s, header=None).dropna(how="all")
                info.append(f"{s} ({len(sdf)}r x {sdf.shape[1]}c)")
            except Exception:
                info.append(s)
        res_s = f"[Table: {path.name}] Sheets ({len(info)}): " + "; ".join(info)
        _publish_table_citation(ctx, path, "all sheets", f"{len(info)} sheets", "; ".join(info[:6]))
        return res_s

    if op == "formulas":
        if ext != ".xlsx":
            return f"Formula inspection is only supported for .xlsx files (got '{ext}')."
        res_s = _inspect_sheet_formulas(path, sheet_name, cache_dir)
        _publish_table_citation(ctx, path, sheet_name or "first sheet", "formulas", res_s)
        return res_s[:820]

    try:
        df, used_sheet, all_sheets = _load_table_df(path, sheet_name, cache_dir)
    except Exception as exc:
        return f"Table error: {exc}"

    if join_filename and op == "join":
        try:
            path2 = _resolve_table_path(join_filename, roots)
            df2, used_sheet2, _ = _load_table_df(path2, join_sheet_name, cache_dir)
        except Exception as exc:
            return f"Table join error: {exc}"
        key1 = _resolve_column([c for c in df.columns if c != "_row_num"], join_on)
        key2 = _resolve_column([c for c in df2.columns if c != "_row_num"], join_on)
        if not key1 or not key2:
            return f"Join key '{join_on}' not found in both tables ({path.name}:{used_sheet} vs {path2.name}:{used_sheet2})."
        if key1 != key2:
            df2 = df2.rename(columns={key2: key1})
        how_clean = join_how.lower().strip() if join_how and join_how.lower().strip() in ("inner", "left", "outer") else "inner"
        df = df.merge(df2.drop(columns=["_row_num"], errors="ignore"), on=key1, how=how_clean, suffixes=("_left", "_right"))

    data_cols = [c for c in df.columns if c != "_row_num"]

    if op == "search":
        term = (filter_expr or "").strip()
        if not term:
            return f"[Table: {path.name}, sheet='{used_sheet}'] Provide search text in filter_expr."
        target_col = _resolve_column(data_cols, column) if column.strip() else None
        if target_col:
            mask = df[target_col].astype(str).str.contains(term, case=False, na=False, regex=False)
        else:
            mask = df[data_cols].astype(str).apply(
                lambda col_s: col_s.str.contains(term, case=False, na=False, regex=False)
            ).any(axis=1)
        df = df[mask]
    elif filter_expr.strip():
        # Block dunder / code injection in pandas query expression
        bad_tokens = ("__", "import", "exec", "eval", "os.", "sys.", "@", "open(")
        if any(b in filter_expr for b in bad_tokens):
            return "Blocked unsafe filter_expr."
        try:
            df = df.query(filter_expr, engine="python")
        except Exception as exc:
            return f"Invalid filter_expr '{filter_expr}': {exc}"

    rows_used = df["_row_num"].tolist() if "_row_num" in df.columns else []
    row_cite = (
        f"rows {rows_used[0]}-{rows_used[-1]} ({len(rows_used)} rows)"
        if rows_used
        else "0 matching rows"
    )
    source_cite = f"[Table: {path.name}, sheet='{used_sheet}', {row_cite}]"

    # Warn if caller omitted sheet_name and landed on a small cover/metadata sheet in a multi-sheet workbook
    meta_hint = ""
    if (not sheet_name.strip()) and len(all_sheets) > 1 and len(df) <= 30 and len(data_cols) <= 4:
        other_sheets = [s for s in all_sheets if s != used_sheet]
        meta_hint = f" (Note: defaulted to first sheet '{used_sheet}'; other sheets: {other_sheets}.)"

    def _finish(text: str) -> str:
        _publish_table_citation(ctx, path, used_sheet, row_cite, text.replace(source_cite, "").strip())
        return text[:820]

    if op == "summary":
        sheets_note = f" Available sheets: {all_sheets}." if (len(all_sheets) > 1 and not sheet_name.strip()) else ""
        # For compact sheets (Dashboard, Store Info, KPI, small tables), return ALL rows cleanly
        # with compact float formatting and inline Excel formulas (when present) so late rows never clip.
        if len(df) <= 25 and len(data_cols) <= 4:
            row_formulas: dict[int, str] = {}
            if ext == ".xlsx":
                try:
                    import openpyxl

                    wb_f = openpyxl.load_workbook(path, data_only=False, read_only=True)
                    try:
                        if used_sheet in wb_f.sheetnames:
                            ws_f = wb_f[used_sheet]
                            for r_i, rf in enumerate(ws_f.iter_rows(values_only=True), start=1):
                                if r_i > 35:
                                    break
                                f_list = [
                                    str(v)
                                    for v in rf[:4]
                                    if isinstance(v, str) and v.startswith("=")
                                ]
                                if f_list:
                                    row_formulas[r_i] = f_list[0][:36]
                    finally:
                        wb_f.close()
                except Exception:
                    pass

            def _fmt_v(v) -> str:
                if isinstance(v, float):
                    if abs(v - round(v)) < 1e-9 and abs(v) < 1e12:
                        return str(int(round(v)))
                    return f"{v:.4f}".rstrip("0").rstrip(".")
                return " ".join(str(v).split())[:72]

            kv_lines = []
            for _, row in df.iterrows():
                r_num = int(row["_row_num"]) if "_row_num" in df.columns else 0
                vals = [_fmt_v(row[c]) for c in data_cols if pd.notna(row[c]) and str(row[c]).strip() != ""]
                f_tag = f" [{row_formulas[r_num]}]" if r_num in row_formulas else ""
                if len(vals) >= 2:
                    kv_lines.append(f"{vals[0]}={vals[1]}{f_tag}")
                elif vals:
                    kv_lines.append(f"{vals[0][:60]}{f_tag}")
            return _finish(f"{source_cite}{sheets_note} " + " | ".join(kv_lines))
        preview = df[data_cols[:8]].head(3).to_dict(orient="records")
        return _finish(f"{source_cite}{sheets_note} Columns ({len(data_cols)}): {data_cols[:16]}. Rows: {len(df)}. Preview: {preview}")
    if op == "count":
        return _finish(f"{source_cite} Count = {len(df)}.{meta_hint}")
    if op in ("filter", "search"):
        preview = df[data_cols[:8]].head(5).to_dict(orient="records")
        return _finish(f"{source_cite} Matched {len(df)} rows. Top rows: {preview}")
    if op in ("sum", "mean", "median", "min", "max"):
        col = _resolve_column(data_cols, column)
        if not col:
            return f"{source_cite} Column '{column}' not found. Available: {data_cols[:20]}{meta_hint}"
        series = _to_numeric_clean(df[col])
        if series.empty:
            return f"{source_cite} Column '{col}' has no numeric values."
        val = getattr(series, op)()
        val_str = f"{val:.4f}" if isinstance(val, float) else f"{val}"
        return _finish(f"{source_cite} {op}({col}) = {val_str}")
    if op in ("top_n", "bottom_n"):
        col = _resolve_column(data_cols, column)
        if not col:
            return f"{source_cite} Column '{column}' not found. Available: {data_cols[:20]}{meta_hint}"
        tmp = df.copy()
        tmp["_sort_val"] = pd.to_numeric(tmp[col], errors="coerce")
        tmp = tmp.dropna(subset=["_sort_val"]).sort_values("_sort_val", ascending=(op == "bottom_n"))
        keep_cols = []
        for c in data_cols[:4]:
            if c not in keep_cols:
                keep_cols.append(c)
        if col not in keep_cols:
            keep_cols.append(col)
        top_rows = tmp[keep_cols].head(5).to_dict(orient="records")
        return _finish(f"{source_cite} {op} by '{col}': {top_rows}")
    if op == "value_counts":
        col = _resolve_column(data_cols, column or group_by)
        if not col:
            return f"{source_cite} Need valid column from {data_cols[:20]}.{meta_hint}"
        vc = df[col].astype(str).value_counts().head(15).to_dict()
        return _finish(f"{source_cite} value_counts({col}): {vc}")
    if op in ("groupby_sum", "groupby_mean", "groupby_count"):
        gb_col = _resolve_column(data_cols, group_by)
        val_col = _resolve_column(data_cols, column) if op != "groupby_count" else None
        if not gb_col or (op != "groupby_count" and not val_col):
            return f"{source_cite} Need valid group_by and column from {data_cols[:20]}.{meta_hint}"
        if op == "groupby_count":
            grouped = df.groupby(gb_col).size().to_dict()
            return _finish(f"{source_cite} count by {gb_col}: {grouped}")
        agg = "sum" if op == "groupby_sum" else "mean"
        tmp = df.copy()
        tmp[val_col] = pd.to_numeric(tmp[val_col], errors="coerce")
        grouped = tmp.groupby(gb_col)[val_col].agg(agg).round(4).to_dict()
        return _finish(f"{source_cite} {agg}({val_col}) by {gb_col}: {grouped}")
    if op == "join":
        preview = df[data_cols[:8]].head(5).to_dict(orient="records")
        return _finish(f"{source_cite} Joined with {join_filename} on '{join_on}' ({join_how}): {len(df)} rows. Top: {preview}")

    return f"{source_cite} Unsupported operation '{operation}'."
