#!/usr/bin/env python3
"""
Document Preprocessor & Safe ZIP Importer for Berry Good Listener w/ RAG (ME4).

Section 12 preprocessing rules:
- Supported types: .pdf, .docx, .pptx, .md, .txt, .csv, .xlsx, optional .png/.jpg/.jpeg.
- Audio/video files are skipped (not supported by Gemini File Search).
- Office files (.docx, .pptx, .xlsx) are converted to PDF via headless LibreOffice
  into a local cache directory so Gemini File Search yields reliable page/slide citations.
- Embedded images in PDFs (PyMuPDF) and PPTX (python-pptx) are extracted as PNG/JPEG
  entries carrying custom_metadata pointing back to the exact source filename & page/slide.
- Safe ZIP extraction blocks path traversal (zip-slip), symlinks, excessive file counts,
  and zip bombs.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


SUPPORTED_TEXT_DOCS = {".pdf", ".md", ".txt", ".csv"}
OFFICE_CONVERT_DOCS = {".docx", ".pptx", ".xlsx"}
SUPPORTED_IMAGES = {".png", ".jpg", ".jpeg"}
UNSUPPORTED_MEDIA = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".mp4", ".mov", ".avi", ".mkv", ".webm"}
ALL_SUPPORTED_EXTS = SUPPORTED_TEXT_DOCS | OFFICE_CONVERT_DOCS | SUPPORTED_IMAGES

MAX_ZIP_FILES = 200
MAX_ZIP_UNCOMPRESSED_BYTES = 250 * 1024 * 1024  # 250 MB
MAX_EXTRACTED_IMAGES_PER_FILE = 6
MAX_IMAGE_EDGE_PX = 1024
MAX_DIAGRAM_EDGE_PX = 1280
IMAGE_JPEG_QUALITY = 82
MAX_XLSX_DIGEST_CHARS = 240_000
MAX_FULL_SHEET_ROWS = 150


def downscale_image_bytes(
    raw_bytes: bytes,
    orig_ext: str = "png",
    *,
    max_dim: int = MAX_IMAGE_EDGE_PX,
    jpeg_quality: int = IMAGE_JPEG_QUALITY,
) -> tuple[bytes, str, str]:
    """
    Downscales an image so its longest edge is <= `max_dim` px and re-encodes as
    compact JPEG (when smaller or resized) to slash Gemini image input token burn.
    Returns (encoded_bytes, ext, mime_type).
    """
    ext = (orig_ext or "png").lower().lstrip(".")
    mime = "image/png" if ext == "png" else "image/jpeg"
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
            resized = max(w, h) > max_dim
            if resized:
                im = im.copy()
                im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            # Re-encode as RGB JPEG (compositing alpha onto white background) for compact upload
            if im.mode in ("RGBA", "LA", "P"):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                rgb = bg
            elif im.mode != "RGB":
                rgb = im.convert("RGB")
            else:
                rgb = im
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            jpg_bytes = buf.getvalue()
            if resized or len(jpg_bytes) < len(raw_bytes):
                return jpg_bytes, "jpg", "image/jpeg"
    except Exception:
        pass
    return raw_bytes, ext, mime


@dataclass
class PreparedArtifact:
    upload_path: Path
    display_name: str
    mime_type: str
    metadata: dict[str, str | int] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    max_files: int = MAX_ZIP_FILES,
    max_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES,
) -> list[Path]:
    """
    Safely extracts supported files from a ZIP archive into dest_dir.
    Raises ValueError on zip-slip path traversal, symlinks, or size/count limits.
    """
    zp = Path(zip_path).resolve()
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []

    with zipfile.ZipFile(zp, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise ValueError(f"ZIP contains {len(infos)} entries (limit {max_files}).")

        total_size = 0
        for info in infos:
            if info.is_dir():
                continue
            # Reject Unix symlinks (external_attr mode 0o120000)
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError(f"ZIP contains forbidden symlink entry: {info.filename}")

            name = info.filename
            if name.startswith("/") or name.startswith("\\") or ".." in Path(name).parts:
                raise ValueError(f"ZIP path traversal blocked: {name}")

            target = (dest / name).resolve()
            try:
                target.relative_to(dest)
            except ValueError as exc:
                raise ValueError(f"ZIP entry escapes destination: {name}") from exc

            total_size += info.file_size
            if total_size > max_bytes:
                raise ValueError(f"ZIP uncompressed size exceeds limit ({max_bytes // (1024 * 1024)} MB).")

            # Skip hidden macOS metadata junk
            if any(p.startswith("__MACOSX") or p.startswith(".") for p in Path(name).parts):
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target)

    return extracted


def _run_libreoffice_convert(
    src_path: Path,
    out_dir: Path,
    convert_to: str,
    timeout_s: int = 90,
) -> Optional[Path]:
    """
    Runs headless LibreOffice conversion using an isolated per-invocation UserInstallation
    profile so concurrent ThreadPoolExecutor workers never collide on ~/.config/libreoffice.
    """
    if shutil.which("libreoffice") is None:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="lo_prof_") as prof_dir:
            res = subprocess.run(
                [
                    "libreoffice",
                    f"-env:UserInstallation=file://{prof_dir}",
                    "--headless",
                    "--norestore",
                    "--convert-to",
                    convert_to,
                    "--outdir",
                    str(out_dir),
                    str(src_path),
                ],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        target_ext = convert_to.split(":", 1)[0].lstrip(".")
        converted = out_dir / f"{src_path.stem}.{target_ext}"
        if res.returncode == 0 and converted.exists():
            return converted
        if res.returncode != 0:
            err = ((res.stderr or "") + " " + (res.stdout or "")).strip()[:200]
            print(
                f"⚠️ [RAG PREPROC]: LibreOffice --convert-to {convert_to} failed for {src_path.name} (rc={res.returncode}): {err}",
                flush=True,
            )
    except Exception as exc:
        print(f"⚠️ [RAG PREPROC]: LibreOffice {convert_to} conversion failed for {src_path.name}: {exc}", flush=True)
    return None


def convert_office_to_pdf(src_path: Path, cache_dir: Path) -> Optional[Path]:
    """Converts .docx/.pptx/.xlsx to PDF via headless LibreOffice for accurate page/slide citations."""
    return _run_libreoffice_convert(Path(src_path), Path(cache_dir), "pdf", timeout_s=90)


def xlsx_needs_recalc(src_path: Path, sample_rows: int = 60) -> bool:
    """
    Returns True if an .xlsx workbook contains Excel formulas whose cached values are missing (None),
    which happens in programmatically generated workbooks and causes pandas/openpyxl(data_only=True)
    to read formula cells as NaN/None.
    """
    try:
        import openpyxl

        wb_f = openpyxl.load_workbook(src_path, data_only=False, read_only=True)
        wb_v = openpyxl.load_workbook(src_path, data_only=True, read_only=True)
        try:
            for sheet_name in wb_f.sheetnames:
                ws_f = wb_f[sheet_name]
                ws_v = wb_v[sheet_name]
                for r_idx, (rf, rv) in enumerate(
                    zip(ws_f.iter_rows(values_only=True), ws_v.iter_rows(values_only=True))
                ):
                    if r_idx >= sample_rows:
                        break
                    for vf, vv in zip(rf, rv):
                        if isinstance(vf, str) and vf.startswith("=") and vv is None:
                            return True
        finally:
            wb_f.close()
            wb_v.close()
    except Exception:
        return False
    return False


def recalculate_xlsx(src_path: Path, cache_dir: Path) -> Path:
    """
    Returns a formula-evaluated .xlsx path (cached by SHA-256) when a workbook has uncached
    formulas; otherwise returns `src_path` directly. Never modifies the original file.
    """
    src = Path(src_path)
    if src.suffix.lower() != ".xlsx":
        return src
    file_hash = sha256_file(src)[:12]
    eval_dir = Path(cache_dir) / "xlsx_eval" / file_hash
    eval_out = eval_dir / f"{src.stem}.xlsx"
    if eval_out.is_file() and eval_out.stat().st_size > 0:
        return eval_out
    if not xlsx_needs_recalc(src):
        return src
    converted = _run_libreoffice_convert(src, eval_dir, "xlsx", timeout_s=90)
    return converted if (converted is not None and converted.is_file()) else src


def _fmt_cell(val: object) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, float):
        if val != val:  # NaN
            return ""
        if abs(val - round(val)) < 1e-9 and abs(val) < 1e12:
            return str(int(round(val)))
        return f"{val:.4f}".rstrip("0").rstrip(".")
    s = " ".join(str(val).split())
    return s.replace("|", "\\|")[:120]


def _detect_header_index(rows: list[list[object]]) -> int:
    """Finds the best header row index within the top 6 rows of a sheet."""
    best_idx = 0
    best_score = -1
    for idx, row in enumerate(rows[:6]):
        non_empty = [c for c in row if c is not None and str(c).strip() != ""]
        str_cells = [c for c in non_empty if isinstance(c, str)]
        if len(non_empty) >= 2 and len(str_cells) >= max(2, int(len(non_empty) * 0.7)):
            score = len(non_empty) * 2 + (2 if idx == 0 else 0)
            if score > best_score:
                best_score = score
                best_idx = idx
    return best_idx


def _render_md_table(rows: list[list[object]], max_cols: int = 36) -> list[str]:
    if not rows:
        return []
    width = min(max_cols, max((len(r) for r in rows), default=0))
    if width <= 0:
        return []
    out: list[str] = []
    hdr_idx = _detect_header_index(rows)
    # Render any banner/title lines above the detected header as plain text
    for pre in rows[:hdr_idx]:
        vals = [_fmt_cell(c) for c in pre[:width] if c is not None and str(c).strip() != ""]
        if vals:
            out.append(" — ".join(vals))
    header_raw = rows[hdr_idx][:width]
    header = [_fmt_cell(c) or f"Col{i + 1}" for i, c in enumerate(header_raw)]
    if len(rows) - hdr_idx == 1:
        out.append(" | ".join(header))
        return out
    out.append("| " + " | ".join(header) + " |")
    out.append("| " + " | ".join("---" for _ in header) + " |")
    for r in rows[hdr_idx + 1 :]:
        padded = list(r[:width]) + [None] * max(0, width - len(r[:width]))
        out.append("| " + " | ".join(_fmt_cell(c) for c in padded) + " |")
    return out


def render_xlsx_markdown_digest(src_path: Path, cache_dir: Path) -> Optional[Path]:
    """
    Converts a multi-sheet .xlsx workbook into a compact, row-intact Markdown digest for
    Gemini File Search indexing (recalculating uncached formulas first). Avoids horizontally
    sliced multi-hundred-page Calc PDFs while preserving full KPI/metadata/summary sheets
    and structured schema + rollups + sample rows for large tables.
    """
    try:
        import openpyxl

        src = Path(src_path)
        eval_path = recalculate_xlsx(src, cache_dir)
        wb = openpyxl.load_workbook(eval_path, data_only=True, read_only=True)
        lines: list[str] = [
            f"# Workbook: {src.name}",
            f"Sheets ({len(wb.sheetnames)}): {', '.join(wb.sheetnames)}",
            "",
        ]
        try:
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                non_empty_rows: list[list[object]] = []
                max_col_used = 0
                for raw_row in ws.iter_rows(values_only=True):
                    # Trim trailing None cells per row
                    last_non_empty = -1
                    for ci, cell in enumerate(raw_row):
                        if cell is not None and str(cell).strip() != "":
                            last_non_empty = ci
                    if last_non_empty >= 0:
                        trimmed = list(raw_row[: last_non_empty + 1])
                        non_empty_rows.append(trimmed)
                        if len(trimmed) > max_col_used:
                            max_col_used = len(trimmed)

                n_rows = len(non_empty_rows)
                lines.append(f"## Sheet: {sheet_name} ({n_rows} non-empty rows, {max_col_used} cols)")
                if n_rows == 0:
                    lines.append("(Empty sheet)")
                    lines.append("")
                    continue

                if n_rows <= MAX_FULL_SHEET_ROWS:
                    # Render compactly: 2-col key/value lists or full Markdown tables
                    if max_col_used <= 2:
                        for r in non_empty_rows:
                            vals = [_fmt_cell(c) for c in r if c is not None and str(c).strip() != ""]
                            if len(vals) == 2:
                                lines.append(f"- **{vals[0]}**: {vals[1]}")
                            elif vals:
                                lines.append(f"- {vals[0]}")
                    else:
                        lines.extend(_render_md_table(non_empty_rows))
                else:
                    # Large data sheet: schema + column stats + categorical rollups + sample rows
                    hdr_idx = _detect_header_index(non_empty_rows)
                    headers = [
                        _fmt_cell(c) or f"Col{i + 1}"
                        for i, c in enumerate(non_empty_rows[hdr_idx][:max_col_used])
                    ]
                    data_rows = non_empty_rows[hdr_idx + 1 :]
                    lines.append(f"Columns ({len(headers)}): {', '.join(headers)}")
                    lines.append(
                        f"Data rows: {len(data_rows)} (Full exact filtering, sorting, and math available via analyze_table)."
                    )
                    # Compact numeric & categorical summaries across columns
                    col_stats: list[str] = []
                    for ci, hname in enumerate(headers):
                        vals = [r[ci] for r in data_rows if ci < len(r) and r[ci] is not None and str(r[ci]).strip() != ""]
                        if not vals:
                            continue
                        nums = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
                        if len(nums) >= max(5, int(len(vals) * 0.7)):
                            col_stats.append(
                                f"- {hname}: count={len(nums)}, sum={_fmt_cell(sum(nums))}, "
                                f"mean={_fmt_cell(sum(nums) / len(nums))}, min={_fmt_cell(min(nums))}, max={_fmt_cell(max(nums))}"
                            )
                        else:
                            counts: dict[str, int] = {}
                            for v in vals:
                                sv = _fmt_cell(v)
                                if sv:
                                    counts[sv] = counts.get(sv, 0) + 1
                            if 2 <= len(counts) <= 20:
                                top_items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
                                summary_str = ", ".join(f"{k} ({n})" for k, n in top_items)
                                col_stats.append(f"- {hname} [{len(counts)} distinct]: {summary_str}")
                    if col_stats:
                        lines.append("### Column Summary")
                        lines.extend(col_stats[:24])

                    # Sample rows (first 15 + last 5) with intact row alignment
                    sample = [non_empty_rows[hdr_idx]] + data_rows[:15]
                    lines.append("### Sample Rows (First 15)")
                    lines.extend(_render_md_table(sample))
                    if len(data_rows) > 20:
                        lines.append("### Sample Rows (Last 5)")
                        lines.extend(_render_md_table([non_empty_rows[hdr_idx]] + data_rows[-5:]))

                lines.append("")
                if sum(len(l) + 1 for l in lines) >= MAX_XLSX_DIGEST_CHARS:
                    lines.append("... [Digest size limit reached; use analyze_table for remaining rows]")
                    break
        finally:
            wb.close()

        out_dir = Path(cache_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        md_out = out_dir / f"{src.stem}_digest.md"
        md_text = "\n".join(lines)[:MAX_XLSX_DIGEST_CHARS]
        md_out.write_text(md_text, encoding="utf-8")
        return md_out
    except Exception as exc:
        print(f"⚠️ [RAG PREPROC]: XLSX Markdown digest failed for {src_path.name}: {exc}", flush=True)
        return None


def extract_plain_text_for_coding(src_path: Path, max_chars: int = 180_000) -> str:
    """
    Extracts clean, readable plain text (preserving page markers and DOCX tables) from a PDF
    or DOCX document so sandboxed coding tasks can consume 100% accurate source facts directly.
    """
    src = Path(src_path)
    ext = src.suffix.lower()
    if ext == ".pdf":
        try:
            import pymupdf as fitz

            doc = fitz.open(str(src))
            parts: list[str] = []
            try:
                for idx, page in enumerate(doc, start=1):
                    txt = (page.get_text("text") or "").strip()
                    parts.append(f"=== Page {idx} of {len(doc)} ===\n{txt}")
            finally:
                doc.close()
            return "\n\n".join(parts)[:max_chars]
        except Exception as exc:
            return f"[Could not extract PDF text: {exc}]"
    if ext == ".docx":
        try:
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            with zipfile.ZipFile(src, "r") as zf:
                root = ET.fromstring(zf.read("word/document.xml"))
            body = root.find("w:body", ns)
            if body is None:
                return ""
            out: list[str] = []
            for child in body:
                tag = child.tag.rsplit("}", 1)[-1]
                if tag == "p":
                    txt = "".join(child.itertext()).strip()
                    if txt:
                        out.append(txt)
                elif tag == "tbl":
                    for ri, tr in enumerate(child.findall("./w:tr", ns)):
                        cells = [" ".join("".join(tc.itertext()).split()) for tc in tr.findall("./w:tc", ns)]
                        if any(cells):
                            out.append("| " + " | ".join(cells) + " |")
                            if ri == 0:
                                out.append("| " + " | ".join("---" for _ in cells) + " |")
                    out.append("")
            return "\n".join(out)[:max_chars]
        except Exception as exc:
            return f"[Could not extract DOCX text: {exc}]"
    if ext in (".md", ".txt", ".csv"):
        try:
            return src.read_text(encoding="utf-8", errors="replace")[:max_chars]
        except Exception as exc:
            return f"[Could not read text file: {exc}]"
    return ""


def extract_pdf_images(
    pdf_path: Path,
    source_name: str,
    img_cache_dir: Path,
    *,
    include_vector_diagrams: bool = True,
) -> list[PreparedArtifact]:
    """
    Extracts embedded raster images from PDF pages via PyMuPDF (fitz), and rasterizes
    vector-drawn diagram pages (org charts, flowcharts, schematics with zero raster images
    but dense vector primitives) so multimodal File Search can visually read arrows & layout.
    """
    artifacts: list[PreparedArtifact] = []
    try:
        import pymupdf as fitz
        img_cache_dir.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(str(pdf_path))
        seen_xrefs: set[int] = set()
        for page_idx in range(len(doc)):
            if len(artifacts) >= MAX_EXTRACTED_IMAGES_PER_FILE:
                break
            page = doc[page_idx]
            page_added_raster = 0
            for img_info in page.get_images(full=True):
                if len(artifacts) >= MAX_EXTRACTED_IMAGES_PER_FILE:
                    break
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                base = doc.extract_image(xref)
                w, h = base.get("width", 0), base.get("height", 0)
                if w < 160 or h < 160:
                    continue  # skip tiny icons/bullets
                ext = base.get("ext", "png").lower()
                if ext not in ("png", "jpg", "jpeg"):
                    continue
                img_bytes, out_ext, mime = downscale_image_bytes(base["image"], ext)
                out_file = img_cache_dir / f"{pdf_path.stem}_p{page_idx + 1}_img{len(artifacts) + 1}.{out_ext}"
                out_file.write_bytes(img_bytes)
                artifacts.append(
                    PreparedArtifact(
                        upload_path=out_file,
                        display_name=f"{source_name} [image p.{page_idx + 1}]",
                        mime_type=mime,
                        metadata={
                            "source_file": source_name,
                            "file_type": out_ext,
                            "page_or_slide": page_idx + 1,
                            "is_extracted_image": "true",
                        },
                    )
                )
                page_added_raster += 1

            # Vector-diagram page detection: render visual diagrams (charts, flowcharts, org charts)
            # that have no embedded raster images so arrows/boxes/hierarchy are preserved visually.
            if include_vector_diagrams and page_added_raster == 0 and len(artifacts) < MAX_EXTRACTED_IMAGES_PER_FILE:
                try:
                    drawing_count = len(page.get_drawings())
                    rect = page.rect
                    is_landscape_diagram = (rect.width > rect.height) and (drawing_count >= 40)
                    is_dense_vector_diagram = (
                        drawing_count >= 75 and len((page.get_text("text") or "").strip()) < 4500
                    )
                    if is_landscape_diagram or is_dense_vector_diagram:
                        pix = page.get_pixmap(dpi=150, alpha=False)
                        img_bytes, out_ext, mime = downscale_image_bytes(
                            pix.tobytes("png"), "png", max_dim=MAX_DIAGRAM_EDGE_PX
                        )
                        out_file = (
                            img_cache_dir / f"{pdf_path.stem}_p{page_idx + 1}_diagram.{out_ext}"
                        )
                        out_file.write_bytes(img_bytes)
                        artifacts.append(
                            PreparedArtifact(
                                upload_path=out_file,
                                display_name=f"{source_name} [diagram p.{page_idx + 1}]",
                                mime_type=mime,
                                metadata={
                                    "source_file": source_name,
                                    "file_type": out_ext,
                                    "page_or_slide": page_idx + 1,
                                    "is_extracted_image": "true",
                                },
                            )
                        )
                except Exception:
                    pass
        doc.close()
    except Exception as exc:
        print(f"⚠️ [RAG PREPROC]: PDF image extraction skipped for {source_name} ({exc})", flush=True)
    return artifacts


def extract_pptx_images(pptx_path: Path, source_name: str, img_cache_dir: Path) -> list[PreparedArtifact]:
    """Extracts embedded PNG/JPEG pictures from PPTX slides via python-pptx."""
    artifacts: list[PreparedArtifact] = []
    try:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE

        img_cache_dir.mkdir(parents=True, exist_ok=True)
        prs = Presentation(str(pptx_path))
        for slide_idx, slide in enumerate(prs.slides, start=1):
            if len(artifacts) >= MAX_EXTRACTED_IMAGES_PER_FILE:
                break
            for shape in slide.shapes:
                if len(artifacts) >= MAX_EXTRACTED_IMAGES_PER_FILE:
                    break
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    img = shape.image
                    ext = (img.ext or "png").lower()
                    if ext not in ("png", "jpg", "jpeg"):
                        continue
                    if len(img.blob) < 4096:
                        continue
                    img_bytes, out_ext, mime = downscale_image_bytes(img.blob, ext)
                    out_file = img_cache_dir / f"{pptx_path.stem}_s{slide_idx}_img{len(artifacts) + 1}.{out_ext}"
                    out_file.write_bytes(img_bytes)
                    artifacts.append(
                        PreparedArtifact(
                            upload_path=out_file,
                            display_name=f"{source_name} [slide {slide_idx} image]",
                            mime_type=mime,
                            metadata={
                                "source_file": source_name,
                                "file_type": out_ext,
                                "page_or_slide": slide_idx,
                                "is_extracted_image": "true",
                            },
                        )
                    )
    except Exception as exc:
        print(f"⚠️ [RAG PREPROC]: PPTX image extraction skipped for {source_name} ({exc})", flush=True)
    return artifacts


def _guess_mime(ext: str) -> str:
    return {
        ".pdf": "application/pdf",
        ".md": "text/markdown",
        ".txt": "text/plain",
        ".csv": "text/plain",  # Gemini File Search rejects text/csv; text/plain indexes cleanly
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
    }.get(ext.lower(), "application/octet-stream")


def preprocess_file(
    src_path: Path,
    cache_dir: Path,
    extract_images: bool = True,
) -> list[PreparedArtifact]:
    """
    Prepares one knowledge/ file into 1+ PreparedArtifacts ready for File Search upload.
    Returns empty list for unsupported media (e.g. audio/video).
    """
    src = Path(src_path)
    ext = src.suffix.lower()
    if ext in UNSUPPORTED_MEDIA or ext not in ALL_SUPPORTED_EXTS:
        return []

    source_name = src.name
    file_hash = sha256_file(src)
    artifacts: list[PreparedArtifact] = []
    file_cache = cache_dir / file_hash[:12]

    if ext == ".xlsx":
        digest_path = render_xlsx_markdown_digest(src, file_cache)
        if digest_path is not None:
            artifacts.append(
                PreparedArtifact(
                    upload_path=digest_path,
                    display_name=source_name,
                    mime_type="text/markdown",
                    metadata={
                        "source_file": source_name,
                        "file_type": "xlsx",
                        "sha256": file_hash[:16],
                    },
                )
            )
        else:
            pdf_path = convert_office_to_pdf(src, file_cache)
            upload_p = pdf_path if pdf_path is not None else src
            upload_mime = "application/pdf" if pdf_path is not None else _guess_mime(ext)
            artifacts.append(
                PreparedArtifact(
                    upload_path=upload_p,
                    display_name=source_name,
                    mime_type=upload_mime,
                    metadata={
                        "source_file": source_name,
                        "file_type": "xlsx",
                        "sha256": file_hash[:16],
                    },
                )
            )
    elif ext in OFFICE_CONVERT_DOCS:
        pdf_path = convert_office_to_pdf(src, file_cache)
        upload_p = pdf_path if pdf_path is not None else src
        upload_mime = "application/pdf" if pdf_path is not None else _guess_mime(ext)
        artifacts.append(
            PreparedArtifact(
                upload_path=upload_p,
                display_name=source_name,
                mime_type=upload_mime,
                metadata={
                    "source_file": source_name,
                    "file_type": ext.lstrip("."),
                    "sha256": file_hash[:16],
                },
            )
        )
        if extract_images and ext == ".pptx":
            artifacts.extend(extract_pptx_images(src, source_name, file_cache / "images"))
        elif extract_images and pdf_path is not None and ext == ".docx":
            artifacts.extend(
                extract_pdf_images(pdf_path, source_name, file_cache / "images", include_vector_diagrams=False)
            )
    elif ext == ".pdf":
        artifacts.append(
            PreparedArtifact(
                upload_path=src,
                display_name=source_name,
                mime_type="application/pdf",
                metadata={
                    "source_file": source_name,
                    "file_type": "pdf",
                    "sha256": file_hash[:16],
                },
            )
        )
        if extract_images:
            artifacts.extend(extract_pdf_images(src, source_name, file_cache / "images"))
    elif ext in SUPPORTED_IMAGES:
        file_cache.mkdir(parents=True, exist_ok=True)
        img_bytes, out_ext, mime = downscale_image_bytes(src.read_bytes(), ext.lstrip("."))
        cached_img = file_cache / f"{src.stem}_scaled.{out_ext}"
        cached_img.write_bytes(img_bytes)
        artifacts.append(
            PreparedArtifact(
                upload_path=cached_img,
                display_name=source_name,
                mime_type=mime,
                metadata={
                    "source_file": source_name,
                    "file_type": out_ext,
                    "sha256": file_hash[:16],
                },
            )
        )
    else:
        artifacts.append(
            PreparedArtifact(
                upload_path=src,
                display_name=source_name,
                mime_type=_guess_mime(ext),
                metadata={
                    "source_file": source_name,
                    "file_type": ext.lstrip("."),
                    "sha256": file_hash[:16],
                },
            )
        )

    return artifacts
