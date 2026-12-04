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
IMAGE_JPEG_QUALITY = 82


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


def convert_office_to_pdf(src_path: Path, cache_dir: Path) -> Optional[Path]:
    """Converts .docx/.pptx/.xlsx to PDF via headless LibreOffice for accurate page/slide citations."""
    if shutil.which("libreoffice") is None:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        res = subprocess.run(
            [
                "libreoffice",
                "--headless",
                "--norestore",
                "--convert-to",
                "pdf",
                "--outdir",
                str(cache_dir),
                str(src_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        pdf_out = cache_dir / f"{src_path.stem}.pdf"
        if res.returncode == 0 and pdf_out.exists():
            return pdf_out
    except Exception as exc:
        print(f"⚠️ [RAG PREPROC]: LibreOffice PDF conversion failed for {src_path.name}: {exc}", flush=True)
    return None


def extract_pdf_images(pdf_path: Path, source_name: str, img_cache_dir: Path) -> list[PreparedArtifact]:
    """Extracts embedded raster images from PDF pages via PyMuPDF (fitz)."""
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

    if ext in OFFICE_CONVERT_DOCS:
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
            artifacts.extend(extract_pdf_images(pdf_path, source_name, file_cache / "images"))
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
