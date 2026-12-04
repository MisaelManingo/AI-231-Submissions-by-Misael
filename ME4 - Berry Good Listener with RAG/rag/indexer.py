#!/usr/bin/env python3
"""
Incremental Multimodal RAG Indexer & Query Engine using Gemini File Search (ME4).

Section 12 features:
- Watches `knowledge/` via watchdog + SHA-256 manifest (`knowledge/.manifest.json`).
- Incremental sync: uploads only new or changed files; deletes old document(s) in the
  File Search store before re-uploading a modified file.
- Creates/reuses a persistent File Search store backed by `models/gemini-embedding-2`.
- Parallel uploads via ThreadPoolExecutor(max_workers=3) reporting progress to
  TaskManager, GUI IPC (`rag_progress`), and LCD dashboard page 5.
- Queries run immediately even while partial indexing is in progress.
- Extracts grounding citations (source filename, page/slide, snippet) and flags when
  documents lack supporting evidence so Berry transparently falls back to web_search.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from core.retry import call_with_retry
from .preprocessor import (
    ALL_SUPPORTED_EXTS,
    PreparedArtifact,
    extract_plain_text_for_coding,
    preprocess_file,
    render_xlsx_markdown_digest,
    safe_extract_zip,
    sha256_file,
)


EMBEDDING_MODEL = "models/gemini-embedding-2"
_LOCAL_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "what", "where", "when",
    "which", "who", "how", "are", "was", "were", "does", "did", "can", "could",
    "would", "should", "have", "has", "had", "about", "into", "your", "our", "their",
    "they", "them", "there", "here", "please", "tell", "give", "show", "find", "list",
    "check", "according", "document", "documents", "file", "files", "pdf", "docx",
    "xlsx", "sheet", "tab", "need", "take", "before", "after", "all", "any", "exact",
    "exactly", "located", "location", "details", "info", "information", "per",
})
_MULTI_HOP_HINTS = ("chain", "prerequisite", "prereq", "full", "sequence", "path", "all ", "trace", "roadmap", "outline", "requirements")


@dataclass
class RAGResult:
    found: bool
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    model_used: str = ""

    def format_spoken_citations(self) -> str:
        if not self.citations:
            return ""
        by_src: dict[str, list[int]] = {}
        order: list[str] = []
        for c in self.citations:
            src = str(c.get("source") or "document")
            if src not in by_src:
                by_src[src] = []
                order.append(src)
            pg = c.get("page")
            if pg is not None:
                try:
                    p_int = int(pg)
                    if p_int not in by_src[src]:
                        by_src[src].append(p_int)
                except Exception:
                    pass
        parts = []
        for src in order[:3]:
            pages = sorted(by_src[src])
            if len(pages) == 1:
                parts.append(f"{src}, page {pages[0]}")
            elif len(pages) > 1:
                parts.append(f"{src}, pages {', '.join(str(p) for p in pages[:4])}")
            else:
                parts.append(src)
        return "Per " + "; ".join(parts)


class RAGIndexer:
    """Manages knowledge/ folder watching, manifest hashing, File Search uploads, and queries."""

    def __init__(
        self,
        knowledge_dir: Path,
        api_key: str = "",
        store_display_name: str = "berry-me4-knowledge",
        task_mgr=None,
        ipc_server=None,
        token_tracker=None,
        client_override=None,
    ):
        self.knowledge_dir = Path(knowledge_dir)
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = self.knowledge_dir / ".cache"
        self.manifest_path = self.knowledge_dir / ".manifest.json"
        self.disabled_path = self.knowledge_dir / ".rag_disabled.json"
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
        self.store_display_name = store_display_name
        self.task_mgr = task_mgr
        self.ipc = ipc_server
        self.token_tracker = token_tracker
        self._client = client_override

        self._lock = threading.Lock()
        self._sync_lock = threading.Lock()
        self.manifest: dict[str, Any] = {"store_name": None, "files": {}}
        self._load_manifest()

        self._observer = None
        self._running = False
        self.indexing_done = 0
        self.indexing_total = 0
        self.indexing_current = ""
        self.last_cited_source = ""

    def _get_client(self):
        if self._client is None:
            from google import genai
            from google.genai import types

            timeout_ms = int(os.getenv("ME4_RAG_TIMEOUT_MS", "30000"))
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        return self._client

    def _load_manifest(self) -> None:
        if self.manifest_path.exists():
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.manifest = {
                        "store_name": data.get("store_name"),
                        "files": data.get("files", {}),
                    }
            except Exception:
                self.manifest = {"store_name": None, "files": {}}

    def _save_manifest(self) -> None:
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    def get_disabled_set(self) -> set[str]:
        """Reads the set of user-disabled relative document paths (shared with offline GUI)."""
        if not self.disabled_path.exists():
            return set()
        try:
            raw = json.loads(self.disabled_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return {str(x) for x in raw}
        except Exception:
            pass
        return set()

    def _save_disabled_set(self, disabled: set[str]) -> None:
        tmp = self.disabled_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(sorted(disabled), indent=2), encoding="utf-8")
        os.replace(tmp, self.disabled_path)

    def set_doc_enabled(self, rel_path: str, enabled: bool) -> None:
        """Includes or excludes a specific document from RAG search without deleting it."""
        with self._lock:
            disabled = self.get_disabled_set()
            if enabled:
                disabled.discard(rel_path)
            else:
                disabled.add(rel_path)
            self._save_disabled_set(disabled)

    def delete_document(self, rel_path: str) -> dict[str, Any]:
        """
        Permanently removes a document from knowledge/, removes its remote File Search docs
        (if online), and cleans up manifest & disabled state.
        """
        rel_clean = (rel_path or "").strip()
        if not rel_clean or ".." in Path(rel_clean).parts or Path(rel_clean).is_absolute():
            return {"ok": False, "error": "Invalid document path."}
        target = (self.knowledge_dir / rel_clean).resolve()
        try:
            target.relative_to(self.knowledge_dir.resolve())
        except ValueError:
            return {"ok": False, "error": "Path escapes knowledge directory."}

        remote_deleted = 0
        remote_error = ""
        with self._lock:
            self._load_manifest()
            entry = self.manifest.get("files", {}).get(rel_clean)
            doc_names = list(entry.get("doc_names", [])) if entry else []

        if doc_names and (self.api_key or self._client is not None):
            try:
                self._delete_remote_docs(doc_names)
                remote_deleted = len(doc_names)
            except Exception as exc:
                remote_error = str(exc)

        if target.exists() and target.is_file():
            target.unlink()

        with self._lock:
            self.manifest.get("files", {}).pop(rel_clean, None)
            self._save_manifest()
            disabled = self.get_disabled_set()
            if rel_clean in disabled:
                disabled.discard(rel_clean)
                self._save_disabled_set(disabled)

        return {"ok": True, "rel_path": rel_clean, "remote_deleted": remote_deleted, "remote_error": remote_error}

    def ensure_store(self) -> str:
        """Creates or verifies the Gemini File Search store using models/gemini-embedding-2."""
        with self._lock:
            store_name = self.manifest.get("store_name")
        client = self._get_client()
        if store_name:
            try:
                client.file_search_stores.get(name=store_name)
                return store_name
            except Exception:
                pass

        store = call_with_retry(
            lambda: client.file_search_stores.create(
                config={
                    "display_name": self.store_display_name,
                    "embedding_model": EMBEDDING_MODEL,
                }
            ),
            max_attempts=3,
            base_delay=1.2,
            label="RAG.ensure_store",
        )
        with self._lock:
            self.manifest["store_name"] = store.name
            self._save_manifest()
        print(f"📚 [RAG]: Created File Search store {store.name} ({EMBEDDING_MODEL})", flush=True)
        return store.name

    def _iter_knowledge_files(self) -> list[Path]:
        files = []
        for p in sorted(self.knowledge_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self.knowledge_dir)
            if any(part.startswith(".") for part in rel.parts):
                continue
            if p.suffix.lower() in ALL_SUPPORTED_EXTS:
                files.append(p)
        return files

    def _delete_remote_docs(self, doc_names: list[str]) -> None:
        client = self._get_client()
        for dname in doc_names:
            try:
                client.file_search_stores.documents.delete(name=dname, config={"force": True})
            except Exception as exc:
                print(f"⚠️ [RAG]: Could not delete prior doc {dname}: {exc}", flush=True)

    def _upload_artifact(self, store_name: str, art: PreparedArtifact) -> Optional[str]:
        client = self._get_client()
        custom_meta = []
        for k, v in art.metadata.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                custom_meta.append({"key": str(k), "numeric_value": v})
            else:
                custom_meta.append({"key": str(k), "string_value": str(v)})

        op = call_with_retry(
            lambda: client.file_search_stores.upload_to_file_search_store(
                file_search_store_name=store_name,
                file=str(art.upload_path),
                config={
                    "display_name": art.display_name,
                    "mime_type": art.mime_type,
                    "custom_metadata": custom_meta,
                },
            ),
            max_attempts=3,
            base_delay=1.5,
            label=f"RAG.upload({art.display_name})",
        )
        # Wait for indexing operation completion (bounded)
        deadline = time.monotonic() + 180.0
        while not getattr(op, "done", True) and time.monotonic() < deadline:
            time.sleep(1.5)
            op = call_with_retry(
                lambda: client.operations.get(op),
                max_attempts=3,
                base_delay=1.0,
                label="RAG.poll_op",
            )
        resp = getattr(op, "response", None)
        doc_name = getattr(resp, "document_name", None) or getattr(op, "name", None)
        return str(doc_name) if doc_name else None

    def _publish_progress(self, done: int, total: int, current: str = "") -> None:
        self.indexing_done = done
        self.indexing_total = total
        self.indexing_current = current
        if self.ipc is not None:
            self.ipc.publish_event(
                "rag_progress",
                {"done": done, "total": total, "current": current},
            )

    def sync_now(self) -> dict[str, Any]:
        """
        Diffs knowledge/ against manifest, deletes removed/changed docs, and uploads
        new/changed files in parallel (max 3 workers). Returns summary counts & errors.
        """
        if not self.api_key and self._client is None:
            return {"uploaded": 0, "deleted": 0, "skipped": 0, "failed": 0, "errors": ["Missing GEMINI_API_KEY"]}

        with self._sync_lock:
            self._load_manifest()
            current_files = {
                str(p.relative_to(self.knowledge_dir)): p
                for p in self._iter_knowledge_files()
            }
            known_files = dict(self.manifest.get("files", {}))
            errors: list[str] = []

            # 1. Remove deleted files from store & manifest
            deleted = 0
            for rel_key in list(known_files.keys()):
                if rel_key not in current_files:
                    self._delete_remote_docs(known_files[rel_key].get("doc_names", []))
                    with self._lock:
                        self.manifest["files"].pop(rel_key, None)
                        self._save_manifest()
                    deleted += 1

            # 2. Identify new or modified files via SHA-256
            to_upload: list[tuple[str, Path, str, list[str]]] = []
            skipped = 0
            for rel_key, path in current_files.items():
                h = sha256_file(path)
                prev = known_files.get(rel_key)
                if prev and prev.get("sha256") == h and prev.get("doc_names"):
                    skipped += 1
                    continue
                old_docs = prev.get("doc_names", []) if prev else []
                to_upload.append((rel_key, path, h, old_docs))

            if not to_upload:
                self._publish_progress(skipped, skipped, "Up to date")
                return {"uploaded": 0, "deleted": deleted, "skipped": skipped, "failed": 0, "errors": []}

            try:
                store_name = self.ensure_store()
            except Exception as exc:
                err_msg = f"Could not reach Gemini File Search store: {exc}"
                print(f"⚠️ [RAG]: {err_msg}", flush=True)
                self._publish_progress(0, len(to_upload), "Error: cannot reach Gemini API")
                return {"uploaded": 0, "deleted": deleted, "skipped": skipped, "failed": len(to_upload), "errors": [err_msg]}

            total = len(to_upload)
            done = 0
            uploaded = 0
            failed = 0
            self._publish_progress(0, total, "Preparing...")

            def _process_one(item: tuple[str, Path, str, list[str]]) -> tuple[str, str, list[str]]:
                rel_key, path, h, old_docs = item
                if old_docs:
                    # Delete old version BEFORE re-uploading modified file
                    self._delete_remote_docs(old_docs)
                artifacts = preprocess_file(path, self.cache_dir, extract_images=True)
                doc_names: list[str] = []
                for art in artifacts:
                    dn = self._upload_artifact(store_name, art)
                    if dn:
                        doc_names.append(dn)
                return rel_key, h, doc_names

            with ThreadPoolExecutor(max_workers=3, thread_name_prefix="rag-up") as pool:
                futs = {pool.submit(_process_one, it): it[0] for it in to_upload}
                for fut in as_completed(futs):
                    rel_key = futs[fut]
                    try:
                        rk, h, dnames = fut.result()
                        with self._lock:
                            self.manifest["files"][rk] = {
                                "sha256": h,
                                "doc_names": dnames,
                                "indexed_at": time.time(),
                            }
                            self._save_manifest()
                        uploaded += 1
                    except Exception as exc:
                        failed += 1
                        err_msg = f"{rel_key}: {exc}"
                        errors.append(err_msg)
                        print(f"⚠️ [RAG]: Failed indexing {err_msg}", flush=True)
                    finally:
                        done += 1
                        self._publish_progress(done, total, rel_key)

            return {"uploaded": uploaded, "deleted": deleted, "skipped": skipped, "failed": failed, "errors": errors}

    def trigger_sync_background(self, label: str = "Index Knowledge Base") -> None:
        if self.task_mgr is not None:
            self.task_mgr.submit(
                name=label,
                kind="rag_index",
                fn=lambda _t: f"Indexed {self.sync_now()}",
                announce=False,
            )
        else:
            threading.Thread(target=self.sync_now, daemon=True, name="rag-sync").start()

    def import_files(self, paths: list[str]) -> list[Path]:
        """Copies external user-selected files into knowledge/ and triggers incremental sync."""
        copied: list[Path] = []
        for raw in paths:
            p = Path(raw)
            if p.is_file() and p.suffix.lower() in ALL_SUPPORTED_EXTS:
                dst = self.knowledge_dir / p.name
                shutil.copy2(p, dst)
                copied.append(dst)
        if copied:
            self.trigger_sync_background("Index Added Files")
        return copied

    def import_zip(self, zip_path: str) -> list[Path]:
        """Safely extracts a ZIP archive into knowledge/ and triggers incremental sync."""
        extracted = safe_extract_zip(Path(zip_path), self.knowledge_dir)
        if extracted:
            self.trigger_sync_background("Index ZIP Import")
        return extracted

    def start(self) -> None:
        """Starts watchdog watcher on knowledge/ and kicks off initial incremental sync."""
        if self._running:
            return
        self._running = True
        self.trigger_sync_background("Initial RAG Sync")
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer

            indexer = self

            class _Handler(FileSystemEventHandler):
                def __init__(self):
                    self._last_trigger = 0.0

                def _kick(self, event):
                    if event.is_directory:
                        return
                    p = Path(event.src_path)
                    if any(part.startswith(".") for part in p.parts):
                        return
                    now = time.monotonic()
                    if now - self._last_trigger > 2.0:
                        self._last_trigger = now
                        indexer.trigger_sync_background("RAG Folder Update")

                on_created = _kick
                on_modified = _kick
                on_deleted = _kick
                on_moved = _kick

            obs = Observer()
            obs.schedule(_Handler(), str(self.knowledge_dir), recursive=True)
            obs.daemon = True
            obs.start()
            self._observer = obs
            print(f"👀 [RAG]: Watching {self.knowledge_dir} for document changes.", flush=True)
        except Exception as exc:
            print(f"⚠️ [RAG]: Watchdog unavailable ({exc}); manual/import sync only.", flush=True)

    def stop(self) -> None:
        self._running = False
        if self._observer is not None:
            try:
                self._observer.stop()
                self._observer.join(timeout=2)
            except Exception:
                pass
            self._observer = None

    def list_indexed_files(self) -> list[dict[str, Any]]:
        """Returns metadata for all files present in knowledge/, including indexing & enabled status."""
        self._load_manifest()
        disk_files = self._iter_knowledge_files()
        indexed = self.manifest.get("files", {})
        disabled = self.get_disabled_set()
        out = []
        for p in disk_files:
            rel = str(p.relative_to(self.knowledge_dir))
            entry = indexed.get(rel)
            out.append({
                "filename": p.name,
                "rel_path": rel,
                "size_kb": round(p.stat().st_size / 1024.0, 1),
                "indexed": bool(entry and entry.get("doc_names")),
                "enabled": rel not in disabled,
                "doc_count": len(entry.get("doc_names", [])) if entry else 0,
            })
        return out

    def resolve_source_filter(self, raw_filter: str, allowed_names: Optional[list[str]] = None) -> Optional[str]:
        """
        Fuzzy-matches a user/STT-provided filename against enabled indexed files in manifest.
        Handles speech recognition typos like 'ECID_2024_7920.pdf' -> 'ACEID2024_79202.pdf'.
        """
        q = (raw_filter or "").strip()
        if not q:
            return None
        if allowed_names is not None:
            known = list(allowed_names)
        else:
            disabled = self.get_disabled_set()
            known = [Path(k).name for k in self.manifest.get("files", {}).keys() if k not in disabled]
        if not known:
            return None

        # 1. Exact case-insensitive match
        for name in known:
            if name.lower() == q.lower():
                return name

        # 2. Normalized alphanumeric match (strips underscores, spaces, dashes, extensions)
        def _norm(s: str) -> str:
            stem = Path(s).stem.lower()
            return re.sub(r"[^a-z0-9]+", "", stem)

        q_norm = _norm(q)
        norm_map = {_norm(name): name for name in known}
        if q_norm in norm_map:
            return norm_map[q_norm]
        for kn, orig in norm_map.items():
            if q_norm and (q_norm in kn or kn in q_norm):
                return orig

        # 3. difflib fuzzy match on normalized names (handles missing letters/digits from voice STT)
        matches = difflib.get_close_matches(q_norm, list(norm_map.keys()), n=1, cutoff=0.45)
        if matches:
            return norm_map[matches[0]]
        return None

    def _get_cached_plain_text(self, rel_key: str) -> str:
        """Returns cached plain text for an enabled knowledge/ file (fast local read, $0 cost)."""
        src = (self.knowledge_dir / rel_key).resolve()
        if not src.is_file():
            return ""
        try:
            src.relative_to(self.knowledge_dir.resolve())
        except ValueError:
            return ""
        ext = src.suffix.lower()
        if ext in (".png", ".jpg", ".jpeg"):
            return ""
        entry = self.manifest.get("files", {}).get(rel_key) or {}
        h = str(entry.get("sha256") or "")[:12] or sha256_file(src)[:12]
        cache_txt = self.cache_dir / h / "extracted_text.txt"
        if cache_txt.is_file():
            try:
                return cache_txt.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                pass
        text = ""
        if ext == ".xlsx":
            digest_p = render_xlsx_markdown_digest(src, self.cache_dir / h)
            if digest_p and digest_p.is_file():
                text = digest_p.read_text(encoding="utf-8", errors="ignore")
        else:
            text = extract_plain_text_for_coding(src, max_chars=240_000)
        if text:
            try:
                cache_txt.parent.mkdir(parents=True, exist_ok=True)
                cache_txt.write_text(text, encoding="utf-8")
            except Exception:
                pass
        return text

    def _find_local_exact_snippets(
        self,
        question: str,
        enabled_rel_keys: list[str],
        source_filter_name: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        Fast (<25ms, $0) local exact-phrase & keyword scanner over enabled documents.
        Prevents vector-search recall misses on needle-in-a-haystack entries (long directories,
        specific codes/IDs) and enables single-call multi-hop reasoning across compact documents.
        Strictly respects enabled_rel_keys (never touches disabled docs).
        """
        q_clean = (question or "").strip()
        if not q_clean or not enabled_rel_keys:
            return []
        q_low = q_clean.lower()

        # Extract meaningful tokens, consecutive 2-word phrases, and code-like identifiers (e.g. CS 201, ID-1042)
        raw_words = re.findall(r"[a-z0-9]+", q_low)
        keywords = [w for w in raw_words if len(w) >= 3 and w not in _LOCAL_STOPWORDS]
        phrases: list[str] = []
        for i in range(len(raw_words) - 1):
            a, b = raw_words[i], raw_words[i + 1]
            if (a not in _LOCAL_STOPWORDS or b not in _LOCAL_STOPWORDS) and (len(a) >= 2 and len(b) >= 2):
                ph = f"{a} {b}"
                if ph not in phrases:
                    phrases.append(ph)
        codes = [
            re.sub(r"\s+", " ", c.strip()).lower()
            for c in re.findall(r"\b[A-Za-z]{2,5}[- ]?\d{2,4}[A-Za-z0-9-]*\b", q_clean)
        ]
        if not keywords and not codes:
            return []

        want_multi_hop = any(h in q_low for h in _MULTI_HOP_HINTS)
        target_keys = [
            rk for rk in enabled_rel_keys
            if (not source_filter_name or Path(rk).name.lower() == source_filter_name.lower())
        ] or list(enabled_rel_keys)

        scored: list[tuple[float, dict[str, Any]]] = []
        compact_docs: list[tuple[int, str, str]] = []

        for rk in target_keys:
            txt = self._get_cached_plain_text(rk)
            if not txt:
                continue
            fname = Path(rk).name
            txt_low = txt.lower()

            # Track compact docs (<= 18 KB) that match query for single-call multi-hop reasoning
            if want_multi_hop and len(txt) <= 18_000:
                kw_hits = sum(1 for k in set(keywords) if k in txt_low) + sum(2 for c in set(codes) if c in txt_low)
                if kw_hits >= 2:
                    compact_docs.append((kw_hits, fname, txt))

            # Split into page-preserving or paragraph-grouped blocks (~950 chars)
            blocks: list[tuple[Optional[int], str]] = []
            page_splits = re.split(r"===\s*Page\s+(\d+)\s+of\s+\d+\s*===", txt)
            if len(page_splits) >= 3:
                for i in range(1, len(page_splits), 2):
                    pg_num = int(page_splits[i])
                    pg_body = (page_splits[i + 1] if i + 1 < len(page_splits) else "").strip()
                    if pg_body:
                        blocks.append((pg_num, pg_body))
            else:
                lines = [ln for ln in txt.splitlines() if ln.strip()]
                buf: list[str] = []
                buf_len = 0
                for ln in lines:
                    # Start a fresh block on numbered directory headers or markdown headings
                    is_hdr = bool(re.match(r"^(#{1,3}\s+|\d{3}\s*[·.\-])", ln))
                    if is_hdr and buf and buf_len >= 220:
                        blocks.append((None, "\n".join(buf)))
                        buf = [ln]
                        buf_len = len(ln)
                    else:
                        buf.append(ln)
                        buf_len += len(ln) + 1
                        if buf_len >= 950:
                            blocks.append((None, "\n".join(buf)))
                            buf = []
                            buf_len = 0
                if buf:
                    blocks.append((None, "\n".join(buf)))

            for pg_num, blk in blocks:
                blk_low = blk.lower()
                blk_norm = re.sub(r"\s+", " ", blk_low)
                score = 0.0
                phrase_hit = False
                code_hit = False
                for c in set(codes):
                    if c in blk_norm:
                        score += 14.0
                        code_hit = True
                for ph in phrases:
                    if ph in blk_norm:
                        score += 12.0
                        phrase_hit = True
                matched_kws = [k for k in set(keywords) if k in blk_low]
                score += 2.5 * len(matched_kws)
                if score >= 7.5:
                    scored.append((
                        score,
                        {
                            "source": fname,
                            "page": pg_num,
                            "text": blk[:1800],
                            "strong": bool(phrase_hit or code_hit or len(matched_kws) >= 3),
                        },
                    ))

        out: list[dict[str, Any]] = []
        total_chars = 0
        budget = 11_500 if want_multi_hop else 5_500

        # For multi-hop queries on compact documents (e.g. full curriculum prerequisite chain), include full compact text first
        if compact_docs:
            compact_docs.sort(key=lambda x: -x[0])
            _, fname, full_txt = compact_docs[0]
            chunk = full_txt[:9500]
            out.append({"source": fname, "page": None, "text": chunk, "strong": True})
            total_chars += len(chunk)

        scored.sort(key=lambda x: -x[0])
        seen_sigs: set[str] = set()
        for _sc, item in scored:
            sig = f"{item['source']}:{item['page']}:{item['text'][:80]}"
            if sig in seen_sigs:
                continue
            if compact_docs and item["source"] == compact_docs[0][1]:
                continue
            if total_chars + len(item["text"]) > budget and out:
                continue
            seen_sigs.add(sig)
            out.append(item)
            total_chars += len(item["text"])
            if len(out) >= 5:
                break
        return out

    def _run_local_grounded_call(
        self,
        question: str,
        model: str,
        local_hits: list[dict[str, Any]],
    ) -> RAGResult:
        """Fast (~1-2s, low-token) grounded answer over exact verbatim local excerpts."""
        from google.genai import types

        client = self._get_client()
        excerpts = []
        citations: list[dict[str, Any]] = []
        for h in local_hits[:5]:
            pg_lbl = f", page {h['page']}" if h.get("page") else ""
            excerpts.append(f"[Source: {h['source']}{pg_lbl}]\n{h['text']}")
            citations.append({
                "source": str(h["source"]),
                "page": h.get("page"),
                "snippet": " ".join(str(h["text"]).split())[:240],
            })
        prompt = (
            "Answer the user's question accurately using ONLY the verbatim document excerpts below.\n"
            "Preserve exact addresses, phone/fax numbers, emails, codes, prerequisites, and figures verbatim. "
            "If the excerpts truly do not answer the question, reply with exactly 'NOT_FOUND_IN_DOCUMENTS'. "
            "Keep the answer clear and concise (2 to 4 sentences for voice) and cite filename and page.\n\n"
            + "\n\n".join(excerpts)
            + f"\n\nUser request: {question}"
        )
        cfg_kwargs: dict[str, Any] = {}
        try:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")
        except Exception:
            pass

        resp = call_with_retry(
            lambda: client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            ),
            max_attempts=2,
            base_delay=0.8,
            label=f"RAG.local_fallback({model})",
        )
        if self.token_tracker:
            self.token_tracker.record_usage_metadata(model, getattr(resp, "usage_metadata", None))
        text = (resp.text or "").strip()
        if not text or "NOT_FOUND_IN_DOCUMENTS" in text.upper():
            return RAGResult(found=False, answer="No supporting information was found in your reference documents.", citations=[], model_used=model)
        if citations:
            self.last_cited_source = citations[0]["source"]
        return RAGResult(found=True, answer=text, citations=citations, model_used=model)

    def _run_file_search_call(
        self,
        store_name: str,
        question: str,
        model: str,
        effort: str,
        metadata_filter_expr: Optional[str],
        known_files: list[str],
        local_hits: Optional[list[dict[str, Any]]] = None,
    ) -> RAGResult:
        from google.genai import types

        client = self._get_client()
        fs_kwargs: dict[str, Any] = {"file_search_store_names": [store_name]}
        if metadata_filter_expr:
            fs_kwargs["metadata_filter"] = metadata_filter_expr

        files_hint = ", ".join(known_files[:15])
        local_block = ""
        if local_hits:
            parts = []
            for h in local_hits[:4]:
                pg_lbl = f", page {h['page']}" if h.get("page") else ""
                parts.append(f"[Exact excerpt from {h['source']}{pg_lbl}]\n{h['text']}")
            local_block = (
                "\nVerified verbatim excerpts from enabled local documents (use together with File Search results):\n"
                + "\n\n".join(parts)
                + "\n"
            )

        prompt = (
            f"Available enabled reference documents: [{files_hint}].\n"
            "Answer the user's question or summary request thoroughly and accurately using ONLY the retrieved "
            "reference documents from the File Search store and any verified excerpts below. "
            "STRICT ENTITY & FACT RULES:\n"
            "- Match requested entity names, branch/store names, course codes, IDs, and numbers strictly. "
            "NEVER silently substitute a similarly named entity if the exact requested one is missing; if only a "
            "similarly named entry exists, state clearly that the exact entry was not found and mention the closest match.\n"
            "- Preserve exact addresses, phone/fax numbers, emails, codes, and numerical figures verbatim.\n"
            "- For multi-step chains (such as full prerequisite sequences), trace the COMPLETE chain end-to-end in one answer.\n"
            "- If the user asks to summarize 'the PDF' or 'the document' without a specific name, summarize the "
            "relevant enabled document(s).\n"
            "- Reply with exactly 'NOT_FOUND_IN_DOCUMENTS' ONLY if the question is truly unrelated to all enabled "
            "documents and no retrieved passage supports an answer.\n"
            "- Keep the answer clear, well-structured (2 to 4 concise sentences for voice), and cite filename and page/slide.\n"
            f"{local_block}\n"
            f"User request: {question}"
        )
        # Keep RAG thinking crisp (LOW by default; MEDIUM only when user selects HIGH) to cut latency & token burn
        eff_up = (effort or "MEDIUM").upper()
        rag_thinking = "MEDIUM" if eff_up == "HIGH" else "LOW"
        cfg_kwargs: dict[str, Any] = {
            "tools": [types.Tool(file_search=types.FileSearch(**fs_kwargs))],
        }
        try:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=rag_thinking)
        except Exception:
            pass
        try:
            cfg_kwargs["media_resolution"] = types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
        except Exception:
            pass

        resp = call_with_retry(
            lambda: client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            ),
            max_attempts=2,
            base_delay=1.0,
            label=f"RAG.query({model})",
        )
        if self.token_tracker:
            self.token_tracker.record_usage_metadata(model, getattr(resp, "usage_metadata", None))

        text = (resp.text or "").strip()
        citations: list[dict[str, Any]] = []
        cand = resp.candidates[0] if getattr(resp, "candidates", None) else None
        gm = getattr(cand, "grounding_metadata", None) if cand else None
        chunks = getattr(gm, "grounding_chunks", None) or []
        for ch in chunks:
            rc = getattr(ch, "retrieved_context", None)
            if rc is None:
                continue
            title = getattr(rc, "title", None) or getattr(rc, "uri", None) or "document"
            snippet = (getattr(rc, "text", None) or "").strip()
            page = getattr(rc, "page_number", None)
            citations.append({"source": str(title), "page": page, "snippet": snippet[:240]})

        if not citations and local_hits:
            for h in local_hits[:3]:
                citations.append({
                    "source": str(h["source"]),
                    "page": h.get("page"),
                    "snippet": " ".join(str(h["text"]).split())[:240],
                })

        if not text or "NOT_FOUND_IN_DOCUMENTS" in text.upper():
            return RAGResult(
                found=False,
                answer="No supporting information was found in your reference documents.",
                citations=[],
                model_used=model,
            )

        if citations:
            self.last_cited_source = citations[0]["source"]
        return RAGResult(found=True, answer=text, citations=citations, model_used=model)

    def query(
        self,
        question: str,
        model: str = "gemini-3.8-flash",
        effort: str = "MEDIUM",
        source_filter: str = "",
    ) -> RAGResult:
        """Runs a hybrid grounded File Search + exact-excerpt call honoring enabled toggles and fuzzy matching."""
        self._load_manifest()
        store_name = self.manifest.get("store_name")
        all_indexed_keys = list(self.manifest.get("files", {}).keys())
        disabled = self.get_disabled_set()
        enabled_rel_keys = [k for k in all_indexed_keys if k not in disabled]
        enabled_files = [Path(k).name for k in enabled_rel_keys]

        if not store_name or not all_indexed_keys:
            return RAGResult(
                found=False,
                answer="No documents are indexed in the knowledge base yet.",
                citations=[],
                model_used=model,
            )
        if not enabled_files:
            return RAGResult(
                found=False,
                answer="All reference documents are currently disabled in the Knowledge tab.",
                citations=[],
                model_used=model,
            )

        has_disabled = len(enabled_files) < len(all_indexed_keys)
        broad_filter = (
            " OR ".join(f'source_file="{fn.replace(chr(34), "")}"' for fn in enabled_files)
            if has_disabled
            else None
        )

        resolved_filter = self.resolve_source_filter(source_filter, allowed_names=enabled_files)
        if source_filter and resolved_filter:
            print(f"📚 [RAG]: Matched filter '{source_filter}' -> '{resolved_filter}'", flush=True)
            primary_filter = f'source_file="{resolved_filter.replace(chr(34), "")}"'
        else:
            if source_filter:
                print(
                    f"📚 [RAG]: Filter '{source_filter}' had no match among enabled docs; searching all {len(enabled_files)} enabled doc(s).",
                    flush=True,
                )
            primary_filter = broad_filter

        # Fast (<25ms, $0) local exact-phrase/code snippet lookup over enabled documents
        local_hits = self._find_local_exact_snippets(question, enabled_rel_keys, resolved_filter)
        strong_local = [h for h in local_hits if h.get("strong")]

        # If only 1 enabled file exists and user didn't give an exact filename, enrich generic queries with its name
        effective_q = question
        if len(enabled_files) == 1 and enabled_files[0].lower() not in question.lower():
            effective_q = f"{question} (Referencing enabled document: {enabled_files[0]})"

        try:
            res = self._run_file_search_call(
                store_name, effective_q, model, effort, primary_filter, enabled_files, local_hits=local_hits
            )
        except Exception as exc:
            if strong_local:
                print(f"⚠️ [RAG]: File Search error ({exc}); falling back to exact local excerpts.", flush=True)
                return self._run_local_grounded_call(question, model, strong_local)
            raise

        # If File Search missed an entity that exists verbatim locally, answer directly from local exact excerpts
        miss_markers = ("was not found", "not listed", "not found in the reference", "no exact")
        if strong_local and ((not res.found) or any(m in (res.answer or "").lower() for m in miss_markers)):
            print("📚 [RAG]: Verifying against exact local excerpts for high-precision recall...", flush=True)
            local_res = self._run_local_grounded_call(question, model, strong_local)
            if local_res.found:
                return local_res

        # Automatic retry across all enabled docs if a single-file filter yielded nothing
        if (not res.found) and resolved_filter is not None and primary_filter != broad_filter:
            print("📚 [RAG]: Retrying across all enabled documents for broad recall...", flush=True)
            broad_local = self._find_local_exact_snippets(question, enabled_rel_keys, None)
            res = self._run_file_search_call(
                store_name, effective_q, model, effort, broad_filter, enabled_files, local_hits=broad_local
            )
        return res


def _check_internet(host: str = "generativelanguage.googleapis.com", port: int = 443, timeout_s: float = 4.0) -> tuple[bool, str]:
    import socket
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True, "ok"
    except Exception as exc:
        return False, f"No internet connection (could not reach {host}: {exc})"


def _cli_main() -> None:
    import argparse
    from dotenv import load_dotenv

    base_dir = Path(__file__).resolve().parent.parent
    load_dotenv(base_dir / ".env")

    parser = argparse.ArgumentParser(description="Berry RAG standalone CLI indexer (works before starting Berry).")
    parser.add_argument("--sync", action="store_true", help="Index new/changed files in knowledge/ now")
    parser.add_argument("--delete", type=str, default="", help="Delete a document from knowledge/ and File Search")
    parser.add_argument("--json", action="store_true", help="Output structured JSON summary")
    args = parser.parse_args()

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
    kb_dir = base_dir / "knowledge"
    indexer = RAGIndexer(knowledge_dir=kb_dir, api_key=api_key)

    if args.delete:
        online, _ = _check_internet(timeout_s=2.5)
        if not online:
            indexer.api_key = ""
        res = indexer.delete_document(args.delete)
        if args.json:
            print(json.dumps(res))
        else:
            print(res)
        return

    if args.sync:
        if not api_key:
            out = {"ok": False, "offline": False, "error": "GEMINI_API_KEY is missing in .env."}
            print(json.dumps(out) if args.json else out["error"])
            raise SystemExit(2)
        online, msg = _check_internet()
        if not online:
            out = {"ok": False, "offline": True, "error": msg}
            print(json.dumps(out) if args.json else msg)
            raise SystemExit(3)
        summary = indexer.sync_now()
        ok = summary.get("failed", 0) == 0 and not summary.get("errors")
        out = {"ok": ok, "offline": False, **summary}
        print(json.dumps(out) if args.json else out)
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    _cli_main()
