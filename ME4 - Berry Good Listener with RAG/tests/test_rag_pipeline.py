#!/usr/bin/env python3
"""Unit & Sample-Corpus Tests for Phase 4: RAG File Search, Preprocessing, Safe ZIP, and analyze_table."""

from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from rag.indexer import RAGIndexer, RAGResult
from rag.preprocessor import preprocess_file, safe_extract_zip
from tools.rag_tools import analyze_table, list_documents, search_documents
from tools.registry import ToolContext


class _FakeFileSearchClient:
    """In-memory mock of google-genai File Search APIs for deterministic citation & diff testing."""

    def __init__(self):
        self.stores = {}
        self.uploads = []
        self.deletes = []
        self._doc_seq = 0
        self.next_answer = "Per lecture1.pdf, page 3, gradient descent updates weights using the negative gradient."
        self.next_chunks = [
            SimpleNamespace(
                retrieved_context=SimpleNamespace(
                    title="lecture1.pdf",
                    page_number=3,
                    text="Gradient descent updates weights using the negative gradient.",
                )
            )
        ]

        outer = self

        class _Docs:
            def delete(self, *, name, config=None):
                outer.deletes.append(name)

        class _Stores:
            documents = _Docs()

            def create(self, *, config):
                s = SimpleNamespace(name="fileSearchStores/mock-store-1", config=config)
                outer.stores[s.name] = s
                return s

            def get(self, *, name):
                if name not in outer.stores:
                    raise KeyError(name)
                return outer.stores[name]

            def upload_to_file_search_store(self, *, file_search_store_name, file, config):
                outer._doc_seq += 1
                dn = f"{file_search_store_name}/documents/doc-{outer._doc_seq}"
                outer.uploads.append((file, config))
                return SimpleNamespace(done=True, response=SimpleNamespace(document_name=dn), name=dn)

        class _Models:
            def generate_content(self, *, model, contents, config):
                gm = SimpleNamespace(grounding_chunks=outer.next_chunks)
                cand = SimpleNamespace(grounding_metadata=gm)
                return SimpleNamespace(text=outer.next_answer, candidates=[cand], usage_metadata=None)

        self.file_search_stores = _Stores()
        self.models = _Models()


def test_safe_zip_blocks_traversal_and_extracts_valid():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Malicious zip-slip archive
        bad_zip = td_p / "evil.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("../../outside.txt", "pwned")
        with pytest.raises(ValueError, match="traversal"):
            safe_extract_zip(bad_zip, td_p / "out")

        # Valid archive
        good_zip = td_p / "notes.zip"
        with zipfile.ZipFile(good_zip, "w") as zf:
            zf.writestr("week1/notes.md", "# Week 1\nTransformers use self-attention.")
        extracted = safe_extract_zip(good_zip, td_p / "out2")
        assert len(extracted) == 1
        assert extracted[0].name == "notes.md"


def test_rag_manifest_incremental_sync_and_citations():
    with tempfile.TemporaryDirectory() as td:
        kb = Path(td) / "knowledge"
        kb.mkdir()
        f1 = kb / "lecture1.md"
        f1.write_text("# Lecture 1\nGradient descent minimizes loss.\n", encoding="utf-8")

        fake = _FakeFileSearchClient()
        indexer = RAGIndexer(knowledge_dir=kb, api_key="mock", client_override=fake)

        # 1. Initial sync uploads f1 once with gemini-embedding-2 store
        s1 = indexer.sync_now()
        assert s1["uploaded"] == 1
        assert fake.stores["fileSearchStores/mock-store-1"].config["embedding_model"] == "models/gemini-embedding-2"
        assert len(fake.uploads) == 1

        # 2. Second sync with unchanged file -> 0 uploads
        s2 = indexer.sync_now()
        assert s2["uploaded"] == 0 and s2["skipped"] == 1

        # 3. Modify file -> deletes prior doc BEFORE re-uploading
        f1.write_text("# Lecture 1 (v2)\nAdam combines momentum and RMSProp.\n", encoding="utf-8")
        s3 = indexer.sync_now()
        assert s3["uploaded"] == 1
        assert len(fake.deletes) == 1

        # 4. List documents & fuzzy source_filter resolution (handles voice STT typos)
        ctx = ToolContext(rag_engine=indexer)
        listed = list_documents(ctx)
        assert "lecture1.md" in listed
        assert indexer.resolve_source_filter("lektur_1.md") == "lecture1.md"

        # 5. Query with citations
        ans = search_documents(ctx, "How does gradient descent work?")
        assert "lecture1.pdf, page 3" in ans
        assert "From Reference Documents" in ans

        # 6. Out-of-corpus query triggers explicit web_search fallback instruction
        fake.next_answer = "NOT_FOUND_IN_DOCUMENTS"
        fake.next_chunks = []
        ans_miss = search_documents(ctx, "Who won yesterday's basketball game?")
        assert "NOT FOUND IN DOCUMENTS" in ans_miss
        assert "web_search" in ans_miss

        # 7. Per-document enable/disable toggle and permanent delete
        indexer.set_doc_enabled("lecture1.md", False)
        listed_dis = list_documents(ctx)
        assert "DISABLED" in listed_dis and "0 enabled" in listed_dis
        res_dis = indexer.query("What is Adam?")
        assert not res_dis.found and "disabled" in res_dis.answer.lower()

        indexer.set_doc_enabled("lecture1.md", True)
        del_res = indexer.delete_document("lecture1.md")
        assert del_res["ok"] and not f1.exists()
        assert "lecture1.md" not in indexer.manifest["files"]


def test_csv_uses_text_plain_mime_for_file_search():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "metrics.csv"
        p.write_text("a,b\n1,2\n", encoding="utf-8")
        arts = preprocess_file(p, Path(td) / ".cache", extract_images=False)
        assert len(arts) == 1
        assert arts[0].mime_type == "text/plain"


def test_settings_reset_defaults():
    from core.settings import BerrySettings, SettingsManager

    with tempfile.TemporaryDirectory() as td:
        mgr = SettingsManager(Path(td) / "settings.json")
        mgr.update({"rag_model": "gemini-4-hydrogen", "maps_grounding": True, "lcd_pages": [4, 5]})
        assert mgr.current.rag_model == "gemini-4-hydrogen"
        assert mgr.current.maps_grounding is True

        mgr.reset_defaults()
        defaults = BerrySettings()
        assert mgr.current.rag_model == defaults.rag_model
        assert mgr.current.maps_grounding == defaults.maps_grounding
        assert mgr.current.lcd_pages == defaults.lcd_pages


def test_analyze_table_exact_math_and_citations():
    kb = BASE_DIR / "knowledge"
    kb.mkdir(exist_ok=True)
    sample_csv = kb / "_pytest_sales.csv"
    sample_xlsx = kb / "_pytest_sales.xlsx"
    try:
        df = pd.DataFrame({
            "Region": ["NCR", "NCR", "Cebu", "Davao"],
            "Sales": [100, 250, 150, 200],
        })
        df.to_csv(sample_csv, index=False)
        df.to_excel(sample_xlsx, index=False, sheet_name="Q4")

        ctx = ToolContext()
        out_sum = analyze_table(ctx, "_pytest_sales.csv", operation="sum", column="Sales", filter_expr="Region == 'NCR'")
        assert "350" in out_sum
        assert "_pytest_sales.csv" in out_sum
        assert "rows 2-3" in out_sum

        out_xl = analyze_table(ctx, "_pytest_sales.xlsx", operation="groupby_sum", column="Sales", group_by="Region", sheet_name="Q4")
        assert "sheet='Q4'" in out_xl
        assert "350" in out_xl

        # Traversal rejected
        bad = analyze_table(ctx, "../.env", operation="summary")
        assert "Table error" in bad
    finally:
        sample_csv.unlink(missing_ok=True)
        sample_xlsx.unlink(missing_ok=True)
