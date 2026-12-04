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


def test_isolated_libreoffice_profile_and_vector_diagram_rasterization(monkeypatch):
    import shutil
    import subprocess
    import pymupdf as fitz
    from rag.preprocessor import convert_office_to_pdf, extract_pdf_images

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 1. Verify isolated UserInstallation flag is passed to headless LibreOffice
        captured_cmds = []

        def _fake_run(cmd, **kwargs):
            captured_cmds.append(list(cmd))
            out_dir = Path(cmd[cmd.index("--outdir") + 1])
            src = Path(cmd[-1])
            (out_dir / f"{src.stem}.pdf").write_bytes(b"%PDF-1.4\n")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/libreoffice" if name == "libreoffice" else None)
        monkeypatch.setattr(subprocess, "run", _fake_run)

        fake_docx = td_p / "memo.docx"
        fake_docx.write_bytes(b"PK\x03\x04")
        pdf_out = convert_office_to_pdf(fake_docx, td_p / "cache")
        assert pdf_out is not None and pdf_out.exists()
        assert captured_cmds and any(a.startswith("-env:UserInstallation=file://") for a in captured_cmds[0])

        # 2. Vector-only landscape diagram PDF (0 raster images, >=40 drawings) -> rasterized JPEG artifact
        diag_pdf = td_p / "diagram.pdf"
        doc = fitz.open()
        page = doc.new_page(width=1000, height=700)
        page.insert_text((40, 40), "Synthetic Architecture Diagram")
        for i in range(48):
            x = 40 + (i % 8) * 110
            y = 80 + (i // 8) * 90
            page.draw_rect(fitz.Rect(x, y, x + 90, y + 50), color=(0.1, 0.2, 0.6))
        doc.save(str(diag_pdf))
        doc.close()

        arts = extract_pdf_images(diag_pdf, "diagram.pdf", td_p / "img_cache")
        assert len(arts) == 1
        assert arts[0].mime_type == "image/jpeg"
        assert arts[0].metadata["source_file"] == "diagram.pdf"
        assert arts[0].metadata["page_or_slide"] == 1
        assert arts[0].metadata["is_extracted_image"] == "true"


def test_xlsx_formula_recalc_detection_and_markdown_digest():
    import openpyxl
    from rag.preprocessor import preprocess_file, xlsx_needs_recalc

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        wb_path = td_p / "budget.xlsx"
        wb = openpyxl.Workbook()
        ws_sum = wb.active
        ws_sum.title = "Summary"
        ws_sum.append(["Metric", "Value"])
        ws_sum.append(["Total Amount", "=SUM(Items!B2:B4)"])
        ws_sum.append(["Item Count", "=COUNTA(Items!A2:A4)"])

        ws_data = wb.create_sheet("Items")
        ws_data.append(["Item", "Amount"])
        ws_data.append(["Widget A", 10])
        ws_data.append(["Widget B", 20])
        ws_data.append(["Widget C", 30])
        wb.save(wb_path)

        # Fresh openpyxl formula workbook has None cached values -> needs recalc
        assert xlsx_needs_recalc(wb_path) is True

        arts = preprocess_file(wb_path, td_p / ".cache", extract_images=False)
        assert len(arts) == 1
        assert arts[0].mime_type == "text/markdown"
        digest = arts[0].upload_path.read_text(encoding="utf-8")
        assert "Workbook: budget.xlsx" in digest
        assert "## Sheet: Summary" in digest
        assert "## Sheet: Items" in digest
        # If LibreOffice is installed, formula values are evaluated (60 and 3)
        import shutil
        if shutil.which("libreoffice"):
            assert "60" in digest
            assert "3" in digest


def test_analyze_table_fuzzy_sheets_banner_search_top_n_and_join():
    import openpyxl

    kb = BASE_DIR / "knowledge"
    kb.mkdir(exist_ok=True)
    xl_a = kb / "_pytest_alpha_catalog.xlsx"
    xl_b = kb / "_pytest_beta_catalog.xlsx"
    try:
        wb_a = openpyxl.Workbook()
        ws_info = wb_a.active
        ws_info.title = "Overview"
        ws_info.append(["Alpha Store Report"])
        ws_info.append(["Generated for automated test"])
        ws_info.append(["SKU", "Product", "Category", "Price"])
        ws_info.append(["A1", "Sparkling Water", "Drinks", 25.0])
        ws_info.append(["A2", "Dark Chocolate", "Snacks", 95.5])
        ws_info.append(["A3", "Green Tea", "Drinks", 40.0])

        ws_kpi = wb_a.create_sheet("KPI")
        ws_kpi.append(["Metric", "Total"])
        ws_kpi.append(["Total Price", "=SUM(Overview!D4:D6)"])
        wb_a.save(xl_a)

        wb_b = openpyxl.Workbook()
        ws_b = wb_b.active
        ws_b.title = "Catalog"
        ws_b.append(["Product", "RivalPrice"])
        ws_b.append(["Sparkling Water", 27.0])
        ws_b.append(["Green Tea", 38.0])
        wb_b.save(xl_b)

        ctx = ToolContext()

        # 1. Fuzzy filename & sheets listing
        out_sheets = analyze_table(ctx, "pytest alpha catalog", operation="sheets")
        assert "Overview" in out_sheets and "KPI" in out_sheets

        # 2. Banner-row header detection & top_n ranking
        out_top = analyze_table(ctx, "_pytest_alpha_catalog.xlsx", operation="top_n", column="Price", sheet_name="overview")
        assert "Dark Chocolate" in out_top and "95.5" in out_top

        # 3. Case-insensitive substring search
        out_search = analyze_table(ctx, "_pytest_alpha_catalog.xlsx", operation="search", filter_expr="sparkling", sheet_name="Overview")
        assert "Matched 1 rows" in out_search and "Sparkling Water" in out_search

        # 4. Groupby count & value_counts
        out_gc = analyze_table(ctx, "_pytest_alpha_catalog.xlsx", operation="groupby_count", group_by="Category", sheet_name="Overview")
        assert "'Drinks': 2" in out_gc

        # 5. Cross-workbook join with explicit join_sheet_name
        out_join = analyze_table(
            ctx,
            "_pytest_alpha_catalog.xlsx",
            operation="join",
            sheet_name="Overview",
            join_filename="_pytest_beta_catalog.xlsx",
            join_sheet_name="Catalog",
            join_on="Product",
            join_how="inner",
        )
        assert "2 rows" in out_join
        assert "Sparkling Water" in out_join

        # 6. Formula inspection & IPC Chat "Source" citation publishing for CSV/XLSX
        published = []

        class _FakeIPC:
            def publish_event(self, ev_type, payload):
                published.append((ev_type, payload))

        ctx_ipc = ToolContext(ipc_server=_FakeIPC())
        out_formulas = analyze_table(ctx_ipc, "_pytest_alpha_catalog.xlsx", operation="formulas", sheet_name="KPI")
        assert "=SUM(Overview!D4:D6)" in out_formulas
        assert any(
            ev == "citations" and p["citations"][0]["source"] == "_pytest_alpha_catalog.xlsx"
            for ev, p in published
        )

        # 7. Compact sheet summary returns ALL key-value rows + inline formula tag (not truncated at 3)
        out_kpi = analyze_table(ctx_ipc, "_pytest_alpha_catalog.xlsx", operation="summary", sheet_name="KPI")
        assert "Total Price" in out_kpi
        assert "[=SUM(Overview!D4:D6)]" in out_kpi
    finally:
        xl_a.unlink(missing_ok=True)
        xl_b.unlink(missing_ok=True)


def test_rag_hybrid_local_exact_fallback_and_multi_hop_snippets():
    with tempfile.TemporaryDirectory() as td:
        kb = Path(td) / "knowledge"
        kb.mkdir()
        directory = kb / "store_directory.txt"
        entries = []
        for i in range(1, 51):
            entries.append(
                f"{i:03d} · Sample Mart Branch {i} [BR-{1000+i}]\n"
                f"Address: {i}00 Main St., District {i}\n"
                f"Contacts: Phone (02) 800-{1000+i}\n"
            )
        entries[24] = (
            "025 · Sample Mart Harbor Park [BR-9925]\n"
            "Address: 123 Pine St., North District\n"
            "Contacts: Phone (02) 555-0199 · Mobile +63 917 555 0199\n"
        )
        directory.write_text("\n".join(entries), encoding="utf-8")

        fake = _FakeFileSearchClient()
        # Simulate File Search missing the needle on call 1, then answering accurately on local grounded fallback
        call_prompts = []

        class _HybridModels:
            def generate_content(self, *, model, contents, config):
                call_prompts.append(str(contents))
                if getattr(config, "tools", None):
                    # File Search call claims not found
                    gm = SimpleNamespace(grounding_chunks=[])
                    return SimpleNamespace(
                        text="The exact entry Harbor Park was not found in the reference documents.",
                        candidates=[SimpleNamespace(grounding_metadata=gm)],
                        usage_metadata=None,
                    )
                # Direct local-excerpt fallback receives the verbatim Harbor Park block
                assert "123 Pine St." in str(contents)
                return SimpleNamespace(
                    text="Sample Mart Harbor Park [BR-9925] is at 123 Pine St., Phone (02) 555-0199.",
                    candidates=[SimpleNamespace(grounding_metadata=None)],
                    usage_metadata=None,
                )

        fake.models = _HybridModels()
        indexer = RAGIndexer(knowledge_dir=kb, api_key="mock", client_override=fake)
        indexer.sync_now()

        res = indexer.query("Where is Sample Mart Harbor Park located and their contacts?")
        assert res.found is True
        assert "123 Pine St." in res.answer
        assert len(call_prompts) == 2  # File Search + automatic local-excerpt verification fallback
        assert res.citations and res.citations[0]["source"] == "store_directory.txt"
