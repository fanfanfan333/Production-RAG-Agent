"""Release gate: real Docling must parse without a native-parser fallback."""
import io
import os
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.getenv("RUN_REAL_VLM") != "1", reason="real model release gate")


def test_docling_pdf_and_native_table(monkeypatch):
    import fitz
    from docx import Document
    from app.config import get_settings
    from app.services.structure.providers import DoclingProvider

    pdf = fitz.open()
    for text in ("ABX-300 rated power: 3200 watts.", "Replace the filter every 90 days."):
        pdf.new_page().insert_text((50, 80), text)
    photo = Path(__file__).resolve().parents[2] / "_doc_photo_fixtures/t0_clean_fullpage.png"
    assert photo.exists(), "complex scanned-page fixture is missing"
    pdf.new_page().insert_image(fitz.Rect(30, 30, 570, 440), filename=str(photo))
    provider = DoclingProvider(get_settings())
    result = provider.parse(pdf.tobytes(), "model-gate.pdf")
    assert result is not None, "Docling failed; model cache must be ready before release"
    assert result.page_count == 3
    assert "3200" in result.markdown and "90 days" in result.markdown
    assert "33500" in result.markdown, "the scanned table page was lost"
    assert result.page_for_offset(result.markdown.index("33500")) == 3
    for value in ("2460", "1810"):
        assert value in result.markdown, f"scanned table lost a key cell: {value}"
    scanned = result.markdown.splitlines()
    rows = [[c.strip() for c in line.strip()[1:-1].split("|")]
            for line in scanned if line.strip().startswith("|") and line.strip().endswith("|")]
    assert rows[0] in (["指标", "2023年", "2024年", "同比"], ["Metric", "2023", "2024", "YoY"]), rows
    for row in rows[2:]:
        assert len(row) == 4, row
    assert tuple(rows[2][1:]) == ("30240", "33500", "+10.8%"), rows[2]
    assert tuple(rows[3][1:]) == ("2180", "2460", "+12.8%"), rows[3]
    assert tuple(rows[4][1:]) == ("24.1%", "25.0%", "+0.9pp"), rows[4]
    assert tuple(rows[5][1:]) == ("1520", "1810", "+19.1%"), rows[5]
    from app.services.chunker import build_chunks
    from app.services.nodes.context_builder import build_context
    from app.services.nodes.document_summary_node import build_single_doc_messages
    from app.services.retrieval_service import RetrievedChunk

    chunks = build_chunks(result.markdown, document_id="synthetic", min_chunk_size=10,
                          max_chunk_size=1000, chunk_overlap=0,
                          page_resolver=result.page_for_offset,
                          page_boundaries=[p.char_start for p in result.page_marks])
    scanned_chunk = next(c for c in chunks if "33500" in c.text)
    assert scanned_chunk.page_number == 3 and scanned_chunk.content_type == "table"
    evidence = build_context([RetrievedChunk(
        document_id="synthetic", filename="model-gate.pdf", page_number=scanned_chunk.page_number,
        chunk_index=0, score=.9, content_type="table", text=scanned_chunk.text,
    )], expand_parent=False)
    assert evidence.sources[0]["page_number"] == 3
    assert "| 30240 | 33500 | +10.8% |" in evidence.context
    summary_prompt = build_single_doc_messages(
        "总结收入", {"filename": "model-gate.pdf", "digest": scanned_chunk.text}
    )[1].content
    assert "| 30240 | 33500 | +10.8% |" in summary_prompt
    # Controlled failure of the optional second reading: real Docling still
    # runs, but ambiguous scan numbers must not fall back to its raw Markdown.
    from app.services.structure import scan_table
    with monkeypatch.context() as failure:
        failure.setattr(scan_table, "recover_scanned_table", lambda *args: None)
        withheld = provider.parse(pdf.tobytes(), "unverified-scan.pdf")
    assert withheld is not None and withheld.scanned_table_pages == {3}
    assert scan_table.REVIEW_NOTICE in withheld.markdown and withheld.page_count == 3
    assert "3200" in withheld.markdown and "90 days" in withheld.markdown
    assert all(value not in withheld.markdown for value in ("33500", "2460", "1810", "+10.8%"))
    pdf.close()

    doc = Document()
    table = doc.add_table(rows=4, cols=3)
    table.cell(0, 0).merge(table.cell(1, 0)).text = "Metric"
    table.cell(0, 1).merge(table.cell(0, 2)).text = "FY2024"
    table.cell(1, 1).text, table.cell(1, 2).text = "Value", "Unit"
    for row, values in ((2, ("Revenue", "33500", "CNY 10k")), (3, ("Profit", "2460", "CNY 10k"))):
        for column, value in enumerate(values):
            table.cell(row, column).text = value
    content = io.BytesIO()
    doc.save(content)
    result = provider.parse(content.getvalue(), "native-table.docx")
    assert result is not None
    assert "Revenue" in result.markdown and "33500" in result.markdown
    for metric, value in (("Revenue", "33500"), ("Profit", "2460")):
        assert re.search(rf"\|\s*{metric}\s*\|\s*{value}\s*\|\s*CNY 10k\s*\|", result.markdown), "merged header shifted a data cell or its unit"
