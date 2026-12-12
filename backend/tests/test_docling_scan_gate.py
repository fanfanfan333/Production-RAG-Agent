"""Deterministic failure and evidence controls for the scan-table recovery guard."""
import numpy as np

from app.services.structure.scan_table import _numeric_tokens, _rules, mark_scanned_table_images


def test_grid_requires_visible_intersecting_lines():
    dark = np.zeros((180, 220), dtype=bool)
    for y in (8, 64, 120, 170):
        dark[y, 8:211] = True
    for x in (8, 70, 140, 210):
        dark[8:171, x] = True
    assert _rules(dark) == ([8, 64, 120, 170], [8, 70, 140, 210])
    assert _rules(dark[:, ::4]) is None
    dark[120, :] = False
    dark[8:171, (8, 70, 140, 210)] = False
    assert _rules(dark) is None


def test_synthetic_duplicate_scan_values_hidden_from_context_and_citations():
    from app.services.nodes.context_builder import build_context
    from app.services.parsers.base import ExtractedImage
    from app.services.retrieval_service import RetrievedChunk

    original = "| Revenue | 30240 33500+10.8% |"
    img = ExtractedImage(image_id="scan", page_number=3, structured_content=original)
    unaffected = ExtractedImage(image_id="native", page_number=2)
    mark_scanned_table_images([img, unaffected], {3})
    assert img.manual_review and img.structured_content == original
    assert not unaffected.manual_review
    chunk = RetrievedChunk("d", "scan.pdf", 3, 0, img.searchable_text, .95,
                           content_type="table", manual_review=img.manual_review,
                           analyze_fusion=img.analyze_fusion)
    evidence = build_context([chunk], expand_parent=False)
    assert "待复核" in evidence.context
    assert "33500" not in evidence.context
    assert "33500" not in evidence.sources[0]["text_snippet"]
    assert evidence.sources[0]["page_number"] == 3


def test_numeric_comparison_distinguishes_sign_currency_and_units():
    assert _numeric_tokens("−１０．８％") == ["-10.8%"]
    assert _numeric_tokens("+10.8%") != _numeric_tokens("−10.8%")
    assert _numeric_tokens("¥ 100") != _numeric_tokens("$100")
    assert _numeric_tokens("3千元") != _numeric_tokens("3万元")
    assert _numeric_tokens("2023年2024年同比") == ["2023年", "2024年"]


def test_page_number_does_not_bypass_scan_review(monkeypatch):
    from types import SimpleNamespace
    import fitz
    from _module_skip import skip_if_host_shimmed
    from app.config import get_settings
    from app.services.image_understanding.engines.docling_engine import DoclingEngine
    from app.services.structure import providers, scan_table

    skip_if_host_shimmed("fitz")
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 24), "Page 1")
        page.insert_text((50, 350), "Native 317")
        image = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 100), False)
        image.clear_with(255)
        page.insert_image(fitz.Rect(40, 100, 240, 200), pixmap=image)
        data = pdf.tobytes()

    def table(top, text):
        bbox = SimpleNamespace(to_top_left_origin=lambda height: SimpleNamespace(
            as_tuple=lambda: (40, top, 240, top + 100)))
        return SimpleNamespace(prov=[SimpleNamespace(page_no=1, bbox=bbox)], text=text)

    nodes = [table(100, "Unverified 33500"), table(300, "Native 317")]
    doc = SimpleNamespace(iterate_items=lambda: nodes)
    converter = SimpleNamespace(convert=lambda path: SimpleNamespace(document=doc))
    monkeypatch.setattr(DoclingEngine, "_get_converter", lambda self: converter)
    monkeypatch.setattr(providers, "_is_docling_table_item", lambda node: True)
    monkeypatch.setattr(providers, "_docling_markdown", lambda node, doc: node.text)
    monkeypatch.setattr(scan_table, "recover_scanned_table", lambda *args: None)
    result = providers.DoclingProvider(get_settings()).parse(data, "mixed.pdf")
    assert result.scanned_table_pages == {1}
    assert scan_table.REVIEW_NOTICE in result.markdown and "33500" not in result.markdown
    assert "Native 317" in result.markdown
