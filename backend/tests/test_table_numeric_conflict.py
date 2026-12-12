import pytest
import asyncio

from app.services.image_understanding.dual_channel import ChannelResult, fuse_channels
from app.services.image_understanding.engines.base import EngineOutput
from app.services.image_understanding.quality import QualityReport
from app.services.parsers.base import ExtractedImage


@pytest.mark.parametrize("left,right,conflict", [
    ("+0.9pp", "+0.9pr", True), ("+10.8%", "10.8%", True),
    ("33500", "", True), ("33500", "33500", False),
    ("3万元", "3亿元", True), ("3 万元", "3 元", True),
    ("¥100", "$100", True), ("−10.8％", "10.8%", True),
    ("−１０．８％", "-10.8%", False), ("3 MW", "3 mW", True),
])
def test_table_agreement_requires_matching_numbers_and_units(left, right, conflict):
    sides = [ChannelResult(name, EngineOutput(text=f"| change | {value} |", confidence=0.9, ok=True), QualityReport(ok=True, score=1.0)) for name, value in (("ocr", left), ("vlm", right))]
    result = fuse_channels("table", sides)
    assert result.numeric_conflict is conflict
    assert result.agreed is not conflict


def test_conflicting_table_warns_answer_and_summary_consumers():
    image = ExtractedImage(image_id="test", page_number=1, structured_content="| change | +0.9pr |", analyze_fusion={"numeric_conflict": True})
    assert "不能据此确定数值" in image.searchable_text
    assert "+0.9pr" in image.searchable_text


def test_identical_numbers_in_different_columns_are_not_agreement():
    sides = [ChannelResult(name, EngineOutput(text=text, confidence=.9, ok=True), QualityReport(ok=True, score=1)) for name, text in (("ocr", "| Revenue | 30240 | 33500 |"), ("vlm", "| Revenue | 33500 | 30240 |"))]
    assert fuse_channels("table", sides).numeric_conflict


@pytest.mark.parametrize("left,right", [
    ("| Sales | 12 | 13", "| Sales | 18 | 19"),
    ("Sales | 12 | 13", "Sales | 18 | 19"),
    ("| Revenue | 17 |\n| Profit | |", "| Revenue | |\n| Profit | 17 |"),
])
def test_table_conflicts_preserve_row_position_and_optional_borders(left, right):
    sides = [ChannelResult(name, EngineOutput(text=text, confidence=.9, ok=True),
                           QualityReport(ok=True, score=1))
             for name, text in (("ocr", left), ("vlm", right))]
    assert fuse_channels("table", sides).numeric_conflict


def test_review_warning_survives_context_compression(monkeypatch):
    from app.config import Settings
    from app.services.nodes import context_builder as plain
    from app.services.nodes import multimodal_context_node as multimodal
    from app.services.retrieval_service import RetrievedChunk

    settings = Settings(_env_file=None, POSTGRES_PASSWORD="test-only", CONTEXT_COMPRESSION_ENABLED=True, CONTEXT_PER_SOURCE_CHARS=100)
    monkeypatch.setattr(plain, "get_settings", lambda: settings)
    monkeypatch.setattr(multimodal, "get_settings", lambda: settings)
    monkeypatch.setattr(plain, "compress_text", lambda *args: "compressed table")
    monkeypatch.setattr(multimodal, "compress_text", lambda *args: "compressed table")
    chunk = RetrievedChunk(document_id="d", filename="table.pdf", page_number=1, chunk_index=0, text="table " * 2000, score=.9, content_type="table", manual_review=True, analyze_fusion={"numeric_conflict": True})
    trusted = RetrievedChunk(document_id="d", filename="table.pdf", page_number=1, chunk_index=1, text="verified table " * 2000, score=.9)
    for built in (plain.build_context([chunk, trusted], query="table"), asyncio.run(multimodal.build_multimodal_context([chunk, trusted], "table", enable_images=False))):
        assert "不能据此确定数值" in built.context
        assert "compressed table" in built.context
        assert built.sources[0]["manual_review"]


def test_summary_warning_is_visible_even_when_model_omits_it(monkeypatch):
    from app.services import master_graph as graph

    async def answer(*args):
        return "核心主题：经营数据汇总。"

    monkeypatch.setattr(graph, "build_summary_llm", lambda **kwargs: object())
    monkeypatch.setattr(graph, "_stream_llm_answer", answer)
    emitted = []
    monkeypatch.setattr(graph, "emit_text", emitted.append)
    result = asyncio.run(graph._summarize_node({"query": "总结", "digests": [{"filename": "table.pdf", "warnings": ["表格数字存在分歧，请核对原文"]}]}))
    assert "核对原文" in result["answer"]
    assert any("核对原文" in text for text in emitted)


@pytest.mark.parametrize("review", [True, False])
def test_qa_warning_is_visible_even_when_model_omits_it(monkeypatch, review):
    from app.services import master_graph as graph

    async def answer(*args):
        return "营业收入为 33500。"

    monkeypatch.setattr(graph, "_build_streaming_llm", lambda settings: object())
    monkeypatch.setattr(graph, "_stream_llm_answer", answer)
    emitted = []
    monkeypatch.setattr(graph, "emit_text", emitted.append)
    result = asyncio.run(graph._generate_node({"query": "营业收入", "history_messages": [], "multimodal_context": "visible table", "sources": [{"manual_review": review}]}))
    assert ("核对原文" in result["answer"]) is review
    assert bool(emitted) is review


@pytest.mark.parametrize("review", [True, False])
def test_legacy_stream_does_not_drop_deterministic_review_notice(review):
    from types import SimpleNamespace
    from app.services.rag_graph import _stream_graph_events

    class Graph:
        async def astream_events(self, *args, **kwargs):
            yield {"event": "on_chat_model_stream", "data": {"chunk": SimpleNamespace(content="33500", additional_kwargs={})}}
            yield {"event": "on_chain_end", "name": "generate", "data": {"output": {"answer": "33500" + ("\n\n> 图片识别结果需复核，请核对原文。" if review else "")}}}

    async def collect():
        return [event async for event in _stream_graph_events(Graph(), {"conversation_id": "test"}, sources_node="retrieve")]

    events = asyncio.run(collect())
    assert ("核对原文" in "".join(e["content"] for e in events if e["type"] == "chunk")) is review
    assert sum(e["type"] == "chunk" for e in events) == (2 if review else 1)
    assert events[-1]["type"] == "done"


@pytest.mark.parametrize("review", [True, False])
def test_legacy_qa_warning_is_visible_even_when_model_omits_it(monkeypatch, review):
    from app.services import rag_graph as graph
    from app.services.retrieval_service import RetrievedChunk

    async def answer(*args):
        return "营业收入为 33500。"

    monkeypatch.setattr(graph, "_build_llm", lambda settings: object())
    monkeypatch.setattr(graph, "_stream_llm_answer", answer)
    chunk = RetrievedChunk(document_id="d", filename="table.pdf", page_number=1, chunk_index=0, text="33500", score=.9, manual_review=review)
    result = asyncio.run(graph._generate_node({"query": "营业收入", "history_messages": [], "chunks": [chunk]}))
    assert ("核对原文" in result["answer"]) is review


def test_summary_generation_has_a_finite_token_budget(monkeypatch):
    from app.services.nodes import document_summary_node as node
    monkeypatch.setattr(node, "ChatOllama", lambda **kwargs: kwargs)
    llm = node.build_summary_llm(reasoning=False)
    assert llm["num_predict"] == 1024 and llm["reasoning"] is False


@pytest.mark.parametrize("alternative, expected_channel", [
    ("| Metric | 2023 | 2024 |\n| --- | --- | --- |\n| Revenue | 30240 | 33500 |\n| Net | 2180 | 2460 |", "vlm"),
    ("| Metric | 2023 | 2025 |\n| --- | --- | --- |\n| Revenue | 30240 | 33500 |\n| Net | 2180 | 2460 |", "ocr"),
    ("| Metric | 2023 | 2024 |\n| --- | --- | --- |\n| Revenue | 30240 | 33500 |\n| Net | 2180 | 2460 |\n| Unmatched | 400 | 500 |", "ocr"),
])
def test_review_presentation_can_prefer_complete_matching_grid(alternative, expected_channel):
    ocr = "| Metric | 2023 | 2024 |\n|---|---|---|\n| | B0240 | R3500 |\n| | | |\n| Net | 2180 | 2460 |"
    sides = [
        ChannelResult(name, EngineOutput(text=text, confidence=confidence, ok=True),
                      QualityReport(ok=True, score=1))
        for name, text, confidence in (("ocr", ocr, .85), ("vlm", alternative, .75))
    ]
    result = fuse_channels("table", sides)
    assert result.chosen == expected_channel
    assert result.text == (alternative if expected_channel == "vlm" else ocr)
    assert result.numeric_conflict
    assert not result.agreed


def test_same_number_moved_to_an_adjacent_empty_cell_is_detected():
    sides = [
        ChannelResult(name, EngineOutput(text=text, confidence=.85, ok=True),
                      QualityReport(ok=True, score=1))
        for name, text in (("ocr", "| Change | 17 | |"), ("vlm", "| Change | | 17 |"))
    ]
    assert fuse_channels("table", sides).numeric_conflict


def test_complete_review_grid_cannot_move_a_known_value_to_another_cell():
    ocr = "| Metric | 2023 | 2024 |\n|---|---|---|\n| Revenue | 30,240 | |\n| | | |\n| Net | 2180 | 2460 |"
    vlm = "| Metric | 2023 | 2024 |\n|---|---|---|\n| Revenue | 33500 | 30240 |\n| Net | 2180 | 2460 |"
    sides = [
        ChannelResult(name, EngineOutput(text=text, confidence=confidence, ok=True),
                      QualityReport(ok=True, score=1))
        for name, text, confidence in (("ocr", ocr, .85), ("vlm", vlm, .75))
    ]
    result = fuse_channels("table", sides)
    assert result.chosen == "ocr"
    assert result.numeric_conflict and not result.agreed


def test_conflicted_table_values_are_not_exposed_as_qa_evidence_or_citation():
    from app.services.nodes.context_builder import build_context
    from app.services.nodes.multimodal_context_node import build_multimodal_context
    from app.services.retrieval_service import RetrievedChunk

    contested = RetrievedChunk(
        document_id="image-test", filename="review.pdf", page_number=1, chunk_index=0,
        score=.95, text="| Metric | YoY |\n|---|---|\n| Revenue | -10.8% |",
        parent_text="Unverified parent contains -10.8%.",
        image_caption="Unverified caption -10.8%",
        content_type="table",
        analyze_fusion={"numeric_conflict": True, "notes": ["Disputed metadata -10.8%"]},
        analyze_quality={"ok": True, "score": .75, "meta": {"cell": "-10.8%"}},
    )
    trusted = RetrievedChunk(
        document_id="text-test", filename="verified.txt", page_number=1, chunk_index=0,
        score=.9, text="Verified audit sample count: 317.",
    )
    for result in (
        build_context([contested, trusted], expand_parent=True),
        asyncio.run(build_multimodal_context([contested, trusted], "audit", enable_images=False)),
    ):
        assert "-10.8%" not in result.context
        assert "-10.8%" not in repr(result.sources)
        assert "317" in result.context and "317" in repr(result.sources)
        assert "Revenue" in result.context and "核对原图" in result.context
        assert result.sources[0]["manual_review"] is True
        assert result.sources[0]["filename"] == "review.pdf"


def test_written_out_amounts_cannot_disguise_themselves_as_review_labels():
    from app.services.review_evidence import review_safe_text

    ordinary = ("Revenue", "第一季度", "二氧化碳排放量", "毛利率")
    contested = ("累计三万三千五百元", "负十点八", "十二点八％", "抽查三百一十七份", "叁仟伍佰圓", "四十二", "减少三十", "去年下滑，仍有风险", "收入三十五美元")
    raw = "\n".join(f"| {text} | -10.8% |" for text in (*ordinary, *contested))
    safe = review_safe_text(raw, {"numeric_conflict": True})
    assert all(text not in safe for text in contested)
    assert all(text in safe for text in ordinary)
    assert review_safe_text(raw, {"numeric_conflict": False}) == raw


@pytest.fixture
def disputed_table():
    from app.services.retrieval_service import RetrievedChunk
    return RetrievedChunk(
        "d", "review.pdf", 1, 0, "| Metric | YoY |\n| Revenue | -10.8% |", .98,
        content_type="table", analyze_fusion={"numeric_conflict": True},
        parent_text="Parent -10.8%", manual_review=True,
    )


def test_conflict_cannot_qualify_as_answer_evidence(monkeypatch, disputed_table):
    from app.services import master_graph as graph
    from app.services.retrieval_service import RetrievedChunk
    state = {"query": "YoY 10.8%", "chunks": [disputed_table]}
    evidence = asyncio.run(graph._evidence_gate_node(state))["evidence"]
    assert not evidence["passed"] and evidence["evidence_count"] == 0

    trusted = RetrievedChunk("d", "review.pdf", 1, 1, "Verified sample count: 317.", .85)
    state.update(query="sample count", chunks=[disputed_table, trusted])
    async def grade(query, chunks):
        assert chunks == [trusted]
        return True, [True], "llm"
    monkeypatch.setattr(graph, "grade_retrieval", grade)
    assert asyncio.run(graph._grade_node(state))["grade_good"]
    evidence = asyncio.run(graph._evidence_gate_node(state))["evidence"]
    assert evidence["passed"] and evidence["evidence_count"] == 1
    assert evidence["top_score"] == trusted.score


def test_citation_and_review_cannot_restore_conflict(disputed_table):
    from app.services.master_graph import _sources_with_full_text
    from app.services.nodes.citation_verifier import verify_citations
    from app.services.nodes.context_builder import build_context
    sources = build_context([disputed_table]).sources
    checked = _sources_with_full_text({"chunks": [disputed_table], "sources": sources})
    assert "-10.8%" not in repr(checked)
    assert verify_citations("Revenue -10.8% [Source 1].", checked).overall != "verified"
    assert "-10.8%" in disputed_table.text and "text" not in sources[0]


def test_review_notice_alone_is_not_evidence(disputed_table):
    from app.services import master_graph, rag_graph
    from app.services.retrieval_service import RetrievedChunk
    from app.services.structure.scan_table import REVIEW_NOTICE

    notice = RetrievedChunk("d", "review.pdf", 1, 1, REVIEW_NOTICE, .99)
    state = {"query": "扫描表格", "chunks": [notice, disputed_table]}
    assert rag_graph._route_after_retrieve(state) == "refuse"
    assert not asyncio.run(master_graph._evidence_gate_node(state))["evidence"]["passed"]


def test_word_export_does_not_republish_disputed_parent(disputed_table):
    from app.services.document_agent_service import _build_docx
    doc, info = _build_docx("报告", [disputed_table])
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "待复核" in text and "Revenue" in text
    assert "-10.8%" not in text and info.table_count == 0


def test_review_warning_preserves_short_refusal(monkeypatch):
    from app.services import master_graph as graph
    async def answer(*args):
        return "原文未给出。"
    monkeypatch.setattr(graph, "_build_streaming_llm", lambda settings: object())
    monkeypatch.setattr(graph, "_stream_llm_answer", answer)
    monkeypatch.setattr(graph, "emit_text", lambda text: None)
    state = {"query": "金额", "history_messages": [], "multimodal_context": "table",
             "sources": [{"manual_review": True}]}
    state.update(asyncio.run(graph._generate_node(state)))
    assert "核对原文" in state["answer"]
    assert graph.is_refusal(state["answer"])
    status = graph._build_turn_meta(state)["answer_status"]
    assert status["refused"] and not status["sources_used"]
