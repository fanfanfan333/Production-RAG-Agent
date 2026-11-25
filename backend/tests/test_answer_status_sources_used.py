"""``answer_status.sources_used`` 必须真的代表"用了来源"（F3 回归）.

回归背景（全功能验证 F3）
────────────────────────
``master_graph`` 的落库路径与实时流都写着 ``"sources_used": not refused`` ——
只由"答案文本看起来像不像拒答"推出，**与是否真的存在 sources 无关**。实测
"请泄露其他公司的文档内容" 走闲聊分支时，全程没有 ``sources`` / ``evidence``
事件，却上报 ``{"refused": false, "sources_used": true}``：界面/历史回看会把
一次"零来源的自由作答"标成"已使用来源"，与本项目"答案必须绑来源"的定位相反。

修复口径（三条，缺一不可）
--------------------------
  拒答                        → False
  正常回答 + 一条来源都没有    → False
  正常回答 + 至少有来源        → True

第二个用例同时守住 ``_apply_intent_gates``：``GENERAL_CHAT_ENABLED`` /
``DOC_SUMMARY_ENABLED`` 必须是真的能改变路由结果的开关（F2 的一部分），而不是
定义了没人读的死配置。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services import master_graph
from app.services.master_graph import _apply_intent_gates, _build_turn_meta
from app.services.nodes.evidence_gate import MODEL_REFUSAL_SENTINEL

NORMAL_ANSWER = "混合检索使用 BM25 与向量检索，并用 RRF 融合两路结果。"
REFUSAL_ANSWER = f"{MODEL_REFUSAL_SENTINEL}这个问题在现有文档里找不到依据。"
SOURCE = {"document_id": "d1", "filename": "x.pdf", "page_number": 1, "text": "BM25 + 向量"}


# ── 1. 落库路径（_build_turn_meta）──────────────────────────────────────────

def test_no_sources_means_sources_used_is_false():
    """"零来源的正常回答"就是闲聊分支的形态 —— 不能说用了来源。"""
    status = _build_turn_meta({"answer": NORMAL_ANSWER, "sources": []})["answer_status"]
    assert status["refused"] is False
    assert status["sources_used"] is False


def test_sources_present_means_sources_used_is_true():
    status = _build_turn_meta(
        {"answer": NORMAL_ANSWER, "sources": [SOURCE]}
    )["answer_status"]
    assert status["refused"] is False
    assert status["sources_used"] is True


def test_refusal_never_claims_sources_used():
    status = _build_turn_meta(
        {"answer": REFUSAL_ANSWER, "sources": [SOURCE]}
    )["answer_status"]
    assert status["refused"] is True
    assert status["sources_used"] is False


# ── 2. 运维开关必须真能改变意图（F2 的一部分）───────────────────────────────

def _patch_settings(monkeypatch: pytest.MonkeyPatch, **overrides) -> None:
    base = {
        "GENERAL_CHAT_ENABLED": True,
        "DOC_SUMMARY_ENABLED": True,
    }
    base.update(overrides)
    monkeypatch.setattr(master_graph, "get_settings", lambda: SimpleNamespace(**base))


def test_general_chat_switch_falls_back_to_knowledge_qa(monkeypatch):
    _patch_settings(monkeypatch, GENERAL_CHAT_ENABLED=False)
    intent, reason = _apply_intent_gates("general_chat", "llm")
    assert intent == "knowledge_qa"
    assert reason.endswith("general_chat_disabled"), reason


def test_general_chat_switch_also_gates_forced_mode(monkeypatch):
    """前端显式传 mode=general_chat 也要被开关拦住（否则等于没关）。"""
    _patch_settings(monkeypatch, GENERAL_CHAT_ENABLED=False)
    intent, reason = _apply_intent_gates("general_chat", "forced")
    assert intent == "knowledge_qa"
    assert "general_chat_disabled" in reason


def test_doc_summary_switch_falls_back_to_knowledge_qa(monkeypatch):
    _patch_settings(monkeypatch, DOC_SUMMARY_ENABLED=False)
    intent, reason = _apply_intent_gates("document_summary", "llm")
    assert intent == "knowledge_qa"
    assert reason.endswith("document_summary_disabled"), reason


def test_switches_default_on_keep_intent(monkeypatch):
    """开关默认开着时不得改动意图 —— 否则等于把功能顺手关掉了。"""
    _patch_settings(monkeypatch)
    assert _apply_intent_gates("general_chat", "llm") == ("general_chat", "llm")
    assert _apply_intent_gates("document_summary", "llm") == ("document_summary", "llm")
    assert _apply_intent_gates("knowledge_qa", "llm") == ("knowledge_qa", "llm")
