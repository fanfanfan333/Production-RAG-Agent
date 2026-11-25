"""配置项"定义了就必须有人读"（F2 回归）.

回归背景（全功能验证 F2）
────────────────────────
`config.py` 里 279 个字段中有 14 个**定义后全仓无引用**，其中 8 个还是 README
明确宣传过的运维开关：

    GENERAL_CHAT_ENABLED / RAG_MONITORING_ENABLED / DOC_SUMMARY_ENABLED /
    RETRIEVAL_TOP_K / MAX_HISTORY_PAIRS / BADCASE_AUTO_CAPTURE_LIMIT /
    LAYOUT_DETECTION_ENABLED / TABLE_IMAGE_VISION_RESCUE …

失效方向很危险："以为关掉了，其实没关"。本文件做两件事：

  1. **结构性门禁**：config.py 的每个字段名必须在 app/ 里至少被读一次
     （config.py 自己的实现也算），否则这条测试直接失败 —— 防止下次再冒出
     一个"写了不生效"的开关。
  2. **行为断言**：对几个能脱离外部依赖验证的开关，直接断言"改了它，行为真的变"。
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
CONFIG_FILE = APP_DIR / "config.py"
_FIELD_RE = re.compile(r"^    ([A-Z][A-Z0-9_]*)\s*:\s*", re.M)


def _dead_config_fields() -> list[str]:
    config_src = CONFIG_FILE.read_text(encoding="utf-8")
    fields = sorted(set(_FIELD_RE.findall(config_src)))

    other_sources: list[str] = []
    for path in APP_DIR.rglob("*.py"):
        if path == CONFIG_FILE:
            continue
        other_sources.append(path.read_text(encoding="utf-8"))

    dead: list[str] = []
    for name in fields:
        needle = re.compile(rf"\b{name}\b")
        if any(needle.search(src) for src in other_sources):
            continue
        # 只在 config.py 自己的实现里被读到也算"有引用"（例如
        # HTTP_NO_PROXY 在 apply_no_proxy_env、QDRANT_HOST 在 qdrant_url）
        if len(list(needle.finditer(config_src))) > 1:
            continue
        dead.append(name)
    return dead


def test_no_dead_config_fields():
    """每个配置项都必须有真实读者 —— 这条失败说明又出现了"写了不生效"。"""
    dead = _dead_config_fields()
    assert dead == [], (
        "以下配置项定义了但全仓没有读者（要么接上，要么删掉，别留着骗运维）："
        f"{dead}"
    )


# ── RETRIEVAL_TOP_K：请求省略 top_k 时由服务端配置决定 ────────────────────────

def test_query_schema_does_not_hardcode_top_k():
    """schema 若继续写死 5，RETRIEVAL_TOP_K 就永远不生效。"""
    from app.schemas.query import QueryRequest

    assert QueryRequest(query="测试问题").top_k is None
    assert QueryRequest(query="测试问题", top_k=9).top_k == 9


# ── COORDINATION_MAX_SUBTASKS：扇出上限必须可配 ───────────────────────────────

def test_coordination_max_subtasks_limits_fanout():
    from app.coordination.planner import MAX_SUBTASKS, plan_request

    query = "把这几份文档整理成代码"          # document + code 两个 specialist
    plan = plan_request(query)
    assert len(plan.subtasks) == 2, plan.kinds

    # 默认上限（4）下不报错；显式收紧到 1 时必须拒绝 —— 证明这个参数真的在生效
    assert MAX_SUBTASKS >= 2
    with pytest.raises(ValueError, match="上限 1"):
        plan_request(query, max_subtasks=1)


# ── RAG_MONITORING_ENABLED：关掉就不再累计运行期指标 ─────────────────────────

def test_monitoring_switch_stops_counters(monkeypatch):
    from app import config as config_module
    from app.services import monitoring_service as ms

    monkeypatch.setattr(
        config_module,
        "get_settings",
        lambda: SimpleNamespace(RAG_MONITORING_ENABLED=False),
    )
    ms.reset_metrics()
    ms.record_query("knowledge_qa")
    ms.record_evidence_gate(passed=True, confidence=0.9)
    assert ms.metrics_snapshot()["counters"] == {}

    monkeypatch.setattr(
        config_module,
        "get_settings",
        lambda: SimpleNamespace(RAG_MONITORING_ENABLED=True),
    )
    ms.record_query("knowledge_qa")
    counters = ms.metrics_snapshot()["counters"]
    assert counters.get("rag.queries.total") == 1
    ms.reset_metrics()


# ── ACL_SYNC_*：推送批大小与 stale 重试上限必须被读 ──────────────────────────

def test_acl_push_retries_then_reports_stale(monkeypatch):
    from app.services import security_cascade as sc

    calls = {"n": 0}

    async def _always_fail(point_id, payload):
        calls["n"] += 1
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(sc, "_set_point_payload", _always_fail)
    monkeypatch.setattr(sc, "_acl_push_limits", lambda: (4, 2))

    import asyncio

    ok = asyncio.run(sc._push_one("p1", {"x": 1}, retries=2))
    assert ok is False
    assert calls["n"] == 3, "ACL_SYNC_STALE_MAX_RETRIES=2 表示首次 + 2 次重试"


def test_acl_push_batch_pushes_every_point(monkeypatch):
    from app.services import security_cascade as sc

    pushed: list[str] = []

    async def _ok(point_id, payload):
        pushed.append(str(point_id))
        return True

    monkeypatch.setattr(sc, "_set_point_payload", _ok)
    monkeypatch.setattr(sc, "_acl_push_limits", lambda: (2, 0))

    import asyncio

    items = [{"point_id": f"p{i}", "payload": {"i": i}} for i in range(5)]
    assert asyncio.run(sc._push_items(items, batch=2, retries=0)) == 5
    assert pushed == ["p0", "p1", "p2", "p3", "p4"]
