"""存量 bad case 分诊（triage）脚本 —— **只走 HTTP API，绝不直连数据库**.

背景
────
Bad Case 审阅队列里有 144 条 2026-09/10 的存量记录，全部 ``status=open``、
``severity=medium``。逐条看过 54 个唯一 question 之后可以确认：**没有一条是
真实用户提问**，全部是评测 / 压测 / 功能验证语料的回放，可归为四类：

* 部门预算系列       —— "2020年部门1预算是多少?" … "2024年部门5预算是多少?"
* GraphRAG 论文系列  —— "GraphRAG论文实验中每个文本块长度是多少token?" …
* 控股园区系列       —— "晨露控股投资的企业位于哪个园区?" …
* 冲突 / 杂项系列     —— "项目冲突0..9预算究竟是多少?"、"总结所有文档"、
                         "编号 KB-PRIVATE-6120"、"q"、"什么是json"

那 144 条的 reason 分布是 ``citation_unsupported`` 136 / ``evidence_refused`` 6 /
``feedback_down`` 2。它们对**检索/生成策略**没有任何可行动信号，继续挂在
``open`` 队列里只会稀释真正需要人看的那部分，所以按 reason 批量 triage 掉。

为什么必须走 HTTP 而不是直接 UPDATE
──────────────────────────────────
``PATCH /badcases/batch``（``backend/app/api/badcases.py``）在改完状态后会写一条
审计事件 ``badcase.batch_triaged``，记录「谁、什么作用域、改了多少条」。
直连 SQL 改 ``status`` 会**绕过审计** —— 一次运营动作变成不可追溯的静默数据变更。
因此本脚本只依赖公开端点::

    POST  /auth/login          取 JWT
    GET   /badcases/stats      执行前/后的分布
    GET   /badcases?limit=500  逐条复核（唯一 question、按 reason 的 open 命中数）
    PATCH /badcases/batch      按 reason 或按 ids 批量处置（写审计）

只用标准库 ``urllib.request``，不引入新依赖。

⚠️ 基线守卫（``--baseline-cutoff``）—— 这个脚本最重要的一层防呆
──────────────────────────────────────────────────────────────
第一次 dry-run 实测发现队列是 **145 条而不是 144 条**，多出来的一条是本次验证
会话期间新产生的 ``feedback_down`` / ``severity=high`` 记录，question 为
"紫罗兰计划的年度预算是多少?由谁负责审批?" —— **有真实业务内容**，和另外 2 条
question 就是 ``q`` 的记录完全不同。

如果无脑按 reason 批量扫，那条记录会被打上「question 为 "q" 等无实质内容」的
结论并写进审计 —— 那是**在审计链里造假结论**。而且 ``triaged`` 是单向状态，
清掉就回不来。

所以本脚本强制区分两种记录：

* **基线（baseline）**：``created_at < --baseline-cutoff`` 的 open 记录，
  即已知的评测语料回放，可以按 reason 批量处置；
* **新增（extras）**：``created_at >= --baseline-cutoff`` 的 open 记录，
  **默认一条都不碰**，只在报告里以 id / 时间 / question 原文列出，交人工判断。

并且：某个 reason 下只要存在 extras，该组就自动降级为 **``ids`` 精确名单**模式
（只打基线 id），而不是 reason 批量 —— 同一端点、同样写审计，但不误伤。
若确认新增记录也属语料回放，用 ``--include-extras --extras-resolution "..."``
显式放行，脚本仍会把这段文案独立记录，不与被放行的记录混为一谈。

用法
────
    # 1) dry-run（默认，只读）：分布 + 每组命中数 + 将写入的文案 + 新增记录清单
    python backend/scripts/triage_existing_badcases.py

    # 2) 真的改（会写审计事件）
    python backend/scripts/triage_existing_badcases.py --apply

建议把 stdout+stderr 重定向到文件留档::

    python backend/scripts/triage_existing_badcases.py --apply \\
        > _audit/full_verify/_triage_run.log 2>&1

退出码
──────
``0`` = dry-run 正常完成，或 apply 后断言全部通过；``1`` = 有断言失败 / 接口异常。
apply 模式的断言：

1. 基线保留下来的 ``open`` 记录全部变为 ``triaged``（逐 id 复核，不看总数）；
2. ``by_status["triaged"] == 实际处置条数``；
3. 残留 ``open`` 只允许是 extras（未放行的新增记录），出现任何基线 id 即失败；
4. ``total`` 未被改动。

加 ``--require-open-zero`` 可额外强制「执行后 ``open`` 必须为 0」。
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ── 常量 ──────────────────────────────────────────────────────────────────────

DEFAULT_BASE = "http://127.0.0.1:8000"
DEFAULT_USERNAME = "admin"
# 本地开发环境的管理员口令；可用 --password 覆盖，脚本不落盘。
DEFAULT_PASSWORD = "RagAdmin#2026"
HTTP_TIMEOUT_SECONDS = 60
LIST_LIMIT = 500
TRIAGE_TAGS = "test-artifact,round9-triage"

# 144 条评测语料回放基线，全部产生于 2026-09/10。用 cut-off 而不是"最新 144 条"
# 之类的相对规则，是为了让"哪些记录属于本次处置范围"可以被第三方独立复核。
DEFAULT_BASELINE_CUTOFF = "2026-11-01T00:00:00+00:00"
EXPECT_BASELINE_TOTAL = 144

# 仓库根目录：backend/scripts/triage_existing_badcases.py → parents[2]
REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "_audit" / "full_verify" / "BAD_CASE_TRIAGE_RUN.md"

# 三个 reason 的处置计划。``resolution`` 是本次分诊的**结论正文**，会被写进
# ``bad_cases.resolution`` 并进入审计，因此逐字固定，不做任何动态拼接。
REASON_PLAN: tuple[dict[str, Any], ...] = (
    {
        "reason": "citation_unsupported",
        "expect": 136,
        "resolution": (
            "评测语料回放产生的记录（部门预算/GraphRAG论文/控股园区/项目冲突系列），"
            "非真实用户提问；引用校验判为不支撑属评测样本构造问题，"
            "不据此调整检索或生成策略。"
        ),
    },
    {
        "reason": "evidence_refused",
        "expect": 6,
        "resolution": "预期行为：问题超出知识库范围或属闲聊，证据门控正确拒答，无需修改。",
    },
    {
        "reason": "feedback_down",
        "expect": 2,
        "resolution": '手工/探针测试留痕（question 为 "q" 等无实质内容），无可分析信号。',
    },
)

# 127.0.0.1 不该走系统代理：有些机器上 HTTP_PROXY 指向本地代理，会把直连请求
# 也吞掉（表现为超时或 502）。空 ProxyHandler 强制直连。
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_failures: list[str] = []
_warnings: list[str] = []


# ── 输出小工具 ────────────────────────────────────────────────────────────────


def _log(message: str = "") -> None:
    print(message, flush=True)


def check(ok: bool, label: str, detail: str = "") -> bool:
    """打一行 PASS/FAIL，失败时登记到 ``_failures``。"""
    mark = "PASS" if ok else "FAIL"
    _log(f"  [{mark}] {label}{(' — ' + detail) if detail else ''}")
    if not ok:
        _failures.append(f"{label}{(' — ' + detail) if detail else ''}")
    return ok


def warn(label: str, detail: str = "") -> None:
    _log(f"  [WARN] {label}{(' — ' + detail) if detail else ''}")
    _warnings.append(f"{label}{(' — ' + detail) if detail else ''}")


def _fmt_counts(counts: dict[str, int]) -> str:
    """``{'open': 144}`` → ``open=144``（按 key 排序，保证多次运行输出可比）。"""
    if not counts:
        return "(空)"
    return "  ".join(f"{key}={value}" for key, value in sorted(counts.items()))


def _count_by(rows: list[dict], field: str) -> dict[str, int]:
    """按某个字段计数。缺失值统一记到 ``<none>``，避免静默丢记录。"""
    counts: dict[str, int] = {}
    for row in rows:
        key = row.get(field)
        key = "<none>" if key in (None, "") else str(key)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _parse_dt(raw: Any) -> datetime | None:
    """解析 ISO8601。``...Z`` 后缀在旧版 ``fromisoformat`` 上会抛错，故手工归一。"""
    if not raw:
        return None
    text = str(raw).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _clip(text: Any, limit: int = 120) -> str:
    """单行化 + 截断，用于把 question/answer 放进终端和 Markdown 表格。"""
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


# ── HTTP 工具 ─────────────────────────────────────────────────────────────────


def _request(
    method: str,
    path: str,
    *,
    base: str,
    token: str | None = None,
    payload: dict[str, Any] | None = None,
) -> tuple[int, Any]:
    """发一次请求，返回 ``(status_code, parsed_body)``.

    网络层异常返回 ``(0, "ExcType: msg")`` —— 调用方统一按"非 200 即失败"处理，
    避免异常在栈里看不出是哪一步炸的。
    """
    headers: dict[str, str] = {"Accept": "application/json"}
    data: bytes | None = None
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        f"{base}{path}", data=data, headers=headers, method=method
    )
    try:
        with _OPENER.open(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
            raw = response.read().decode("utf-8", errors="replace")
            status = int(response.status)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        status = int(exc.code)
    except Exception as exc:  # noqa: BLE001 — 统一转成 0 + 文本，便于日志定位
        return 0, f"{type(exc).__name__}: {exc}"

    try:
        return status, json.loads(raw)
    except json.JSONDecodeError:
        return status, raw


def login(base: str, username: str, password: str) -> str:
    """``POST /auth/login`` → access_token。失败时抛 RuntimeError 并带上服务端原文。"""
    status, body = _request(
        "POST",
        "/auth/login",
        base=base,
        payload={"username": username, "password": password},
    )
    if status != 200 or not isinstance(body, dict) or not body.get("access_token"):
        raise RuntimeError(f"登录失败 (HTTP {status}): {body!r}")
    return str(body["access_token"])


def fetch_stats(base: str, token: str) -> dict[str, Any]:
    """``GET /badcases/stats``，返回整包（total / by_reason / by_status / ...）。"""
    status, body = _request("GET", "/badcases/stats", base=base, token=token)
    if status != 200 or not isinstance(body, dict):
        raise RuntimeError(f"GET /badcases/stats 失败 (HTTP {status}): {body!r}")
    return body


def fetch_bad_cases(base: str, token: str, limit: int = LIST_LIMIT) -> list[dict]:
    """``GET /badcases?limit=500``，返回记录列表（最多 ``limit`` 条）。"""
    status, body = _request("GET", f"/badcases?limit={limit}", base=base, token=token)
    if status != 200 or not isinstance(body, dict):
        raise RuntimeError(f"GET /badcases 失败 (HTTP {status}): {body!r}")
    rows = body.get("bad_cases")
    if not isinstance(rows, list):
        raise RuntimeError(f"GET /badcases 响应缺少 bad_cases 列表: {body!r}")
    return [row for row in rows if isinstance(row, dict)]


def patch_batch(
    base: str,
    token: str,
    *,
    resolution: str,
    reason: str | None = None,
    ids: list[str] | None = None,
    current_status: str = "open",
    target_status: str = "triaged",
    tags: str = TRIAGE_TAGS,
) -> tuple[int, Any]:
    """``PATCH /badcases/batch`` 批量处置，返回 ``(http_status, body)``.

    ``ids`` 与 ``reason`` 二选一（服务端以 ``ids`` 为准）。按 reason 批量时用
    ``current_status`` 收窄作用域，避免把已结案的记录也改掉。
    """
    payload: dict[str, Any] = {"status": target_status, "resolution": resolution, "tags": tags}
    if ids:
        payload["ids"] = ids
    else:
        payload["reason"] = reason
        payload["current_status"] = current_status
    return _request("PATCH", "/badcases/batch", base=base, token=token, payload=payload)


# ── 报告 ──────────────────────────────────────────────────────────────────────


def _samples(rows: list[dict], reason: str, limit: int = 5) -> list[str]:
    """取该 reason 下前 ``limit`` 个 question 作为佐证样本（去重、去空）。"""
    seen: list[str] = []
    for row in rows:
        if row.get("reason") != reason:
            continue
        question = _clip(row.get("question"), 100)
        if not question or question in seen:
            continue
        seen.append(question)
        if len(seen) >= limit:
            break
    return seen


def render_report(
    *,
    mode: str,
    base: str,
    cutoff: datetime,
    before_stats: dict[str, Any],
    after_stats: dict[str, Any],
    before_rows: list[dict],
    after_rows: list[dict],
    baseline_open: list[dict],
    extras_open: list[dict],
    plans: list[dict[str, Any]],
    assertions: list[dict[str, Any]],
) -> str:
    """把执行前后数据渲染成 Markdown。纯字符串拼接，无模板引擎依赖。"""
    now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")

    def _sorted_counts(payload: Any) -> dict[str, int]:
        if not isinstance(payload, dict):
            return {}
        return {str(k): int(v) for k, v in payload.items()}

    before_by_status = _sorted_counts(before_stats.get("by_status"))
    before_by_reason = _sorted_counts(before_stats.get("by_reason"))
    before_by_severity = _sorted_counts(before_stats.get("by_severity"))
    after_by_status = _sorted_counts(after_stats.get("by_status"))
    after_by_reason = _sorted_counts(after_stats.get("by_reason"))
    after_by_severity = _sorted_counts(after_stats.get("by_severity"))

    unique_questions = len({_clip(r.get("question"), 400) for r in before_rows})
    # 基线与新增各自的唯一 question 数：报告里必须把两者分开说，否则
    # "没有一条是真实用户提问"这句话会被读成包含了新增记录，而那是假的。
    baseline_unique = len({_clip(r.get("question"), 400) for r in baseline_open})
    extras_unique = len({_clip(r.get("question"), 400) for r in extras_open})

    lines: list[str] = []
    add = lines.append

    add("# 存量 Bad Case 分诊执行报告（round9）")
    add("")
    add(f"- 生成时间：`{now}`")
    add(f"- 目标服务：`{base}`")
    add(f"- 执行模式：**{mode}**（dry-run = 只读；apply = 真改并写审计）")
    add("- 脚本：`backend/scripts/triage_existing_badcases.py`")
    add("- 处置通道：`PATCH /badcases/batch` —— 服务端会写审计事件 "
        "`badcase.batch_triaged`，故全程**未直连数据库**")
    add(f"- 基线切点（`--baseline-cutoff`）：`{cutoff.isoformat()}` —— "
        "此前创建的记录视为评测语料回放基线，此后创建的视为新增，默认不动")
    add(f"- 统一标签：`{TRIAGE_TAGS}`；目标状态：`open → triaged`")
    add("")

    # ── 1. 执行前 ─────────────────────────────────────────────────────────────
    add("## 1. 执行前分布")
    add("")
    add("### 1.1 `GET /badcases/stats`")
    add("")
    add("| 维度 | 分布 |")
    add("| --- | --- |")
    add(f"| `total` | {int(before_stats.get('total', 0))} |")
    add(f"| `by_status` | {_fmt_counts(before_by_status)} |")
    add(f"| `by_reason` | {_fmt_counts(before_by_reason)} |")
    add(f"| `by_severity` | {_fmt_counts(before_by_severity)} |")
    add("")
    add(f"### 1.2 `GET /badcases?limit={LIST_LIMIT}`（逐条复核）")
    add("")
    add(f"- 拉到 {len(before_rows)} 条（单次上限 {LIST_LIMIT}，"
        f"total={int(before_stats.get('total', 0))}）")
    add(f"- 唯一 question 数：**{unique_questions}**")
    add(f"- `status=open` 的 reason 分布：{_fmt_counts(_count_by(baseline_open, 'reason'))}"
        f"（仅基线部分）/ 含新增 {_fmt_counts(_count_by([r for r in before_rows if r.get('status') == 'open'], 'reason'))}")
    add("")
    if baseline_open:
        add("> 逐条看过的结论：**基线那 "
            f"{baseline_unique}** 个唯一 question 里没有一条是真实用户提问，"
            "全部是评测 / 压测 / 功能验证语料回放（部门预算 / GraphRAG 论文 / "
            "控股园区 / 冲突杂项四个系列）。因此这批记录对检索与生成策略无可行动信号。")
    else:
        add("> 本轮基线 open 记录为 0（此前已全部处置完毕），因此**不再对 question "
            "性质重新下结论** —— 首轮的逐条判定与样本见报告初版 / "
            "`BAD_CASE_TRIAGE_RUN.md` 的历史执行记录，不在此处凭重复运行伪造一次。")
    if extras_open:
        add("> ")
        add(f"> 另有 **{extras_unique}** 个唯一 question 来自晚于基线切点的新增记录"
            f"（{len(extras_open)} 条），**不在上述结论覆盖范围内**，见第 2 节。")
    add("")

    # ── 2. 新增记录（基线守卫拦下来的） ───────────────────────────────────────
    add("## 2. 基线守卫：新增（extras）记录")
    add("")
    if not extras_open:
        add("无。全部 open 记录都早于基线切点，属于已知语料回放。")
    else:
        add(f"发现 **{len(extras_open)}** 条晚于基线切点的 open 记录。"
            "**默认不处置**，原样留在队列交人工判断，理由见下方逐条清单。")
        add("")
        add("| id | created_at | reason | severity | username | question | answer（截断） |")
        add("| --- | --- | --- | --- | --- | --- | --- |")
        for row in extras_open:
            add(
                f"| `{row.get('id')}` | `{row.get('created_at')}` | `{row.get('reason')}` | "
                f"`{row.get('severity')}` | `{row.get('username')}` | "
                f"{_clip(row.get('question')).replace('|', '/')} | "
                f"{_clip(row.get('answer'), 80).replace('|', '/')} |"
            )
        add("")
        add("> 为什么不顺手清掉：这些记录是本次验证会话期间产生的，question 有实质"
            "业务内容，与「question 为 \"q\" 等无实质内容」的语料回放不是一回事。"
            "把预设的语料回放结论写进它们的 `resolution`，等于在审计链里留一条"
            "假结论文案；而 `triaged` 是单向状态，清掉无法回退，所以交给人工。")
    add("")

    # ── 3. 处置计划 ───────────────────────────────────────────────────────────
    add("## 3. 处置计划与命中数")
    add("")
    add("| # | reason | 作用域 | 命中 | 基线期望 | 结论正文（写入 `resolution`） |")
    add("| --- | --- | --- | --- | --- | --- |")
    for index, plan in enumerate(plans, start=1):
        scope = "ids（精确名单）" if plan["use_ids"] else "reason 批量"
        add(
            f"| {index} | `{plan['reason']}` | {scope} | {len(plan['targets'])} | "
            f"{plan['expect']} | {str(plan['resolution']).replace('|', '/')} |"
        )
    add("")
    total_targets = sum(len(p["targets"]) for p in plans)
    if total_targets == 0:
        add("**本次运行没有可处置的基线记录** —— 幂等重跑：队列里已无 "
            "`status=open` 且早于基线切点的记录，所有 PATCH 都会被跳过。")
    else:
        add(f"计划改动合计 **{total_targets}** 条"
            f"（基线期望合计 {sum(int(p['expect']) for p in plans)}）。")
    add("")

    add("**样本佐证（每类前 5 条 question）**")
    add("")
    for plan in plans:
        add(f"- `{plan['reason']}`")
        samples = _samples(baseline_open, plan["reason"])
        if not samples:
            add("  - （无样本）")
        for question in samples:
            add(f"  - `{question}`")
    add("")

    # ── 4. 接口响应 ───────────────────────────────────────────────────────────
    add("## 4. `PATCH /badcases/batch` 响应（`updated`）")
    add("")
    applied = [p for p in plans if p.get("response") is not None]
    if not applied:
        add(f"本次为 **{mode}**，未发出任何 PATCH 请求 —— `updated` 无数据。")
        add("")
        add("若上面第 3 节的命中数与基线期望（136 / 6 / 2）一致，"
            "加 `--apply` 重跑即可真正执行。")
    else:
        add("| # | reason | 作用域 | HTTP | `updated` | 命中 |")
        add("| --- | --- | --- | --- | --- | --- |")
        for index, plan in enumerate(applied, start=1):
            response = plan["response"] or {}
            add(
                f"| {index} | `{plan['reason']}` | {'ids' if plan['use_ids'] else 'reason'} | "
                f"{response.get('status_code')} | {response.get('updated')} | "
                f"{len(plan['targets'])} |"
            )
        add("")
        add(f"三次 `updated` 合计：**{sum(int((p['response'] or {}).get('updated', 0)) for p in applied)}**")
    add("")

    # ── 5. 执行后 ─────────────────────────────────────────────────────────────
    add("## 5. 执行后分布")
    add("")
    add("### 5.1 `GET /badcases/stats`")
    add("")
    add("| 维度 | 执行前 | 执行后 |")
    add("| --- | --- | --- |")
    add(f"| `total` | {int(before_stats.get('total', 0))} | {int(after_stats.get('total', 0))} |")
    add(f"| `by_status` | {_fmt_counts(before_by_status)} | {_fmt_counts(after_by_status)} |")
    add(f"| `by_reason` | {_fmt_counts(before_by_reason)} | {_fmt_counts(after_by_reason)} |")
    add(f"| `by_severity` | {_fmt_counts(before_by_severity)} | {_fmt_counts(after_by_severity)} |")
    add("")
    add(f"### 5.2 `GET /badcases?limit={LIST_LIMIT}` 复核")
    add("")
    add(f"- 执行后拉到 {len(after_rows)} 条")
    add(f"- 执行后 status 分布：{_fmt_counts(_count_by(after_rows, 'status'))}")
    add(f"- 执行后 `status=open` 的 reason 分布："
        f"{_fmt_counts(_count_by([r for r in after_rows if r.get('status') == 'open'], 'reason'))}")
    triaged_rows = [r for r in after_rows if r.get("status") == "triaged"]
    tagged = [r for r in triaged_rows if TRIAGE_TAGS in str(r.get("tags") or "")]
    add(f"- 带 `{TRIAGE_TAGS}` 标签的 triaged 记录：**{len(tagged)}** / "
        f"triaged 总数 {len(triaged_rows)}")
    residual = [r for r in after_rows if r.get("status") == "open"]
    # dry-run 不会改数据，此时的后快照等于前快照，列"残留 open"会把 144 条待处置
    # 记录全列出来，反而误导；所以只在 apply 模式下渲染这张表。
    if residual and mode == "apply":
        add("")
        add("**残留 open 记录（逐条）**")
        add("")
        add("| id | created_at | reason | severity | username | question |")
        add("| --- | --- | --- | --- | --- | --- |")
        for row in residual:
            add(
                f"| `{row.get('id')}` | `{row.get('created_at')}` | `{row.get('reason')}` | "
                f"`{row.get('severity')}` | `{row.get('username')}` | "
                f"{_clip(row.get('question')).replace('|', '/')} |"
            )
    add("")

    # ── 6. 断言 ───────────────────────────────────────────────────────────────
    add("## 6. 断言结果")
    add("")
    if not assertions:
        add(f"dry-run 模式不产生断言（未修改任何数据）。计划命中数合计 "
            f"**{total_targets}**，基线期望合计 {sum(int(p['expect']) for p in plans)}。")
    else:
        add("| 断言 | 期望 | 实际 | 结论 |")
        add("| --- | --- | --- | --- |")
        for item in assertions:
            add(
                f"| {item['label']} | {item['expected']} | {item['actual']} | "
                f"{'PASS' if item['ok'] else 'FAIL'} |"
            )
        add("")
        all_ok = all(bool(i["ok"]) for i in assertions)
        add(f"**总体结论：{'IS_PASS: YES' if all_ok else 'IS_PASS: NO'}**")
    add("")

    if _warnings:
        add("## 7. 告警")
        add("")
        for item in _warnings:
            add(f"- {item}")
        add("")

    add("---")
    add("")
    add("原始 stdout/stderr 日志见 `_audit/full_verify/_triage_run.log`。")
    add("")
    return "\n".join(lines)


# ── 主流程 ────────────────────────────────────────────────────────────────────


def _describe(row: dict) -> str:
    return (
        f"{row.get('created_at')} | {row.get('reason')} | {row.get('severity')} | "
        f"user={row.get('username')!r} | q={_clip(row.get('question'), 80)!r}"
    )


def run(args: argparse.Namespace) -> int:
    base = args.base.rstrip("/")
    mode = "apply" if args.apply else "dry-run"
    cutoff = _parse_dt(args.baseline_cutoff)
    if cutoff is None:
        _log(f"[FAIL] 无法解析 --baseline-cutoff: {args.baseline_cutoff!r}")
        return 1

    _log("=" * 78)
    _log(f"存量 bad case 分诊 — 模式={mode}  目标={base}")
    _log(f"基线切点：created_at < {cutoff.isoformat()} 视为评测语料回放基线")
    _log("=" * 78)

    # 1) 登录
    _log("\n[1/7] 登录 POST /auth/login")
    token = login(base, args.username, args.password)
    _log(f"  [PASS] 取得 access_token（长度 {len(token)}）")

    # 2) 执行前 stats
    _log("\n[2/7] 执行前 GET /badcases/stats")
    before_stats = fetch_stats(base, token)
    before_by_status = {
        str(k): int(v) for k, v in (before_stats.get("by_status") or {}).items()
    }
    _log(f"  total={before_stats.get('total')}")
    for field in ("by_status", "by_reason", "by_severity"):
        payload = before_stats.get(field) or {}
        _log(f"  {field:<12}: {_fmt_counts({str(k): int(v) for k, v in payload.items()})}")

    # 3) 执行前列表 → 拆基线 / 新增
    _log(f"\n[3/7] 执行前 GET /badcases?limit={LIST_LIMIT}")
    before_rows = fetch_bad_cases(base, token, LIST_LIMIT)
    unique_questions = len({_clip(r.get("question"), 400) for r in before_rows})
    _log(f"  拉到 {len(before_rows)} 条，唯一 question {unique_questions} 个")
    _log(f"  status 分布：{_fmt_counts(_count_by(before_rows, 'status'))}")

    open_rows = [r for r in before_rows if r.get("status") == "open"]
    baseline_open: list[dict] = []
    extras_open: list[dict] = []
    undated: list[dict] = []
    for row in open_rows:
        created = _parse_dt(row.get("created_at"))
        if created is None:
            undated.append(row)
        elif created < cutoff:
            baseline_open.append(row)
        else:
            extras_open.append(row)

    _log(f"  基线 open：{len(baseline_open)} 条 → {_fmt_counts(_count_by(baseline_open, 'reason'))}")
    _log(f"  新增 open：{len(extras_open)} 条 → {_fmt_counts(_count_by(extras_open, 'reason'))}")
    if undated:
        warn("有 open 记录 created_at 无法解析", f"{len(undated)} 条，按新增处理（不处置）")
        extras_open.extend(undated)

    if extras_open:
        _log("\n  ⚠️ 基线守卫：以下 open 记录晚于基线切点，**默认不处置**：")
        for row in extras_open:
            _log(f"    - {_describe(row)}")
        if args.include_extras:
            _log(f"  --include-extras 已开启，将用独立文案处置：{args.extras_resolution!r}")
        else:
            _log("  如需一并处置，显式加 --include-extras --extras-resolution \"...\"")

    # 4) 组装处置计划
    if not baseline_open:
        _log("  基线已全部处置完毕（幂等重跑），本轮无待处置记录。")
    elif len(baseline_open) != EXPECT_BASELINE_TOTAL:
        warn(
            "基线 open 条数与预期不一致",
            f"实际 {len(baseline_open)} / 预期 {EXPECT_BASELINE_TOTAL}",
        )

    plans: list[dict[str, Any]] = []
    for item in REASON_PLAN:
        reason = str(item["reason"])
        targets = [str(r["id"]) for r in baseline_open if r.get("reason") == reason]
        extras_for_reason = [str(r["id"]) for r in extras_open if r.get("reason") == reason]

        if args.include_extras and extras_for_reason:
            # 显式放行：用独立文案单独发一次 ids 请求，绝不与基线文案混写。
            plans.append(
                {
                    "reason": reason,
                    "expect": int(item["expect"]),
                    "resolution": str(item["resolution"]),
                    "targets": targets,
                    "use_ids": bool(extras_for_reason),
                    "response": None,
                }
            )
            plans.append(
                {
                    "reason": reason,
                    "expect": len(extras_for_reason),
                    "resolution": str(args.extras_resolution),
                    "targets": extras_for_reason,
                    "use_ids": True,
                    "response": None,
                    "extras": True,
                }
            )
            continue

        plans.append(
            {
                "reason": reason,
                "expect": int(item["expect"]),
                "resolution": str(item["resolution"]),
                "targets": targets,
                # 该 reason 下有新增记录时，必须降级为 ids 名单，避免 reason 批量误伤
                "use_ids": bool(extras_for_reason),
                "response": None,
            }
        )

    _log("\n  处置计划：")
    for plan in plans:
        scope = "ids" if plan["use_ids"] else "reason"
        tag = "（新增，独立文案）" if plan.get("extras") else ""
        _log(
            f"    - {plan['reason']}: 作用域={scope} 命中={len(plan['targets'])} "
            f"期望={plan['expect']}{tag}"
        )
        if len(plan["targets"]) != int(plan["expect"]) and baseline_open:
            warn(
                f"{plan['reason']}{tag} 命中数与期望不一致",
                f"实际 {len(plan['targets'])} / 期望 {plan['expect']}",
            )
    planned_total = sum(len(p["targets"]) for p in plans)
    _log(f"  计划改动合计 {planned_total} 条（基线期望合计 {EXPECT_BASELINE_TOTAL}）")

    assertions: list[dict[str, Any]] = []
    target_ids_all = {tid for plan in plans for tid in plan["targets"]}

    # 5) dry-run 出口
    if not args.apply:
        _log("\n[4/7] dry-run —— 不发送 PATCH，以下是将写入的文案：")
        for plan in plans:
            _log(f"    reason={plan['reason']}  作用域={'ids' if plan['use_ids'] else 'reason'}")
            _log("      status     : open → triaged")
            _log(f"      tags       : {TRIAGE_TAGS}")
            _log(f"      resolution : {plan['resolution']}")
        _log("\n  未修改任何数据。确认命中数无误后加 --apply 重跑。")
        _log("\n[5/7] 跳过（dry-run 不发 PATCH）；[6/7] 跳过（无需复核）")
        after_stats = before_stats
        after_rows = before_rows
    else:
        # 5) 真改
        _log("\n[4/7] apply —— 逐个组发 PATCH /badcases/batch")
        for plan in plans:
            if not plan["targets"]:
                _log(f"    - {plan['reason']}: 无命中，跳过")
                plan["response"] = {"status_code": 0, "updated": 0, "body": "skipped"}
                continue
            status_code, body = patch_batch(
                base,
                token,
                resolution=str(plan["resolution"]),
                reason=None if plan["use_ids"] else str(plan["reason"]),
                ids=plan["targets"] if plan["use_ids"] else None,
            )
            updated = int(body.get("updated", -1)) if isinstance(body, dict) else -1
            _log(
                f"    - {plan['reason']}: HTTP {status_code} updated={updated} "
                f"（命中 {len(plan['targets'])}）"
            )
            if status_code != 200:
                _log(f"      响应原文: {body!r}")
            plan["response"] = {"status_code": status_code, "updated": updated, "body": body}
            check(
                status_code == 200 and updated == len(plan["targets"]),
                f"PATCH {plan['reason']} updated == {len(plan['targets'])}",
                f"HTTP {status_code} / updated={updated}",
            )

        # 6) 执行后复核
        _log("\n[5/7] 执行后 GET /badcases/stats")
        after_stats = fetch_stats(base, token)
        after_by_status = {
            str(k): int(v) for k, v in (after_stats.get("by_status") or {}).items()
        }
        _log(f"  total={after_stats.get('total')}")
        for field in ("by_status", "by_reason", "by_severity"):
            payload = after_stats.get(field) or {}
            _log(f"  {field:<12}: {_fmt_counts({str(k): int(v) for k, v in payload.items()})}")

        _log(f"\n[6/7] 执行后 GET /badcases?limit={LIST_LIMIT}")
        after_rows = fetch_bad_cases(base, token, LIST_LIMIT)
        status_by_id = {str(r.get("id")): str(r.get("status")) for r in after_rows}
        residual = [r for r in after_rows if r.get("status") == "open"]
        _log(f"  拉到 {len(after_rows)} 条")
        _log(f"  status 分布：{_fmt_counts(_count_by(after_rows, 'status'))}")
        _log(f"  open 的 reason 分布："
             f"{_fmt_counts(_count_by(residual, 'reason'))}")

        _log("\n  断言：")
        still_open = sorted(tid for tid in target_ids_all if status_by_id.get(tid) != "triaged")
        assertions.append(
            {
                "label": "本次处置的 id 全部变为 triaged",
                "expected": f"{len(target_ids_all)} 条",
                "actual": f"{len(target_ids_all) - len(still_open)} 条"
                + (f"（仍 open: {still_open[:5]}）" if still_open else ""),
                "ok": not still_open,
            }
        )
        triaged_after = int(after_by_status.get("triaged", 0))
        # 幂等重跑时 target_ids_all 可能为空（上一轮已全部处置），所以期望值必须
        # 是"执行前已 triaged 的条数 + 本轮处置条数"，而不是硬编码 144 —— 硬编码
        # 会让第二次运行凭空 FAIL，把一次成功的幂等重跑报成故障。
        triaged_before = int(before_by_status.get("triaged", 0))
        expected_triaged = triaged_before + len(target_ids_all)
        assertions.append(
            {
                "label": "`by_status['triaged']`（执行前 + 本轮处置）",
                "expected": expected_triaged,
                "actual": triaged_after,
                "ok": triaged_after == expected_triaged,
            }
        )
        residual_ids = {str(r.get("id")) for r in residual}
        unexplained = sorted(residual_ids - {str(r.get("id")) for r in extras_open})
        assertions.append(
            {
                "label": "残留 open 只允许是未处置的新增记录",
                "expected": f"{len(extras_open)} 条新增",
                "actual": f"{len(residual_ids)} 条"
                + (f"（未解释: {unexplained[:5]}）" if unexplained else "（全部为新增）"),
                "ok": not unexplained,
            }
        )
        total_after = int(after_stats.get("total", 0))
        total_before = int(before_stats.get("total", 0))
        assertions.append(
            {
                "label": "`total` 未被改动",
                "expected": total_before,
                "actual": total_after,
                "ok": total_after == total_before,
            }
        )
        if args.require_open_zero:
            assertions.append(
                {
                    "label": "`by_status['open'] == 0`（--require-open-zero）",
                    "expected": 0,
                    "actual": len(residual_ids),
                    "ok": not residual_ids,
                }
            )

        for item in assertions:
            check(
                bool(item["ok"]),
                str(item["label"]),
                f"期望 {item['expected']} / 实际 {item['actual']}",
            )

    # 写报告
    _log("\n[7/7] 写报告")
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_report(
            mode=mode,
            base=base,
            cutoff=cutoff,
            before_stats=before_stats,
            after_stats=after_stats,
            before_rows=before_rows,
            after_rows=after_rows,
            baseline_open=baseline_open,
            extras_open=extras_open,
            plans=plans,
            assertions=assertions,
        ),
        encoding="utf-8",
    )
    _log(f"\n报告已写入：{report_path}")

    _log("\n" + "=" * 78)
    if _failures:
        _log(f"结论：FAIL —— {len(_failures)} 项未通过")
        for item in _failures:
            _log(f"  - {item}")
        _log("=" * 78)
        return 1
    _log(f"结论：PASS —— 模式 {mode} 完成，无失败断言")
    if _warnings:
        _log(f"（{len(_warnings)} 条告警，见上）")
    _log("=" * 78)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按 reason / ids 批量 triage 存量 bad case（走 HTTP API，不直连数据库）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--apply", action="store_true", help="真的执行 PATCH（默认 dry-run，只读）"
    )
    parser.add_argument(
        "--base", default=DEFAULT_BASE, help=f"后端地址，默认 {DEFAULT_BASE}"
    )
    parser.add_argument(
        "--username", default=DEFAULT_USERNAME, help=f"登录账号，默认 {DEFAULT_USERNAME}"
    )
    parser.add_argument(
        "--password", default=DEFAULT_PASSWORD, help="登录口令（默认取内置开发口令）"
    )
    parser.add_argument(
        "--report", default=str(REPORT_PATH), help=f"Markdown 报告路径，默认 {REPORT_PATH}"
    )
    parser.add_argument(
        "--baseline-cutoff",
        default=DEFAULT_BASELINE_CUTOFF,
        help=f"基线切点 ISO8601；早于此的 open 记录才会被处置，默认 {DEFAULT_BASELINE_CUTOFF}",
    )
    parser.add_argument(
        "--include-extras",
        action="store_true",
        help="也处置晚于基线切点的新增记录（需同时给 --extras-resolution）",
    )
    parser.add_argument(
        "--extras-resolution",
        default=(
            "本次验证轮次活体探针产生的 negative feedback，question 有实质内容，"
            "待人工确认是否为真实误答；仅确认其链路行为正确，未据此调整策略。"
        ),
        help="新增记录专用的结论文案（与基线语料回放文案分开，绝不混写）",
    )
    parser.add_argument(
        "--require-open-zero",
        action="store_true",
        help="额外强制执行后 by_status['open'] 必须为 0（有新 spec 时用）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.include_extras and not str(args.extras_resolution).strip():
        _log("[FAIL] --include-extras 需要配合非空的 --extras-resolution")
        return 1
    try:
        return run(args)
    except RuntimeError as exc:
        _log(f"\n[FAIL] {exc}")
        _log("=" * 78)
        return 1
    except Exception as exc:  # noqa: BLE001 — 任何未预期异常也要以非 0 退出并留痕
        import traceback

        _log(f"\n[FAIL] 未预期异常 {type(exc).__name__}: {exc}")
        _log(traceback.format_exc())
        _log("=" * 78)
        return 1


if __name__ == "__main__":
    sys.exit(main())
