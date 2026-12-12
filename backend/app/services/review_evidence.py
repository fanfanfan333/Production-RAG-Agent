"""Keep disputed table transcriptions out of ordinary answers and citation previews."""
from __future__ import annotations

import re

REVIEW_WARNING = "\n\n> 图片识别结果需复核，请核对原文。"
SCAN_REVIEW_NOTICE = "【待复核】扫描表格的行列位置无法可靠核对，未提取其数值，请核对本页原图。"

_CJK_NUMBER = "零〇○一二两兩三四五六七八九十百千万亿壹贰貳叁參肆伍陆陸柒捌玖拾佰仟萬億"
_QUANTITY_OR_PROSE = re.compile(
    rf"[\d，。；：！？!?]|(?:百分之|千分之|万分之|萬分之)"
    rf"|^[{_CJK_NUMBER}]+$"
    rf"|[{_CJK_NUMBER}]+[点點][{_CJK_NUMBER}]+"
    rf"|[{_CJK_NUMBER}]+[百千万亿佰仟萬億]"
    rf"|[{_CJK_NUMBER}]+\s*(?:[美欧歐港日加澳新]元|人民币|人民幣|英镑|英鎊|[元圓圆角件人个個份天岁歲度倍%％])"
    rf"|(?:正|负|負|约|約|近|共|为|為|达|達|累计|累計|合计|合計|增加|减少|減少|下降)\s*[{_CJK_NUMBER}]+"
)


def needs_numeric_review(fusion: object) -> bool:
    return isinstance(fusion, dict) and fusion.get("numeric_conflict") is True


def is_review_only(chunk: object) -> bool:
    """Review notices and disputed rows are for inspection, not factual support."""
    return (needs_numeric_review(getattr(chunk, "analyze_fusion", None))
            or (getattr(chunk, "text", "") or "").strip() == SCAN_REVIEW_NOTICE)


def citation_fusion(fusion: dict | None) -> dict:
    if needs_numeric_review(fusion):
        # Avoid republishing arbitrary provider notes or nested diagnostics.
        return {"numeric_conflict": True, "agreed": False}
    return dict(fusion or {})


def citation_quality(quality: dict | None, fusion: object) -> dict:
    quality = quality or {}
    if not needs_numeric_review(fusion):
        return dict(quality)
    safe = {}
    if isinstance(quality.get("ok"), bool):
        safe["ok"] = quality["ok"]
    score = quality.get("score")
    if type(score) in (float, int) and 0 <= score <= 1:
        safe["score"] = score
    return safe


def review_safe_text(text: str, fusion: object) -> str:
    if not needs_numeric_review(fusion):
        return text

    # The stored flag is table-wide, not a list of validated cells. Keep row labels
    # and original source coordinates, but no candidate cells or free-form caption.
    # The existing ACL-protected original remains unchanged for manual review.
    labels = []
    for line in text.splitlines():
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        label = re.split(r"(?<!\\)\|", line[1:-1], maxsplit=1)[0].strip()
        if (label and len(label) <= 80 and not _QUANTITY_OR_PROSE.search(label)
                and re.search(r"[^\W\d_]", label) and label not in labels):
            labels.append(label)
            if len(labels) >= 12:
                break

    notice = "【待复核】表格数字、符号或单位存在分歧，不能据此确定数值，请核对原图。"
    return f"{notice}\n表格条目：{'、'.join(labels)}" if labels else notice
