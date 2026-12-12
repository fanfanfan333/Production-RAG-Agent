"""Compare numeric readings without losing signs, currencies or unit case."""
import re
import unicodedata


_NUMBER = re.compile(
    r"(?:[+-]\s*)?(?:[$¥€£]\s*)?\d+(?:[.,]\d+)*"
    r"(?:\s*(?:%|[a-zA-Z]+|百分点|人民币|[千万亿]?(?:美元|欧元|港元|日元|元)"
    r"|兆瓦|千瓦|毫克|千克|公斤|公里|吨|米|份|件|年|月|日|万|亿))?"
)


def numeric_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).replace("−", "-")
    return [re.sub(r"\s+", "", value) for value in _NUMBER.findall(normalized)]
