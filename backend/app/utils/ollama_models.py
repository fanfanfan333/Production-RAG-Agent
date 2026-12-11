"""Exact model-tag handling shared by Ollama probes."""


def _with_default_tag(name: str) -> str:
    name = name.strip()
    # A registry host may contain a port; only the last component has a tag.
    return name if not name or ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def matching_ollama_model(models: list, configured: str) -> dict | None:
    wanted = _with_default_tag(configured)
    if not wanted:
        return None
    for entry in models:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name") or entry.get("model")
        if isinstance(name, str) and _with_default_tag(name) == wanted:
            return entry
    return None
