from typing import Any
from urllib.parse import urlparse


def shorten_cache_key(cache_key: Any, visible_chars: int = 10) -> str:
    if not cache_key:
        return ""
    value = str(cache_key)
    if len(value) <= visible_chars + 3:
        return value
    return f"{value[:visible_chars]}..."


def source_rows(sources: Any, agent_results: Any = None) -> list[dict[str, Any]]:
    if not isinstance(sources, list):
        return []

    result_lookup = _result_lookup(agent_results)
    rows = []
    for source in sources:
        source_text = str(source)
        result = result_lookup.get(source_text, {})
        rows.append(
            {
                "Label": result.get("title") or _domain_label(source_text) or source_text,
                "Type": result.get("source_type") or "",
                "URL": source_text,
            }
        )
    return rows


def agent_trace_rows(agent_trace: Any) -> list[dict[str, Any]]:
    if not isinstance(agent_trace, list):
        return []

    rows = []
    for item in agent_trace:
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "Agent": item.get("agent_name", ""),
                "Status": item.get("status", ""),
                "Cache hit": item.get("cache_hit", False),
                "Cache key": shorten_cache_key(item.get("cache_key")),
                "Latency ms": item.get("latency_ms", ""),
                "Result count": item.get("result_count", ""),
                "Error": item.get("error") or "",
            }
        )
    return rows


def _result_lookup(agent_results: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(agent_results, list):
        return {}
    lookup = {}
    for result in agent_results:
        if not isinstance(result, dict):
            continue
        url = result.get("url")
        if url:
            lookup[str(url)] = result
    return lookup


def _domain_label(url: str) -> str:
    try:
        parsed = urlparse(url)
    except ValueError:
        return ""
    return parsed.netloc.removeprefix("www.")
