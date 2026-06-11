from typing import Any
from urllib.parse import urlparse
import re


def shorten_cache_key(cache_key: Any, visible_chars: int = 10) -> str:
    if not cache_key:
        return ""
    value = str(cache_key)
    if len(value) <= visible_chars + 3:
        return value
    return f"{value[:visible_chars]}..."


def safe_markdown_answer(answer: Any) -> str:
    text = str(answer or "")
    return re.sub(r"(?<!\\)\$(?=\d)", r"\\$", text)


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
                "Provider": item.get("provider_used") or "",
                "Provider attempts": item.get("provider_attempts") or "",
                "Fallback": item.get("fallback_used") if item.get("fallback_used") is not None else "",
                "Coordinate resolver": item.get("used_coordinate_resolver") if item.get("used_coordinate_resolver") is not None else "",
                "Normalized query": item.get("normalized_query") or "",
                "Indexed docs": item.get("indexed_document_count") if item.get("indexed_document_count") is not None else "",
                "Source files": ", ".join(item.get("source_filenames") or []),
                "Persisted store": item.get("persisted_local_store") if item.get("persisted_local_store") is not None else "",
                "Latency ms": item.get("latency_ms", ""),
                "Result count": item.get("result_count", ""),
                "Failure reason": item.get("failure_reason") or item.get("error") or "",
            }
        )
    return rows


def query_plan_rows(query_plan: Any) -> list[dict[str, Any]]:
    if not isinstance(query_plan, dict):
        return []
    tasks = query_plan.get("agent_tasks")
    if not isinstance(tasks, list):
        return []

    rows = []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        rows.append(
            {
                "Agent": task.get("agent_name", ""),
                "Normalized query": task.get("normalized_query", ""),
                "Parameters": task.get("parameters", {}),
                "Required": task.get("required", True),
                "Priority": task.get("priority", ""),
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
