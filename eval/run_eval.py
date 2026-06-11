from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_QUERY_FILE = Path(__file__).with_name("test_queries.json")
DEFAULT_OUTPUT_DIR = Path(__file__).with_name("results")
SAMPLE_DOC = Path(__file__).resolve().parents[1] / "examples" / "sample_rag_test.txt"


def load_queries(path: str | Path = DEFAULT_QUERY_FILE) -> list[dict[str, Any]]:
    query_path = Path(path)
    data = json.loads(query_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Evaluation query file must contain a list.")
    required = {"id", "query", "expected_sources", "description", "requires_uploaded_doc", "requires_api_keys", "notes"}
    for item in data:
        missing = required - set(item)
        if missing:
            raise ValueError(f"Query item {item.get('id', '<unknown>')} missing fields: {sorted(missing)}")
    return data


def routing_exact_match(expected_sources: list[str], predicted_sources: list[str]) -> bool:
    return set(expected_sources) == set(predicted_sources)


def routing_partial_match_score(expected_sources: list[str], predicted_sources: list[str]) -> float:
    expected = set(expected_sources)
    predicted = set(predicted_sources)
    if not expected and not predicted:
        return 1.0
    if not expected or not predicted:
        return 0.0
    return round(len(expected & predicted) / len(expected | predicted), 4)


def cache_hit_rate(results: list[dict[str, Any]]) -> float:
    hits = sum(item.get("cache_hit_count", 0) for item in results)
    misses = sum(item.get("cache_miss_count", 0) for item in results)
    total = hits + misses
    return round(hits / total, 4) if total else 0.0


def latency_summary(latencies: list[float]) -> dict[str, float]:
    if not latencies:
        return {"average": 0.0, "p50": 0.0, "p95": 0.0}
    ordered = sorted(latencies)
    return {
        "average": round(sum(ordered) / len(ordered), 2),
        "p50": round(statistics.median(ordered), 2),
        "p95": round(_percentile(ordered, 0.95), 2),
    }


def run_evaluation(
    api_url: str = DEFAULT_API_URL,
    query_file: str | Path = DEFAULT_QUERY_FILE,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    repeat: int = 1,
    bypass_cache: bool = False,
    timeout: int = 60,
    upload_sample_doc: bool = False,
    session: Any | None = None,
) -> dict[str, Any]:
    session = session or requests.Session()
    api_url = api_url.rstrip("/")
    queries = load_queries(query_file)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    health = _check_backend(api_url, session=session, timeout=timeout)
    if not health["ok"]:
        summary = {
            "backend_available": False,
            "api_url": api_url,
            "error": health["error"],
            "results": [],
            "summary": {},
        }
        _write_outputs(summary, output_path)
        return summary

    upload_warning = None
    if upload_sample_doc:
        upload_warning = upload_sample_document(api_url, session=session, timeout=timeout)

    results = []
    for query_item in queries:
        query_runs = []
        for iteration in range(1, repeat + 1):
            query_runs.append(
                run_query_once(
                    api_url=api_url,
                    query_item=query_item,
                    iteration=iteration,
                    bypass_cache=bypass_cache,
                    timeout=timeout,
                    session=session,
                )
            )
        results.append(aggregate_query_runs(query_item, query_runs))

    summary_metrics = summarize_results(results)
    payload = {
        "backend_available": True,
        "api_url": api_url,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repeat": repeat,
        "bypass_cache": bypass_cache,
        "upload_sample_doc": upload_sample_doc,
        "upload_warning": upload_warning,
        "results": results,
        "summary": summary_metrics,
    }
    _write_outputs(payload, output_path)
    return payload


def run_query_once(
    api_url: str,
    query_item: dict[str, Any],
    iteration: int,
    bypass_cache: bool,
    timeout: int,
    session: Any,
) -> dict[str, Any]:
    warning = None
    if query_item.get("requires_uploaded_doc"):
        warning = "Query requires an uploaded document; use --upload-sample-doc if none is indexed."
    try:
        response = session.post(
            f"{api_url}/search",
            json={"query": query_item["query"], "bypass_cache": bypass_cache},
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        metrics = calculate_run_metrics(query_item, data)
        metrics.update({
            "iteration": iteration,
            "ok": True,
            "warning": warning,
            "response": data,
        })
        return metrics
    except requests.RequestException as exc:
        return {
            "iteration": iteration,
            "ok": False,
            "warning": warning,
            "error": str(exc),
            "response": None,
            "latency_ms": 0.0,
        }


def calculate_run_metrics(query_item: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    routing = response.get("routing_result") or response.get("routing") or {}
    selected_sources = list(routing.get("selected_sources") or [])
    expected_sources = list(query_item.get("expected_sources") or [])
    trace = response.get("agent_trace") or []
    statuses = [item.get("status") for item in trace if isinstance(item, dict)]
    cache_hits = [item for item in trace if isinstance(item, dict) and item.get("cache_hit") is True]
    cache_misses = [
        item
        for item in trace
        if isinstance(item, dict)
        and item.get("agent_name") in {"web_search", "weather", "finance", "maps", "navigation"}
        and item.get("cache_hit") is not True
    ]
    synthesis = response.get("synthesis_metadata") or {}
    sources = response.get("sources") or []
    answer = response.get("answer") or ""
    expected_mode = query_item.get("expected_routing_mode")
    predicted_mode = routing.get("routing_mode")
    query_plan = response.get("query_plan") or {}
    agent_tasks = query_plan.get("agent_tasks") if isinstance(query_plan, dict) else []
    agent_tasks = agent_tasks if isinstance(agent_tasks, list) else []
    planned_sources = [
        task.get("agent_name")
        for task in agent_tasks
        if isinstance(task, dict) and task.get("agent_name")
    ]
    missing_required_tasks = [
        source
        for source in expected_sources
        if source not in planned_sources and source in selected_sources
    ]

    return {
        "expected_sources": expected_sources,
        "predicted_sources": selected_sources,
        "routing_exact_match": routing_exact_match(expected_sources, selected_sources),
        "routing_partial_match_score": routing_partial_match_score(expected_sources, selected_sources),
        "expected_routing_mode": expected_mode,
        "predicted_routing_mode": predicted_mode,
        "routing_mode_match": expected_mode == predicted_mode if expected_mode else None,
        "query_plan_present": bool(query_plan),
        "agent_task_count": len(agent_tasks),
        "planned_sources": planned_sources,
        "planned_source_match_score": routing_partial_match_score(expected_sources, planned_sources),
        "missing_required_agent_tasks": missing_required_tasks,
        "used_agents": response.get("used_agents") or [],
        "agent_trace_statuses": statuses,
        "success_count": statuses.count("success"),
        "error_count": statuses.count("error"),
        "timeout_count": statuses.count("timeout"),
        "skipped_count": statuses.count("skipped"),
        "unavailable_count": statuses.count("unavailable"),
        "partial_result": any(status in {"error", "timeout", "skipped", "unavailable"} for status in statuses) and any(status == "success" for status in statuses),
        "cache_hit_count": len(cache_hits),
        "cache_miss_count": len(cache_misses),
        "latency_ms": float(response.get("latency_ms") or 0.0),
        "per_agent_latency_ms": {
            item.get("agent_name"): item.get("latency_ms")
            for item in trace
            if isinstance(item, dict)
        },
        "synthesis_mode": synthesis.get("synthesis_mode"),
        "synthesis_provider": synthesis.get("provider"),
        "synthesis_fallback_used": bool(synthesis.get("fallback_used")),
        "answer_length": len(answer),
        "source_count": len(sources),
        "used_sources_count": synthesis.get("used_sources_count", 0),
        "unavailable_sources_mentioned": "Unavailable sources" in answer or "unavailable" in answer.lower(),
    }


def aggregate_query_runs(query_item: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [run for run in runs if run.get("ok")]
    first = successful[0] if successful else {}
    second = successful[1] if len(successful) >= 2 else {}
    first_latency = first.get("latency_ms")
    second_latency = second.get("latency_ms")
    latency_delta = None
    if isinstance(first_latency, (int, float)) and isinstance(second_latency, (int, float)):
        latency_delta = round(second_latency - first_latency, 2)

    return {
        "id": query_item["id"],
        "query": query_item["query"],
        "description": query_item["description"],
        "requires_uploaded_doc": query_item["requires_uploaded_doc"],
        "requires_api_keys": query_item["requires_api_keys"],
        "notes": query_item["notes"],
        "runs": runs,
        "latest": successful[-1] if successful else runs[-1],
        "first_run_latency": first_latency,
        "second_run_latency": second_latency,
        "latency_delta": latency_delta,
    }


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    latest = [item.get("latest", {}) for item in results]
    all_runs = [
        run
        for result in results
        for run in result.get("runs", [])
        if run.get("ok")
    ]
    successful = [item for item in latest if item.get("ok")]
    latencies = [float(item.get("latency_ms") or 0.0) for item in successful]
    exact = [item for item in successful if item.get("routing_exact_match")]
    partial_scores = [float(item.get("routing_partial_match_score") or 0.0) for item in successful]
    planned_scores = [float(item.get("planned_source_match_score") or 0.0) for item in successful]
    mode_matches = [item for item in successful if item.get("routing_mode_match") is True]
    trace_status_counts = {
        "success": sum(int(item.get("success_count") or 0) for item in successful),
        "error": sum(int(item.get("error_count") or 0) for item in successful),
        "timeout": sum(int(item.get("timeout_count") or 0) for item in successful),
        "skipped": sum(int(item.get("skipped_count") or 0) for item in successful),
        "unavailable": sum(int(item.get("unavailable_count") or 0) for item in successful),
    }
    slowest = sorted(
        (
            {"id": result["id"], "query": result["query"], "latency_ms": result.get("latest", {}).get("latency_ms", 0)}
            for result in results
        ),
        key=lambda item: item["latency_ms"] or 0,
        reverse=True,
    )[:5]
    failed_or_partial = [
        {
            "id": result["id"],
            "query": result["query"],
            "partial_result": result.get("latest", {}).get("partial_result", False),
            "error": result.get("latest", {}).get("error"),
        }
        for result in results
        if not result.get("latest", {}).get("ok") or result.get("latest", {}).get("partial_result")
    ]
    latency = latency_summary(latencies)

    return {
        "total_queries": len(results),
        "successful_queries": len(successful),
        "routing_exact_accuracy": round(len(exact) / len(successful), 4) if successful else 0.0,
        "routing_mode_accuracy": round(len(mode_matches) / len(successful), 4) if successful else 0.0,
        "average_partial_match_score": round(sum(partial_scores) / len(partial_scores), 4) if partial_scores else 0.0,
        "average_latency_ms": latency["average"],
        "p50_latency_ms": latency["p50"],
        "p95_latency_ms": latency["p95"],
        "cache_hit_rate": cache_hit_rate(all_runs),
        "agent_status_counts": trace_status_counts,
        "query_plan_present_count": sum(1 for item in successful if item.get("query_plan_present")),
        "average_agent_task_count": round(sum(int(item.get("agent_task_count") or 0) for item in successful) / len(successful), 2) if successful else 0.0,
        "average_planned_source_match_score": round(sum(planned_scores) / len(planned_scores), 4) if planned_scores else 0.0,
        "missing_required_agent_task_count": sum(len(item.get("missing_required_agent_tasks") or []) for item in successful),
        "synthesis_fallback_count": sum(1 for item in successful if item.get("synthesis_fallback_used")),
        "slowest_queries": slowest,
        "failed_or_partially_failed_queries": failed_or_partial,
    }


def generate_markdown_summary(payload: dict[str, Any]) -> str:
    if not payload.get("backend_available", True):
        return f"# Evaluation Summary\n\nBackend unavailable: {payload.get('error')}\n"

    summary = payload.get("summary", {})
    lines = [
        "# Evaluation Summary",
        "",
        f"- API URL: `{payload.get('api_url')}`",
        f"- Generated at: `{payload.get('generated_at')}`",
        f"- Total queries: {summary.get('total_queries', 0)}",
        f"- Routing exact accuracy: {summary.get('routing_exact_accuracy', 0)}",
        f"- Average partial match score: {summary.get('average_partial_match_score', 0)}",
        f"- Average latency ms: {summary.get('average_latency_ms', 0)}",
        f"- P50 latency ms: {summary.get('p50_latency_ms', 0)}",
        f"- P95 latency ms: {summary.get('p95_latency_ms', 0)}",
        f"- Cache hit rate: {summary.get('cache_hit_rate', 0)}",
        f"- Query plan present count: {summary.get('query_plan_present_count', 0)}",
        f"- Average agent task count: {summary.get('average_agent_task_count', 0)}",
        f"- Average planned source match score: {summary.get('average_planned_source_match_score', 0)}",
        f"- Synthesis fallback count: {summary.get('synthesis_fallback_count', 0)}",
        "",
        "## Agent Status Counts",
        "",
    ]
    for status, count in (summary.get("agent_status_counts") or {}).items():
        lines.append(f"- {status}: {count}")

    lines.extend(["", "## Slowest Queries", ""])
    for item in summary.get("slowest_queries", []):
        lines.append(f"- `{item['id']}`: {item.get('latency_ms', 0)} ms")

    lines.extend(["", "## Failed Or Partially Failed Queries", ""])
    failed = summary.get("failed_or_partially_failed_queries", [])
    if not failed:
        lines.append("- None")
    else:
        for item in failed:
            lines.append(f"- `{item['id']}` partial={item.get('partial_result')} error={item.get('error')}")

    caveats = [
        "Real API-backed metrics depend on configured API keys, network availability, and a running backend.",
        "Queries requiring uploaded documents should be run after uploading a document or with `--upload-sample-doc`.",
    ]
    lines.extend(["", "## Notes / Caveats", ""])
    lines.extend(f"- {item}" for item in caveats)
    if payload.get("upload_warning"):
        lines.append(f"- Upload warning: {payload['upload_warning']}")
    return "\n".join(lines) + "\n"


def upload_sample_document(api_url: str, session: Any, timeout: int) -> str | None:
    if not SAMPLE_DOC.exists():
        return f"Sample document not found: {SAMPLE_DOC}"
    try:
        with SAMPLE_DOC.open("rb") as handle:
            response = session.post(
                f"{api_url}/upload",
                files={"file": (SAMPLE_DOC.name, handle, "text/plain")},
                timeout=timeout,
            )
        response.raise_for_status()
        return None
    except requests.RequestException as exc:
        return f"Sample document upload failed: {exc}"


def _check_backend(api_url: str, session: Any, timeout: int) -> dict[str, Any]:
    try:
        response = session.get(f"{api_url}/health", timeout=timeout)
        response.raise_for_status()
        return {"ok": True, "error": None}
    except requests.RequestException as exc:
        return {"ok": False, "error": f"Backend unavailable at {api_url}: {exc}"}


def _write_outputs(payload: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "latest_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "latest_summary.md").write_text(
        generate_markdown_summary(payload),
        encoding="utf-8",
    )
    _write_csv(payload, output_dir / "latest_results.csv")


def _write_csv(payload: dict[str, Any], path: Path) -> None:
    rows = []
    for item in payload.get("results", []):
        latest = item.get("latest", {})
        rows.append({
            "id": item.get("id"),
            "query": item.get("query"),
            "routing_exact_match": latest.get("routing_exact_match"),
            "routing_partial_match_score": latest.get("routing_partial_match_score"),
            "latency_ms": latest.get("latency_ms"),
            "cache_hit_count": latest.get("cache_hit_count"),
            "cache_miss_count": latest.get("cache_miss_count"),
            "partial_result": latest.get("partial_result"),
            "query_plan_present": latest.get("query_plan_present"),
            "agent_task_count": latest.get("agent_task_count"),
            "planned_source_match_score": latest.get("planned_source_match_score"),
            "unavailable_count": latest.get("unavailable_count"),
            "synthesis_mode": latest.get("synthesis_mode"),
            "synthesis_fallback_used": latest.get("synthesis_fallback_used"),
        })
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "id",
            "query",
            "routing_exact_match",
            "routing_partial_match_score",
            "latency_ms",
            "cache_hit_count",
            "cache_miss_count",
            "partial_result",
            "query_plan_present",
            "agent_task_count",
            "planned_source_match_score",
            "unavailable_count",
            "synthesis_mode",
            "synthesis_fallback_used",
        ])
        writer.writeheader()
        writer.writerows(rows)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    index = (len(values) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    weight = index - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local evaluation against the Intelligent Search Engine API.")
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--bypass-cache", action="store_true")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--query-file", default=str(DEFAULT_QUERY_FILE))
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--upload-sample-doc", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    payload = run_evaluation(
        api_url=args.api_url,
        query_file=args.query_file,
        output_dir=args.output_dir,
        repeat=max(1, args.repeat),
        bypass_cache=args.bypass_cache,
        timeout=args.timeout,
        upload_sample_doc=args.upload_sample_doc,
    )
    summary_path = Path(args.output_dir) / "latest_summary.md"
    if not payload.get("backend_available", True):
        print(payload.get("error"))
        print(f"Summary written to {summary_path}")
        return 1
    print(f"Evaluation complete. Summary written to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
