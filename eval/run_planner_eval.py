from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.query_planner import create_query_plan
from backend.services.router import route_query


DEFAULT_QUERY_FILE = Path(__file__).with_name("planner_test_queries.json")
DEFAULT_OUTPUT_DIR = Path(__file__).with_name("results")


def load_planner_queries(path: str | Path = DEFAULT_QUERY_FILE) -> list[dict[str, Any]]:
    query_path = Path(path)
    data = json.loads(query_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Planner evaluation query file must contain a list.")
    required = {"id", "query", "expected_routing_mode", "expected_agent_tasks", "expected_sources", "expected_parameters", "notes"}
    for item in data:
        missing = required - set(item)
        if missing:
            raise ValueError(f"Planner query {item.get('id', '<unknown>')} missing fields: {sorted(missing)}")
    return data


def run_planner_evaluation(
    query_file: str | Path = DEFAULT_QUERY_FILE,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    queries = load_planner_queries(query_file)
    results = [evaluate_query(item) for item in queries]
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "query_file": str(query_file),
        "results": results,
        "summary": summarize_results(results),
    }
    write_outputs(payload, Path(output_dir))
    return payload


def evaluate_query(query_item: dict[str, Any]) -> dict[str, Any]:
    routing = route_query(
        query_item["query"],
        indexed_documents_available=query_item.get("indexed_documents_available"),
    )
    plan = create_query_plan(query_item["query"], routing)
    tasks = [task.model_dump(mode="json") for task in plan.agent_tasks]
    planned_agents = [task["agent_name"] for task in tasks]
    expected_agents = list(query_item.get("expected_agent_tasks") or [])
    expected_sources = list(query_item.get("expected_sources") or [])
    expected_params = query_item.get("expected_parameters") or {}

    param_metrics = parameter_accuracy(expected_params, tasks)
    return {
        "id": query_item["id"],
        "query": query_item["query"],
        "notes": query_item.get("notes", ""),
        "expected_sources": expected_sources,
        "planned_sources": planned_agents,
        "source_exact_match": set(expected_sources) == set(planned_agents),
        "source_partial_match_score": partial_match_score(expected_sources, planned_agents),
        "expected_routing_mode": query_item["expected_routing_mode"],
        "planned_routing_mode": plan.routing_mode,
        "routing_mode_match": query_item["expected_routing_mode"] == plan.routing_mode,
        "expected_agent_task_count": len(expected_agents),
        "agent_task_count": len(tasks),
        "agent_task_count_match": len(expected_agents) == len(tasks),
        "missing_task_count": len(set(expected_agents) - set(planned_agents)),
        "extra_task_count": len(set(planned_agents) - set(expected_agents)),
        "parameter_accuracy": param_metrics["accuracy"],
        "parameter_matches": param_metrics["matches"],
        "parameter_total": param_metrics["total"],
        "normalized_query_present": all(bool(task.get("normalized_query")) for task in tasks),
        "planner_warning_count": len(plan.warnings),
        "deepseek_fallback_triggered": bool(plan.planner_fallback_used),
        "planner_provider": plan.planner_provider,
        "planner_confidence": plan.planner_confidence,
        "missing_parameters": plan.missing_parameters,
        "query_plan": plan.model_dump(mode="json"),
    }


def parameter_accuracy(expected_parameters: dict[str, dict[str, Any]], tasks: list[dict[str, Any]]) -> dict[str, Any]:
    if not expected_parameters:
        return {"matches": 0, "total": 0, "accuracy": 1.0}
    by_agent = {task.get("agent_name"): task for task in tasks}
    total = 0
    matches = 0
    for agent_name, expected in expected_parameters.items():
        actual = (by_agent.get(agent_name) or {}).get("parameters") or {}
        for key, expected_value in expected.items():
            total += 1
            if actual.get(key) == expected_value:
                matches += 1
    return {
        "matches": matches,
        "total": total,
        "accuracy": round(matches / total, 4) if total else 1.0,
    }


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    if not total:
        return {}
    return {
        "total_queries": total,
        "source_exact_accuracy": average_bool(results, "source_exact_match"),
        "average_source_partial_match_score": average_float(results, "source_partial_match_score"),
        "routing_mode_accuracy": average_bool(results, "routing_mode_match"),
        "agent_task_count_accuracy": average_bool(results, "agent_task_count_match"),
        "missing_task_count": sum(int(item["missing_task_count"]) for item in results),
        "extra_task_count": sum(int(item["extra_task_count"]) for item in results),
        "average_parameter_accuracy": average_float(results, "parameter_accuracy"),
        "normalized_query_present_rate": average_bool(results, "normalized_query_present"),
        "planner_warning_count": sum(int(item["planner_warning_count"]) for item in results),
        "deepseek_fallback_count": sum(1 for item in results if item["deepseek_fallback_triggered"]),
        "average_planner_confidence": average_float(results, "planner_confidence"),
    }


def partial_match_score(expected: list[str], actual: list[str]) -> float:
    expected_set = set(expected)
    actual_set = set(actual)
    if not expected_set and not actual_set:
        return 1.0
    if not expected_set or not actual_set:
        return 0.0
    return round(len(expected_set & actual_set) / len(expected_set | actual_set), 4)


def average_bool(items: list[dict[str, Any]], key: str) -> float:
    return round(sum(1 for item in items if item.get(key)) / len(items), 4) if items else 0.0


def average_float(items: list[dict[str, Any]], key: str) -> float:
    values = [float(item.get(key) or 0.0) for item in items]
    return round(sum(values) / len(values), 4) if values else 0.0


def write_outputs(payload: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "latest_planner_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "latest_planner_summary.md").write_text(
        generate_markdown_summary(payload),
        encoding="utf-8",
    )


def generate_markdown_summary(payload: dict[str, Any]) -> str:
    summary = payload.get("summary", {})
    lines = [
        "# Planner Evaluation Summary",
        "",
        f"- Generated at: `{payload.get('generated_at')}`",
        f"- Total queries: {summary.get('total_queries', 0)}",
        f"- Source exact accuracy: {summary.get('source_exact_accuracy', 0)}",
        f"- Average source partial match score: {summary.get('average_source_partial_match_score', 0)}",
        f"- Routing mode accuracy: {summary.get('routing_mode_accuracy', 0)}",
        f"- Agent task count accuracy: {summary.get('agent_task_count_accuracy', 0)}",
        f"- Average parameter accuracy: {summary.get('average_parameter_accuracy', 0)}",
        f"- Normalized query present rate: {summary.get('normalized_query_present_rate', 0)}",
        f"- Planner warning count: {summary.get('planner_warning_count', 0)}",
        f"- DeepSeek fallback count: {summary.get('deepseek_fallback_count', 0)}",
        f"- Average planner confidence: {summary.get('average_planner_confidence', 0)}",
        "",
        "## Mismatches",
        "",
    ]
    mismatches = [
        item for item in payload.get("results", [])
        if not item.get("source_exact_match") or not item.get("routing_mode_match") or item.get("parameter_accuracy") != 1.0
    ]
    if not mismatches:
        lines.append("- None")
    else:
        for item in mismatches:
            lines.append(
                f"- `{item['id']}` source_exact={item['source_exact_match']} "
                f"routing_mode_match={item['routing_mode_match']} parameter_accuracy={item['parameter_accuracy']}"
            )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run deterministic Query Planner evaluation.")
    parser.add_argument("--query-file", default=str(DEFAULT_QUERY_FILE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    payload = run_planner_evaluation(query_file=args.query_file, output_dir=args.output_dir)
    print(f"Planner evaluation complete. Summary written to {Path(args.output_dir) / 'latest_planner_summary.md'}")
    return 0 if payload.get("summary", {}).get("source_exact_accuracy", 0) >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
