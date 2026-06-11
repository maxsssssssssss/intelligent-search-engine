import importlib.util
from pathlib import Path

import pytest
import requests


RUNNER_PATH = Path(__file__).resolve().parents[1] / "eval" / "run_eval.py"
spec = importlib.util.spec_from_file_location("eval_run_eval", RUNNER_PATH)
eval_runner = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(eval_runner)


def test_eval_queries_load_correctly() -> None:
    queries = eval_runner.load_queries(Path(__file__).resolve().parents[1] / "eval" / "test_queries.json")

    assert queries
    assert {"id", "query", "expected_sources", "requires_uploaded_doc"} <= set(queries[0])


def test_routing_exact_and_partial_match_calculation() -> None:
    assert eval_runner.routing_exact_match(["finance", "web_search"], ["web_search", "finance"]) is True
    assert eval_runner.routing_exact_match(["finance"], ["web_search"]) is False
    assert eval_runner.routing_partial_match_score(["finance", "web_search"], ["finance", "weather"]) == 0.3333


def test_cache_hit_rate_calculation() -> None:
    assert eval_runner.cache_hit_rate([
        {"cache_hit_count": 1, "cache_miss_count": 1},
        {"cache_hit_count": 2, "cache_miss_count": 0},
    ]) == 0.75


def test_latency_summary_calculation() -> None:
    summary = eval_runner.latency_summary([100, 200, 300, 400])

    assert summary["average"] == 250
    assert summary["p50"] == 250
    assert summary["p95"] > 300


def test_markdown_summary_generation() -> None:
    markdown = eval_runner.generate_markdown_summary(
        {
            "backend_available": True,
            "api_url": "http://test",
            "generated_at": "now",
            "summary": {
                "total_queries": 1,
                "routing_exact_accuracy": 1.0,
                "average_partial_match_score": 1.0,
                "average_latency_ms": 123,
                "p50_latency_ms": 123,
                "p95_latency_ms": 123,
                "cache_hit_rate": 0.5,
                "synthesis_fallback_count": 0,
                "agent_status_counts": {"success": 1, "error": 0, "timeout": 0, "skipped": 0},
                "slowest_queries": [{"id": "q1", "latency_ms": 123}],
                "failed_or_partially_failed_queries": [],
            },
        }
    )

    assert "# Evaluation Summary" in markdown
    assert "Routing exact accuracy" in markdown
    assert "`q1`" in markdown


class FakeResponse:
    def __init__(self, data=None, status_code: int = 200) -> None:
        self.data = data or {}
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self.data


class FakeSession:
    def __init__(self, unavailable: bool = False) -> None:
        self.unavailable = unavailable
        self.posts = []

    def get(self, url, timeout=60):
        if self.unavailable:
            raise requests.ConnectionError("not running")
        return FakeResponse({"status": "ok"})

    def post(self, url, json=None, files=None, timeout=60):
        self.posts.append((url, json, files))
        return FakeResponse(
            {
                "query": json["query"],
                "routing_result": {
                    "selected_sources": ["web_search"],
                    "routing_mode": "single",
                },
                "used_agents": ["web_search"],
                "agent_trace": [
                    {
                        "agent_name": "web_search",
                        "status": "success",
                        "latency_ms": 10,
                        "result_count": 1,
                        "cache_hit": len(self.posts) > 1,
                    }
                ],
                "agent_results": [
                    {
                        "agent_name": "web_search",
                        "source_type": "web_search",
                        "title": "AI news",
                        "snippet": "AI agents news.",
                        "url": "https://example.com",
                    }
                ],
                "query_plan": {
                    "original_query": json["query"],
                    "routing_mode": "single",
                    "agent_tasks": [
                        {
                            "agent_name": "web_search",
                            "task_query": "latest news AI agents",
                            "normalized_query": "latest news AI agents",
                            "parameters": {"topic": "AI agents", "freshness": "latest"},
                            "priority": 1,
                            "required": True,
                        }
                    ],
                    "warnings": [],
                },
                "sources": ["https://example.com"],
                "answer": "Web search findings: AI agents news.",
                "latency_ms": 100 if len(self.posts) == 1 else 50,
                "synthesis_metadata": {
                    "synthesis_mode": "deterministic",
                    "provider": "local",
                    "fallback_used": False,
                    "used_sources_count": 1,
                },
            }
        )


def test_eval_runner_handles_mocked_api_responses(tmp_path) -> None:
    query_file = tmp_path / "queries.json"
    query_file.write_text(
        """
        [
          {
            "id": "web",
            "query": "Search the latest news about AI agents.",
            "expected_sources": ["web_search"],
            "expected_routing_mode": "single",
            "description": "web",
            "requires_uploaded_doc": false,
            "requires_api_keys": [],
            "notes": ""
          }
        ]
        """,
        encoding="utf-8",
    )

    payload = eval_runner.run_evaluation(
        api_url="http://test",
        query_file=query_file,
        output_dir=tmp_path / "results",
        repeat=2,
        session=FakeSession(),
    )

    assert payload["backend_available"] is True
    assert payload["summary"]["routing_exact_accuracy"] == 1.0
    assert payload["summary"]["cache_hit_rate"] == 0.5
    assert payload["summary"]["query_plan_present_count"] == 1
    assert payload["summary"]["average_agent_task_count"] == 1.0
    assert payload["results"][0]["latest"]["planned_source_match_score"] == 1.0
    assert payload["results"][0]["first_run_latency"] == 100
    assert payload["results"][0]["second_run_latency"] == 50
    assert (tmp_path / "results" / "latest_results.json").exists()
    assert (tmp_path / "results" / "latest_summary.md").exists()


def test_eval_runner_handles_backend_unavailable_gracefully(tmp_path) -> None:
    payload = eval_runner.run_evaluation(
        api_url="http://test",
        output_dir=tmp_path / "results",
        session=FakeSession(unavailable=True),
    )

    assert payload["backend_available"] is False
    assert "Backend unavailable" in payload["error"]
    assert (tmp_path / "results" / "latest_summary.md").exists()


def test_calculate_run_metrics_extracts_synthesis_and_partial_result() -> None:
    metrics = eval_runner.calculate_run_metrics(
        {"expected_sources": ["web_search"], "expected_routing_mode": "single"},
        {
            "routing_result": {"selected_sources": ["web_search"], "routing_mode": "single"},
            "used_agents": ["web_search"],
            "agent_trace": [{"agent_name": "web_search", "status": "timeout", "latency_ms": 10, "cache_hit": False}],
            "query_plan": {
                "agent_tasks": [
                    {"agent_name": "web_search", "required": True}
                ]
            },
            "sources": [],
            "answer": "Unavailable sources: web_search timeout",
            "latency_ms": 10,
            "synthesis_metadata": {"synthesis_mode": "deterministic", "provider": "local", "fallback_used": True, "used_sources_count": 0},
        },
    )

    assert metrics["routing_exact_match"] is True
    assert metrics["query_plan_present"] is True
    assert metrics["agent_task_count"] == 1
    assert metrics["planned_source_match_score"] == 1.0
    assert metrics["timeout_count"] == 1
    assert metrics["partial_result"] is False
    assert metrics["synthesis_fallback_used"] is True
    assert metrics["unavailable_sources_mentioned"] is True
