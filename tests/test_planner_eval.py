import json

from eval import run_planner_eval


def test_parameter_accuracy_scores_expected_parameters() -> None:
    metrics = run_planner_eval.parameter_accuracy(
        {"finance": {"ticker": "NVDA"}, "weather": {"location": "New York City, NY, USA"}},
        [
            {"agent_name": "finance", "parameters": {"ticker": "NVDA"}},
            {"agent_name": "weather", "parameters": {"location": "New York"}},
        ],
    )

    assert metrics == {"matches": 1, "total": 2, "accuracy": 0.5}


def test_evaluate_query_returns_planner_metrics() -> None:
    result = run_planner_eval.evaluate_query(
        {
            "id": "finance",
            "query": "What is Nvidia's stock price?",
            "expected_routing_mode": "single",
            "expected_agent_tasks": ["finance"],
            "expected_sources": ["finance"],
            "expected_parameters": {"finance": {"ticker": "NVDA"}},
            "notes": "",
        }
    )

    assert result["source_exact_match"] is True
    assert result["routing_mode_match"] is True
    assert result["agent_task_count_match"] is True
    assert result["parameter_accuracy"] == 1.0
    assert result["normalized_query_present"] is True
    assert result["query_plan"]["planner_provider"] == "deterministic"


def test_run_planner_evaluation_writes_outputs(tmp_path) -> None:
    query_file = tmp_path / "planner_queries.json"
    query_file.write_text(
        json.dumps(
            [
                {
                    "id": "web",
                    "query": "Search the latest news about AI agents",
                    "expected_routing_mode": "single",
                    "expected_agent_tasks": ["web_search"],
                    "expected_sources": ["web_search"],
                    "expected_parameters": {"web_search": {"freshness": "latest"}},
                    "notes": "",
                }
            ]
        ),
        encoding="utf-8",
    )

    payload = run_planner_eval.run_planner_evaluation(query_file=query_file, output_dir=tmp_path / "results")

    assert payload["summary"]["total_queries"] == 1
    assert payload["summary"]["source_exact_accuracy"] == 1.0
    assert (tmp_path / "results" / "latest_planner_results.json").exists()
    assert (tmp_path / "results" / "latest_planner_summary.md").exists()
