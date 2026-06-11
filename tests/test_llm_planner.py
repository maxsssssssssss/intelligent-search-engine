import json

import pytest

from backend.schemas import AgentTask, QueryPlan
from backend.services.llm_planner import DeepSeekPlanner, validate_deepseek_plan
from backend.services.router import route_query


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self.data


def deterministic_plan() -> QueryPlan:
    return QueryPlan(
        original_query="What is the stock price?",
        routing_mode="single",
        agent_tasks=[
            AgentTask(
                agent_name="finance",
                task_query="stock price",
                normalized_query="stock price",
                parameters={"ticker": None},
            )
        ],
        missing_parameters={"finance": ["ticker"]},
        planner_confidence=0.77,
    )


def deepseek_response(payload: dict) -> dict:
    return {
        "choices": [
            {
                "message": {
                    "content": json.dumps(payload),
                }
            }
        ]
    }


def valid_payload() -> dict:
    return {
        "routing_mode": "single",
        "agent_tasks": [
            {
                "agent_name": "finance",
                "task_query": "Nvidia stock price",
                "normalized_query": "NVDA stock price",
                "parameters": {"ticker": "NVDA", "company": "Nvidia"},
                "priority": 1,
                "required": True,
            }
        ],
        "warnings": [],
    }


def test_valid_mocked_deepseek_plan_is_accepted() -> None:
    plan = validate_deepseek_plan(valid_payload(), "What is the stock price?", deterministic_plan())

    assert plan.planner_provider == "deepseek"
    assert plan.planner_fallback_used is True
    assert plan.agent_tasks[0].parameters["ticker"] == "NVDA"
    assert plan.missing_parameters == {}


def test_deepseek_planner_parses_strict_json_response() -> None:
    def fake_post(url, headers=None, json=None, timeout=20):
        assert headers["Authorization"] == "Bearer test-key"
        return FakeResponse(deepseek_response(valid_payload()))

    planner = DeepSeekPlanner(api_key="test-key", http_post=fake_post)

    plan = planner.plan("What is the stock price?", route_query("What is the stock price?"), deterministic_plan())

    assert plan is not None
    assert plan.planner_provider == "deepseek"


def test_invalid_deepseek_json_is_rejected() -> None:
    def fake_post(url, headers=None, json=None, timeout=20):
        return FakeResponse({"choices": [{"message": {"content": "not json"}}]})

    planner = DeepSeekPlanner(api_key="test-key", http_post=fake_post)

    with pytest.raises(json.JSONDecodeError):
        planner.plan("What is the stock price?", route_query("What is the stock price?"), deterministic_plan())


def test_deepseek_output_with_unsupported_agent_is_rejected() -> None:
    payload = valid_payload()
    payload["agent_tasks"][0]["agent_name"] = "image_search"

    with pytest.raises(ValueError, match="Unsupported planner agent"):
        validate_deepseek_plan(payload, "Find an image", deterministic_plan())


def test_deepseek_output_with_factual_live_data_is_rejected() -> None:
    payload = valid_payload()
    payload["agent_tasks"][0]["parameters"]["stock_price"] = "$208.19"

    with pytest.raises(ValueError, match="unsupported factual"):
        validate_deepseek_plan(payload, "What is Nvidia stock price?", deterministic_plan())


def test_deepseek_output_with_code_fence_is_rejected() -> None:
    def fake_post(url, headers=None, json=None, timeout=20):
        return FakeResponse({"choices": [{"message": {"content": "```json\n{}\n```"}}]})

    planner = DeepSeekPlanner(api_key="test-key", http_post=fake_post)

    with pytest.raises(ValueError, match="strict JSON"):
        planner.plan("What is the stock price?", route_query("What is the stock price?"), deterministic_plan())
