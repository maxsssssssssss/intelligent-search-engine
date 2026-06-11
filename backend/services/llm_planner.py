import json
import os
import re
from typing import Any

import requests
from pydantic import ValidationError

from backend.schemas import AgentTask, QueryPlan, RoutingResult
from backend.services.query_planner import missing_required_parameters, planner_confidence


ALLOWED_AGENTS = {"local_rag", "web_search", "weather", "finance", "maps", "navigation"}
ALLOWED_ROUTING_MODES = {"single", "hybrid", "fallback"}
FORBIDDEN_FACT_KEYS = {
    "stock_price",
    "current_price",
    "price_value",
    "temperature",
    "temp",
    "weather_value",
    "forecast_value",
    "route_distance",
    "distance",
    "duration",
    "restaurant",
    "restaurant_name",
    "place_name",
}
FORBIDDEN_FACT_VALUE_PATTERN = re.compile(
    r"(\$\s*\d|\d+\s?(?:°|f\b|c\b|mph\b|km/h\b|miles?\b|minutes?\b)|rating\s+\d)",
    flags=re.IGNORECASE,
)


class DeepSeekPlanner:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        http_post=None,
        timeout: int = 20,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY")
        self.base_url = (base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")).rstrip("/")
        self.model = model or os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
        self.http_post = http_post or requests.post
        self.timeout = timeout

    def plan(
        self,
        original_query: str,
        routing_result: RoutingResult,
        deterministic_plan: QueryPlan,
    ) -> QueryPlan | None:
        if not self.api_key:
            return None
        response = self.http_post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": _system_prompt()},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "original_query": original_query,
                                "routing_result": routing_result.model_dump(mode="json"),
                                "deterministic_plan": deterministic_plan.model_dump(mode="json"),
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 700,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        content = _extract_content(response.json())
        payload = json.loads(content)
        return validate_deepseek_plan(payload, original_query, deterministic_plan)


def validate_deepseek_plan(
    payload: dict[str, Any],
    original_query: str,
    deterministic_plan: QueryPlan,
) -> QueryPlan:
    if not isinstance(payload, dict):
        raise ValueError("DeepSeek planner output must be a JSON object.")
    routing_mode = payload.get("routing_mode")
    if routing_mode not in ALLOWED_ROUTING_MODES:
        raise ValueError("DeepSeek planner returned an invalid routing_mode.")

    raw_tasks = payload.get("agent_tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError("DeepSeek planner returned no agent_tasks.")

    tasks: list[AgentTask] = []
    for raw_task in raw_tasks:
        if not isinstance(raw_task, dict):
            raise ValueError("DeepSeek planner task must be an object.")
        if raw_task.get("agent_name") not in ALLOWED_AGENTS:
            raise ValueError(f"Unsupported planner agent: {raw_task.get('agent_name')}")
        _reject_factual_live_data(raw_task)
        try:
            task = AgentTask.model_validate(raw_task)
        except ValidationError as exc:
            raise ValueError(f"Invalid planner task schema: {exc.errors()[0]['msg']}") from exc
        if not task.normalized_query.strip():
            raise ValueError(f"Planner task for {task.agent_name} has empty normalized_query.")
        tasks.append(task)

    warnings = payload.get("warnings") or []
    if not isinstance(warnings, list):
        raise ValueError("DeepSeek planner warnings must be a list.")
    safe_warnings = [str(item)[:200] for item in warnings]
    missing = _missing_parameters_for_tasks(tasks)
    confidence = max(deterministic_plan.planner_confidence, planner_confidence(tasks, missing))
    return QueryPlan(
        original_query=original_query,
        routing_mode=str(routing_mode),
        agent_tasks=tasks,
        warnings=[*safe_warnings, "DeepSeek planner fallback produced structured parsing only; no live facts were generated."],
        missing_parameters=missing,
        planner_confidence=confidence,
        planner_provider="deepseek",
        planner_fallback_used=True,
    )


def _missing_parameters_for_tasks(tasks: list[AgentTask]) -> dict[str, list[str]]:
    missing: dict[str, list[str]] = {}
    for task in tasks:
        values = missing_required_parameters(task)
        if values:
            missing[task.agent_name] = values
    return missing


def _extract_content(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("DeepSeek planner returned no choices.")
    message = choices[0].get("message", {})
    content = str(message.get("content") or "").strip()
    if not content:
        raise ValueError("DeepSeek planner returned empty content.")
    if content.startswith("```"):
        raise ValueError("DeepSeek planner must return strict JSON without code fences.")
    return content


def _reject_factual_live_data(value: Any) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            key_text = str(key).lower()
            if key_text in FORBIDDEN_FACT_KEYS:
                raise ValueError(f"DeepSeek planner included unsupported factual field: {key}")
            _reject_factual_live_data(nested)
    elif isinstance(value, list):
        for nested in value:
            _reject_factual_live_data(nested)
    elif isinstance(value, str):
        if FORBIDDEN_FACT_VALUE_PATTERN.search(value):
            raise ValueError("DeepSeek planner included unsupported factual live-data value.")


def _system_prompt() -> str:
    return (
        "Return strict JSON only. You are a query-planning parser, not a factual data provider. "
        "Only extract intent and parameters for local_rag, web_search, weather, finance, maps, and navigation. "
        "Never include stock prices, weather values, route distances, durations, restaurants, places, latest news facts, or any live-data facts. "
        "If unsure, keep parameters empty and add warnings."
    )
