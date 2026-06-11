from backend.schemas import AgentTask, QueryPlan
from backend.services.query_planner import create_query_plan, create_deterministic_query_plan, is_deepseek_agent_parsing_enabled
from backend.services.router import route_query


def _task(plan, agent_name: str):
    return next(task for task in plan.agent_tasks if task.agent_name == agent_name)


def test_query_planner_single_agent_web_query() -> None:
    routing = route_query("Search the latest news about AI agents")

    plan = create_query_plan("Search the latest news about AI agents", routing)

    assert plan.routing_mode == "single"
    assert [task.agent_name for task in plan.agent_tasks] == ["web_search"]
    assert _task(plan, "web_search").normalized_query == "latest news AI agents"
    assert _task(plan, "web_search").parameters["freshness"] == "latest"
    assert plan.planner_provider == "deterministic"
    assert plan.planner_confidence >= 0.9
    assert plan.missing_parameters == {}


def test_query_planner_web_and_finance_query() -> None:
    query = "Search the latest news about Nvidia and tell me Nvidia's current stock price."
    routing = route_query(query)

    plan = create_query_plan(query, routing)

    assert plan.routing_mode == "hybrid"
    assert [task.agent_name for task in plan.agent_tasks] == ["web_search", "finance"]
    assert _task(plan, "web_search").normalized_query == "latest news Nvidia"
    assert _task(plan, "finance").normalized_query == "NVDA stock price"
    assert _task(plan, "finance").parameters["ticker"] == "NVDA"


def test_query_planner_local_rag_and_weather_query() -> None:
    query = "According to the uploaded document and what is the weather in New York tomorrow?"
    routing = route_query(query, indexed_documents_available=True)

    plan = create_query_plan(query, routing)

    assert {"local_rag", "weather"}.issubset({task.agent_name for task in plan.agent_tasks})
    assert _task(plan, "weather").normalized_query == "weather in New York City, NY, USA tomorrow"
    assert _task(plan, "weather").parameters["location"] == "New York City, NY, USA"


def test_query_planner_maps_and_navigation_query() -> None:
    query = "Find restaurants near Princeton and give me directions from Edison NJ to Princeton."
    routing = route_query(query)

    plan = create_query_plan(query, routing)

    assert {"maps", "navigation"}.issubset({task.agent_name for task in plan.agent_tasks})
    assert _task(plan, "maps").parameters["location"] == "Princeton, NJ, USA"
    assert _task(plan, "navigation").parameters["origin"] == "Edison, NJ, USA"
    assert _task(plan, "navigation").parameters["destination"] == "Princeton, NJ, USA"


def test_query_planner_full_multi_agent_query() -> None:
    query = (
        "Search the latest news about Nvidia, tell me Nvidia's current stock price, "
        "and tell me the weather in New York tomorrow."
    )
    routing = route_query(query)

    plan = create_query_plan(query, routing)

    assert {"web_search", "finance", "weather"}.issubset({task.agent_name for task in plan.agent_tasks})
    assert _task(plan, "web_search").parameters["topic"] == "Nvidia"
    assert _task(plan, "finance").parameters["ticker"] == "NVDA"
    assert _task(plan, "weather").parameters["date"] == "tomorrow"


def test_query_planner_full_stress_query_keeps_web_topic_separate_from_finance() -> None:
    query = (
        "According to the uploaded document, search the latest news about AI agents, "
        "check Nvidia's stock price, tell me the weather in New York tomorrow, "
        "find restaurants near Princeton, and give directions from Edison NJ to Princeton."
    )
    routing = route_query(query, indexed_documents_available=True)

    plan = create_query_plan(query, routing)

    assert _task(plan, "web_search").normalized_query == "latest news AI agents"
    assert _task(plan, "web_search").parameters["topic"] == "AI agents"
    assert _task(plan, "finance").parameters["ticker"] == "NVDA"


def test_deepseek_agent_parsing_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_AGENT_PARSING_ENABLED", raising=False)

    assert is_deepseek_agent_parsing_enabled() is False


def test_planner_missing_ticker_produces_missing_parameters() -> None:
    query = "What is the stock price?"
    routing = route_query(query)

    plan = create_deterministic_query_plan(query, routing)

    assert plan.missing_parameters == {"finance": ["ticker"]}
    assert plan.planner_confidence < 0.9


def test_planner_missing_weather_location_produces_missing_parameters() -> None:
    query = "Will it rain tomorrow? Give me the weather forecast."
    routing = route_query(query)

    plan = create_deterministic_query_plan(query, routing)

    assert plan.missing_parameters == {"weather": ["location"]}
    assert plan.planner_confidence < 0.9


def test_deepseek_planner_not_called_when_deterministic_confidence_is_high(monkeypatch) -> None:
    class ExplodingPlanner:
        def __init__(self, *args, **kwargs) -> None:
            raise AssertionError("DeepSeek planner should not be constructed")

    import backend.services.llm_planner as llm_planner

    monkeypatch.setenv("DEEPSEEK_AGENT_PARSING_ENABLED", "true")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(llm_planner, "DeepSeekPlanner", ExplodingPlanner)

    plan = create_query_plan("Search the latest news about AI agents", route_query("Search the latest news about AI agents"))

    assert plan.planner_provider == "deterministic"
    assert plan.planner_fallback_used is False


def test_deepseek_planner_called_for_missing_parameters_when_enabled(monkeypatch) -> None:
    class FakePlanner:
        def plan(self, original_query, routing_result, deterministic_plan):
            return QueryPlan(
                original_query=original_query,
                routing_mode="single",
                agent_tasks=[
                    AgentTask(
                        agent_name="finance",
                        task_query="NVDA stock price",
                        normalized_query="NVDA stock price",
                        parameters={"ticker": "NVDA", "company": "Nvidia"},
                    )
                ],
                planner_provider="deepseek",
                planner_fallback_used=True,
                planner_confidence=0.95,
            )

    import backend.services.llm_planner as llm_planner

    monkeypatch.setenv("DEEPSEEK_AGENT_PARSING_ENABLED", "true")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(llm_planner, "DeepSeekPlanner", FakePlanner)

    plan = create_query_plan("What is the stock price?", route_query("What is the stock price?"))

    assert plan.planner_provider == "deepseek"
    assert plan.planner_fallback_used is True
    assert _task(plan, "finance").parameters["ticker"] == "NVDA"


def test_invalid_deepseek_planner_falls_back_to_deterministic_plan(monkeypatch) -> None:
    class InvalidPlanner:
        def plan(self, original_query, routing_result, deterministic_plan):
            raise ValueError("invalid planner JSON")

    import backend.services.llm_planner as llm_planner

    monkeypatch.setenv("DEEPSEEK_AGENT_PARSING_ENABLED", "true")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(llm_planner, "DeepSeekPlanner", InvalidPlanner)

    plan = create_query_plan("What is the stock price?", route_query("What is the stock price?"))

    assert plan.planner_provider == "deterministic"
    assert plan.planner_fallback_used is False
    assert plan.planner_validation_error == "invalid planner JSON"
    assert plan.missing_parameters == {"finance": ["ticker"]}
