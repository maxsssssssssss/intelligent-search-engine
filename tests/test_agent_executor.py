import asyncio
import time

from backend.schemas import AgentResult
from backend.services.agent_executor import AgentExecutor
from backend.services.cache_service import CacheService


def test_executor_runs_multiple_mock_agents_concurrently() -> None:
    executor = AgentExecutor(timeout_seconds=1.0)

    def slow_agent() -> list[str]:
        time.sleep(0.2)
        return ["ok"]

    started_at = time.perf_counter()
    outcomes = asyncio.run(
        executor.run(
            ["web_search", "weather"],
            {
                "web_search": slow_agent,
                "weather": slow_agent,
            },
        )
    )
    elapsed = time.perf_counter() - started_at

    assert elapsed < 0.35
    assert {outcome.source for outcome in outcomes} == {"web_search", "weather"}
    assert {outcome.status for outcome in outcomes} == {"success"}
    assert all(outcome.trace.result_count == 1 for outcome in outcomes)


def test_executor_timeout_returns_partial_results() -> None:
    executor = AgentExecutor(timeout_seconds=0.05)

    def fast_agent() -> list[str]:
        return ["ok"]

    def slow_agent() -> list[str]:
        time.sleep(0.2)
        return ["late"]

    outcomes = asyncio.run(
        executor.run(
            ["weather", "finance"],
            {
                "weather": fast_agent,
                "finance": slow_agent,
            },
        )
    )
    by_source = {outcome.source: outcome for outcome in outcomes}

    assert by_source["weather"].status == "success"
    assert by_source["finance"].status == "timeout"
    assert by_source["finance"].trace.error == "timeout"
    assert by_source["finance"].result[0].error == "timeout"
    assert by_source["finance"].result[0].status == "timeout"


def test_executor_error_does_not_crash_other_agents() -> None:
    executor = AgentExecutor(timeout_seconds=1.0)

    def working_agent() -> list[str]:
        return ["ok"]

    def failing_agent() -> list[str]:
        raise RuntimeError("provider failed")

    outcomes = asyncio.run(
        executor.run(
            ["maps", "navigation"],
            {
                "maps": failing_agent,
                "navigation": working_agent,
            },
        )
    )
    by_source = {outcome.source: outcome for outcome in outcomes}

    assert by_source["navigation"].status == "success"
    assert by_source["maps"].status == "error"
    assert by_source["maps"].trace.error == "provider failed"
    assert by_source["maps"].result[0].error == "provider failed"


def test_executor_marks_missing_agent_as_skipped() -> None:
    executor = AgentExecutor(timeout_seconds=1.0)

    outcomes = asyncio.run(executor.run(["image_search"], {}))

    assert outcomes[0].source == "image_search"
    assert outcomes[0].status == "skipped"
    assert outcomes[0].trace.status == "skipped"
    assert outcomes[0].trace.error == "image_search is planned but not implemented"


def test_executor_uses_cache_on_repeated_external_query(tmp_path) -> None:
    executor = AgentExecutor(timeout_seconds=1.0)
    cache = CacheService(cache_dir=tmp_path / "cache")
    calls = {"count": 0}

    def web_agent() -> list[AgentResult]:
        calls["count"] += 1
        return [
            AgentResult(
                agent_name="web_search",
                content="AI news",
                sources=["https://example.com/ai"],
                confidence=0.8,
                source_type="web_search",
                title="AI news",
                snippet="AI agents are in the news.",
                url="https://example.com/ai",
            )
        ]

    contexts = {"web_search": {"query": "latest news ai", "params": {"topic": "ai"}}}

    first = asyncio.run(
        executor.run(
            ["web_search"],
            {"web_search": web_agent},
            cache_service=cache,
            cache_contexts=contexts,
        )
    )
    second = asyncio.run(
        executor.run(
            ["web_search"],
            {"web_search": web_agent},
            cache_service=cache,
            cache_contexts=contexts,
        )
    )

    assert calls["count"] == 1
    assert first[0].trace.cache_hit is False
    assert second[0].trace.cache_hit is True
    assert second[0].result[0].url == "https://example.com/ai"
    assert second[0].trace.cache_key == first[0].trace.cache_key


def test_executor_bypass_cache_refreshes_cached_external_query(tmp_path) -> None:
    executor = AgentExecutor(timeout_seconds=1.0)
    cache = CacheService(cache_dir=tmp_path / "cache")
    calls = {"count": 0}

    def finance_agent() -> list[AgentResult]:
        calls["count"] += 1
        return [
            AgentResult(
                agent_name="finance",
                content=f"Quote call {calls['count']}",
                sources=["https://finance.example.com"],
                confidence=0.8,
                source_type="finance",
                snippet=f"Quote call {calls['count']}",
            )
        ]

    contexts = {"finance": {"query": "NVDA", "params": {"ticker": "NVDA"}}}
    asyncio.run(
        executor.run(
            ["finance"],
            {"finance": finance_agent},
            cache_service=cache,
            cache_contexts=contexts,
        )
    )
    refreshed = asyncio.run(
        executor.run(
            ["finance"],
            {"finance": finance_agent},
            cache_service=cache,
            cache_contexts=contexts,
            bypass_cache=True,
        )
    )

    assert calls["count"] == 2
    assert refreshed[0].trace.cache_hit is False
    assert refreshed[0].result[0].content == "Quote call 2"


def test_executor_does_not_cache_failed_agent_result(tmp_path) -> None:
    executor = AgentExecutor(timeout_seconds=1.0)
    cache = CacheService(cache_dir=tmp_path / "cache")
    calls = {"count": 0}

    def failing_web_agent() -> list[AgentResult]:
        calls["count"] += 1
        return [
            AgentResult(
                agent_name="web_search",
                content="Web failed",
                sources=[],
                confidence=0.0,
                source_type="web_search",
                error="provider unavailable",
            )
        ]

    contexts = {"web_search": {"query": "latest news ai", "params": {}}}

    first = asyncio.run(
        executor.run(
            ["web_search"],
            {"web_search": failing_web_agent},
            cache_service=cache,
            cache_contexts=contexts,
        )
    )
    second = asyncio.run(
        executor.run(
            ["web_search"],
            {"web_search": failing_web_agent},
            cache_service=cache,
            cache_contexts=contexts,
        )
    )

    assert calls["count"] == 2
    assert first[0].trace.cache_hit is False
    assert second[0].trace.cache_hit is False
