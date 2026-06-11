import asyncio
import time

from backend.services.agent_executor import AgentExecutor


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
    assert "No agent is implemented" in outcomes[0].trace.error
