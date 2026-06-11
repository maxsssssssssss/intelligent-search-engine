import asyncio
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from backend.schemas import AgentResult, AgentTrace


AgentHandler = Callable[[], Any]


@dataclass(frozen=True)
class AgentExecutionOutcome:
    source: str
    status: str
    result: Any
    trace: AgentTrace


class AgentExecutor:
    def __init__(self, timeout_seconds: float = 10.0) -> None:
        self.timeout_seconds = timeout_seconds

    async def run(
        self,
        selected_sources: list[str],
        handlers: dict[str, AgentHandler],
        skipped: dict[str, str] | None = None,
    ) -> list[AgentExecutionOutcome]:
        skipped = skipped or {}
        concrete_sources = _unique_sources(source for source in selected_sources if source != "hybrid")
        outcomes: list[AgentExecutionOutcome] = []
        tasks = []

        for source in concrete_sources:
            if source in skipped:
                outcomes.append(_skipped_outcome(source, skipped[source]))
                continue
            handler = handlers.get(source)
            if handler is None:
                outcomes.append(_skipped_outcome(source, "No agent is implemented for this source."))
                continue
            tasks.append(asyncio.create_task(self._run_one(source, handler)))

        if tasks:
            outcomes.extend(await asyncio.gather(*tasks))

        return outcomes

    async def _run_one(self, source: str, handler: AgentHandler) -> AgentExecutionOutcome:
        started_at = perf_counter()
        try:
            result = await asyncio.wait_for(_call_handler(handler), timeout=self.timeout_seconds)
        except asyncio.TimeoutError:
            latency_ms = _elapsed_ms(started_at)
            result = _error_agent_result(source, "timeout", "timeout", latency_ms)
            return AgentExecutionOutcome(
                source=source,
                status="timeout",
                result=result,
                trace=AgentTrace(
                    agent_name=source,
                    status="timeout",
                    latency_ms=latency_ms,
                    result_count=1,
                    error="timeout",
                ),
            )
        except Exception as exc:
            latency_ms = _elapsed_ms(started_at)
            error = str(exc) or exc.__class__.__name__
            result = _error_agent_result(source, error, "error", latency_ms)
            return AgentExecutionOutcome(
                source=source,
                status="error",
                result=result,
                trace=AgentTrace(
                    agent_name=source,
                    status="error",
                    latency_ms=latency_ms,
                    result_count=1,
                    error=error,
                ),
            )

        latency_ms = _elapsed_ms(started_at)
        return AgentExecutionOutcome(
            source=source,
            status="success",
            result=result,
            trace=AgentTrace(
                agent_name=source,
                status="success",
                latency_ms=latency_ms,
                result_count=_result_count(result),
            ),
        )


async def _call_handler(handler: AgentHandler) -> Any:
    if inspect.iscoroutinefunction(handler):
        return await handler()

    result = await asyncio.to_thread(handler)
    if inspect.isawaitable(result):
        return await result
    return result


def _skipped_outcome(source: str, reason: str) -> AgentExecutionOutcome:
    return AgentExecutionOutcome(
        source=source,
        status="skipped",
        result=None,
        trace=AgentTrace(
            agent_name=source,
            status="skipped",
            latency_ms=0.0,
            result_count=0,
            error=reason,
        ),
    )


def _error_agent_result(source: str, error: str, status: str, latency_ms: float) -> list[AgentResult]:
    return [
        AgentResult(
            agent_name=source,
            content=f"{source} agent did not complete.",
            sources=[],
            confidence=0.0,
            source_type=source,
            error=error,
            status=status,
            latency_ms=latency_ms,
        )
    ]


def _result_count(result: Any) -> int:
    if result is None:
        return 0
    if isinstance(result, list):
        return len(result)
    if isinstance(result, dict):
        if "retrieved_chunks" in result and isinstance(result["retrieved_chunks"], list):
            return len(result["retrieved_chunks"])
        return 1
    return 1


def _unique_sources(sources) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for source in sources:
        if source not in seen:
            seen.add(source)
            unique.append(source)
    return unique


def _elapsed_ms(started_at: float) -> float:
    return round((perf_counter() - started_at) * 1000, 2)
