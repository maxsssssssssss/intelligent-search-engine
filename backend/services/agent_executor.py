import asyncio
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from backend.schemas import AgentResult, AgentTrace
from backend.services.cache_service import CacheLookup, CacheService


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
        cache_service: CacheService | None = None,
        cache_contexts: dict[str, dict[str, Any]] | None = None,
        bypass_cache: bool = False,
    ) -> list[AgentExecutionOutcome]:
        skipped = skipped or {}
        cache_contexts = cache_contexts or {}
        concrete_sources = _unique_sources(source for source in selected_sources if source != "hybrid")
        outcomes: list[AgentExecutionOutcome] = []
        tasks = []

        for source in concrete_sources:
            if source in skipped:
                outcomes.append(_skipped_outcome(source, skipped[source]))
                continue
            handler = handlers.get(source)
            if handler is None:
                outcomes.append(_skipped_outcome(source, _missing_agent_reason(source)))
                continue
            tasks.append(
                asyncio.create_task(
                    self._run_one(
                        source,
                        handler,
                        cache_service=cache_service,
                        cache_context=cache_contexts.get(source),
                        bypass_cache=bypass_cache,
                    )
                )
            )

        if tasks:
            outcomes.extend(await asyncio.gather(*tasks))

        return outcomes

    async def _run_one(
        self,
        source: str,
        handler: AgentHandler,
        cache_service: CacheService | None = None,
        cache_context: dict[str, Any] | None = None,
        bypass_cache: bool = False,
    ) -> AgentExecutionOutcome:
        started_at = perf_counter()
        cache_lookup = _cache_lookup(source, cache_service, cache_context, bypass_cache)
        if cache_lookup and cache_lookup.cache_hit:
            result = _deserialize_cached_result(cache_lookup.value)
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
                    cache_hit=True,
                    cache_key=cache_lookup.cache_key,
                    ttl_seconds=cache_lookup.ttl_seconds,
                    cached_at=cache_lookup.cached_at,
                ),
            )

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
                    cache_hit=False,
                    cache_key=cache_lookup.cache_key if cache_lookup else None,
                    ttl_seconds=cache_lookup.ttl_seconds if cache_lookup else None,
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
                    cache_hit=False,
                    cache_key=cache_lookup.cache_key if cache_lookup else None,
                    ttl_seconds=cache_lookup.ttl_seconds if cache_lookup else None,
                ),
            )

        if cache_lookup and cache_service and _is_cacheable_success(result):
            cache_lookup = cache_service.set(
                source,
                cache_context["query"],
                _serialize_cached_result(result),
                params=cache_context.get("params"),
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
                cache_hit=False,
                cache_key=cache_lookup.cache_key if cache_lookup else None,
                ttl_seconds=cache_lookup.ttl_seconds if cache_lookup else None,
                cached_at=cache_lookup.cached_at if cache_lookup else None,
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


def _missing_agent_reason(source: str) -> str:
    if source == "image_search":
        return "image_search is planned but not implemented"
    return "No agent is implemented for this source."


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


def _cache_lookup(
    source: str,
    cache_service: CacheService | None,
    cache_context: dict[str, Any] | None,
    bypass_cache: bool,
) -> CacheLookup | None:
    if not cache_service or not cache_context:
        return None
    if not cache_service.is_cacheable_source(source):
        return None
    query = cache_context.get("query")
    if not isinstance(query, str) or not query.strip():
        return None
    params = cache_context.get("params")
    if bypass_cache:
        return cache_service.metadata_for(source, query, params=params)
    return cache_service.get(source, query, params=params)


def _serialize_cached_result(result: Any) -> Any:
    if isinstance(result, list):
        return [
            item.model_dump(mode="json") if isinstance(item, AgentResult) else item
            for item in result
        ]
    if isinstance(result, AgentResult):
        return result.model_dump(mode="json")
    return result


def _deserialize_cached_result(value: Any) -> Any:
    if isinstance(value, list):
        return [
            AgentResult.model_validate(item)
            if isinstance(item, dict) and "agent_name" in item
            else item
            for item in value
        ]
    if isinstance(value, dict) and "agent_name" in value:
        return AgentResult.model_validate(value)
    return value


def _is_cacheable_success(result: Any) -> bool:
    if isinstance(result, list):
        if not result:
            return False
        return all(not getattr(item, "error", None) for item in result)
    if isinstance(result, AgentResult):
        return result.error is None
    return result is not None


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
