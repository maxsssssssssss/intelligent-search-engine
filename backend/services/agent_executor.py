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
            status = _outcome_status(result)
            return AgentExecutionOutcome(
                source=source,
                status=status,
                result=result,
                trace=AgentTrace(
                    agent_name=source,
                    status=status,
                    latency_ms=latency_ms,
                    result_count=_result_count(result),
                    error=_result_error(result),
                    cache_hit=True,
                    cache_key=cache_lookup.cache_key,
                    ttl_seconds=cache_lookup.ttl_seconds,
                    cached_at=cache_lookup.cached_at,
                    provider_used=_provider_used(result),
                    provider_attempts=_metadata_string(result, "provider_attempts"),
                    fallback_used=_fallback_used(result),
                    used_coordinate_resolver=_metadata_bool(result, "used_coordinate_resolver"),
                    failure_reason=_metadata_string(result, "failure_reason"),
                    normalized_query=_normalized_query(cache_context),
                    parameters=_parameters(cache_context),
                    indexed_document_count=_indexed_document_count(result),
                    source_filenames=_source_filenames(result),
                    persisted_local_store=_persisted_local_store(result),
                    active_source_filenames=_active_source_filenames(result),
                    duplicate_source_groups=_duplicate_source_groups(result),
                    **_rag_trace_metadata(result),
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
                    failure_reason="timeout",
                    normalized_query=_normalized_query(cache_context),
                    parameters=_parameters(cache_context),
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
                    failure_reason=error,
                    normalized_query=_normalized_query(cache_context),
                    parameters=_parameters(cache_context),
                ),
            )

        status = _outcome_status(result)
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
            status=status,
            result=result,
            trace=AgentTrace(
                agent_name=source,
                status=status,
                latency_ms=latency_ms,
                result_count=_result_count(result),
                error=_result_error(result),
                cache_hit=False,
                cache_key=cache_lookup.cache_key if cache_lookup else None,
                ttl_seconds=cache_lookup.ttl_seconds if cache_lookup else None,
                cached_at=cache_lookup.cached_at if cache_lookup else None,
                provider_used=_provider_used(result),
                provider_attempts=_metadata_string(result, "provider_attempts"),
                fallback_used=_fallback_used(result),
                used_coordinate_resolver=_metadata_bool(result, "used_coordinate_resolver"),
                failure_reason=_metadata_string(result, "failure_reason"),
                normalized_query=_normalized_query(cache_context),
                parameters=_parameters(cache_context),
                indexed_document_count=_indexed_document_count(result),
                source_filenames=_source_filenames(result),
                persisted_local_store=_persisted_local_store(result),
                active_source_filenames=_active_source_filenames(result),
                duplicate_source_groups=_duplicate_source_groups(result),
                **_rag_trace_metadata(result),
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
            normalized_query=None,
            parameters={},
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
            metadata={"failure_reason": error},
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


def _outcome_status(result: Any) -> str:
    if isinstance(result, list) and result and all(isinstance(item, AgentResult) for item in result):
        statuses = {item.status for item in result if item.status}
        if statuses and len(statuses) == 1:
            status = next(iter(statuses))
            if status in {"success", "unavailable", "error", "timeout", "skipped"}:
                return status
        if all(item.error for item in result):
            return "unavailable"
        return "success"
    if isinstance(result, AgentResult):
        if result.status in {"success", "unavailable", "error", "timeout", "skipped"}:
            return result.status
        return "unavailable" if result.error else "success"
    return "success"


def _result_error(result: Any) -> str | None:
    if isinstance(result, list):
        errors = [item.error for item in result if isinstance(item, AgentResult) and item.error]
        return "; ".join(errors) if errors else None
    if isinstance(result, AgentResult):
        return result.error
    return None


def _provider_used(result: Any) -> str | None:
    metadata = _first_result_metadata(result)
    value = metadata.get("provider_used") or metadata.get("provider")
    return str(value) if value else None


def _fallback_used(result: Any) -> bool | None:
    metadata = _first_result_metadata(result)
    value = metadata.get("fallback_used")
    return bool(value) if value is not None else None


def _metadata_string(result: Any, key: str) -> str | None:
    value = _first_result_metadata(result).get(key)
    return str(value) if value not in (None, "") else None


def _metadata_bool(result: Any, key: str) -> bool | None:
    value = _first_result_metadata(result).get(key)
    return bool(value) if value is not None else None


def _first_result_metadata(result: Any) -> dict[str, Any]:
    if isinstance(result, list):
        for item in result:
            if isinstance(item, AgentResult):
                return item.metadata or {}
    if isinstance(result, AgentResult):
        return result.metadata or {}
    return {}


def _document_state(result: Any) -> dict[str, Any]:
    if isinstance(result, dict) and isinstance(result.get("document_state"), dict):
        return result["document_state"]
    return {}


def _indexed_document_count(result: Any) -> int | None:
    value = _document_state(result).get("indexed_document_count")
    return int(value) if isinstance(value, int) else None


def _source_filenames(result: Any) -> list[str]:
    value = _document_state(result).get("source_filenames")
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if item]


def _persisted_local_store(result: Any) -> bool | None:
    value = _document_state(result).get("persisted_local_store")
    return bool(value) if value is not None else None


def _active_source_filenames(result: Any) -> list[str]:
    value = _document_state(result).get("active_source_filenames")
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if item]


def _duplicate_source_groups(result: Any) -> list[str]:
    value = _document_state(result).get("duplicate_source_groups")
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if item]


def _rag_trace_metadata(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict) or not isinstance(result.get("retrieval_metadata"), dict):
        return {}
    metadata = result["retrieval_metadata"]
    return {
        "chunk_profile": _optional_str(metadata.get("chunk_profile")),
        "embedding_model": _optional_str(metadata.get("embedding_model")),
        "collection_name": _optional_str(metadata.get("collection_name")),
        "retrieval_mode": _optional_str(metadata.get("retrieval_mode")),
        "reranker_used": metadata.get("reranker_used") if isinstance(metadata.get("reranker_used"), bool) else None,
        "final_top_k": metadata.get("final_top_k") if isinstance(metadata.get("final_top_k"), int) else None,
        "required_subtopics": _metadata_list(metadata.get("required_subtopics")),
        "covered_subtopics": _metadata_list(metadata.get("covered_subtopics")),
        "missing_subtopics": _metadata_list(metadata.get("missing_subtopics")),
        "missing_subtopics_after_coverage": _metadata_list(metadata.get("missing_subtopics_after_coverage")),
        "coverage_retrieval_used": metadata.get("coverage_retrieval_used") if isinstance(metadata.get("coverage_retrieval_used"), bool) else None,
        "expanded_context_used": metadata.get("expanded_context_used") if isinstance(metadata.get("expanded_context_used"), bool) else None,
        "expanded_chunk_ids": _metadata_list(metadata.get("expanded_chunk_ids")),
        "section_context_used": metadata.get("section_context_used") if isinstance(metadata.get("section_context_used"), bool) else None,
        "evidence_context_char_count": metadata.get("evidence_context_char_count") if isinstance(metadata.get("evidence_context_char_count"), int) else None,
        "evidence_chunk_count": metadata.get("evidence_chunk_count") if isinstance(metadata.get("evidence_chunk_count"), int) else None,
        "coverage_chunk_count": metadata.get("coverage_chunk_count") if isinstance(metadata.get("coverage_chunk_count"), int) else None,
        "max_evidence_chunks": metadata.get("max_evidence_chunks") if isinstance(metadata.get("max_evidence_chunks"), int) else None,
        "dynamic_top_k_used": metadata.get("dynamic_top_k_used") if isinstance(metadata.get("dynamic_top_k_used"), bool) else None,
        "rag_coverage_guard_applied": metadata.get("rag_coverage_guard_applied") if isinstance(metadata.get("rag_coverage_guard_applied"), bool) else None,
        "rag_appended_subtopics": _metadata_list(metadata.get("rag_appended_subtopics")),
        "false_unavailable_repaired": metadata.get("false_unavailable_repaired") if isinstance(metadata.get("false_unavailable_repaired"), bool) else None,
        "false_unavailable_subtopics": _metadata_list(metadata.get("false_unavailable_subtopics")),
    }


def _optional_str(value: Any) -> str | None:
    return str(value) if value not in (None, "") else None


def _metadata_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if item not in (None, "")]


def _normalized_query(cache_context: dict[str, Any] | None) -> str | None:
    if not cache_context:
        return None
    query = cache_context.get("query")
    return query if isinstance(query, str) else None


def _parameters(cache_context: dict[str, Any] | None) -> dict[str, str | int | float | bool | None]:
    if not cache_context or not isinstance(cache_context.get("params"), dict):
        return {}
    params = {}
    for key, value in cache_context["params"].items():
        if value is None or isinstance(value, (str, int, float, bool)):
            params[key] = value
        else:
            params[key] = str(value)
    return params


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
