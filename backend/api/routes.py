import logging
from time import perf_counter

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.schemas import SearchRequest, SearchResponse, UploadResponse
from backend.agents.finance_agent import FinanceAgent, extract_ticker
from backend.agents.maps_agent import MapsAgent, extract_place_query
from backend.agents.navigation_agent import NavigationAgent, extract_route
from backend.agents.synthesis_agent import SynthesisAgent
from backend.agents.weather_agent import WeatherAgent, extract_location, extract_target_date
from backend.agents.web_search_agent import WebSearchAgent, clean_search_query
from backend.config import load_environment
from backend.rag.local_rag import LocalRAGService
from backend.services.agent_executor import AgentExecutor
from backend.services.cache_service import CacheService
from backend.services.query_planner import create_query_plan, task_by_agent
from backend.services.router import route_query

load_environment()

router = APIRouter()
local_rag_service = LocalRAGService()
web_search_agent = WebSearchAgent()
weather_agent = WeatherAgent()
finance_agent = FinanceAgent()
maps_agent = MapsAgent()
navigation_agent = NavigationAgent()
synthesis_agent = SynthesisAgent()
agent_executor = AgentExecutor()
cache_service = CacheService()
logger = logging.getLogger(__name__)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest) -> SearchResponse:
    started_at = perf_counter()
    indexed_documents_available = (
        request.indexed_documents_available
        if request.indexed_documents_available is not None
        else local_rag_service.has_documents()
    )
    routing = route_query(
        request.query,
        indexed_documents_available=indexed_documents_available,
    )
    query_plan = create_query_plan(request.query, routing)
    selected_sources = [task.agent_name for task in query_plan.agent_tasks]
    handlers = _agent_handlers(query_plan)
    skipped = _skipped_sources(selected_sources)
    outcomes = await agent_executor.run(
        selected_sources,
        handlers,
        skipped=skipped,
        cache_service=cache_service,
        cache_contexts=_agent_cache_contexts(query_plan),
        bypass_cache=request.bypass_cache,
    )

    _answer_parts, all_sources, agent_results, retrieved_chunks, evidence_chunks, coverage_chunks = _build_response_parts(outcomes)
    agent_trace = [outcome.trace for outcome in outcomes]
    _enrich_local_rag_trace(agent_trace)
    used_agents = [outcome.source for outcome in outcomes]
    sources = _dedupe_strings(all_sources)
    synthesis = synthesis_agent.synthesize(
        original_query=request.query,
        routing_result=routing,
        retrieved_chunks=evidence_chunks or retrieved_chunks,
        agent_results=agent_results,
        agent_trace=agent_trace,
        sources=sources,
        used_agents=used_agents,
        query_plan=query_plan,
    )
    return SearchResponse(
        query=request.query,
        answer=synthesis.answer or _mock_answer_for_sources(selected_sources),
        routing=routing,
        routing_result=routing,
        agent_results=agent_results,
        sources=sources,
        used_agents=used_agents,
        latency_ms=round((perf_counter() - started_at) * 1000, 2),
        retrieved_chunks=retrieved_chunks,
        evidence_chunks=evidence_chunks,
        coverage_chunks=coverage_chunks,
        agent_trace=agent_trace,
        synthesis_metadata=synthesis.metadata,
        query_plan=query_plan,
    )


@router.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    started_at = perf_counter()
    logger.info(
        "POST /upload started: filename=%s content_type=%s",
        file.filename,
        file.content_type,
    )
    try:
        index_result = await local_rag_service.index_upload(file)
    except ValueError as exc:
        logger.warning("POST /upload rejected: filename=%s error=%s", file.filename, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.exception("POST /upload failed: filename=%s", file.filename)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    logger.info(
        "POST /upload completed: filename=%s chunks_indexed=%s duration_ms=%.2f",
        index_result["filename"],
        index_result["chunks_indexed"],
        (perf_counter() - started_at) * 1000,
    )
    return UploadResponse(
        filename=index_result["filename"],
        content_type=file.content_type or "application/octet-stream",
        message="File indexed for Local RAG. External APIs remain a later phase.",
        file_type=index_result["file_type"],
        pages_loaded=index_result["pages_loaded"],
        chunks_indexed=index_result["chunks_indexed"],
        latency_ms=index_result.get("latency_ms", 0.0),
        duplicate_document_skipped=index_result.get("duplicate_document_skipped", False),
        document_hash=index_result.get("document_hash"),
    )


def _planned_external_sources() -> set[str]:
    return {
        "image_search",
    }


def _mock_answer_for_sources(sources: list[str]) -> str:
    external_sources = [source for source in sources if source in _planned_external_sources()]
    if external_sources:
        planned = ", ".join(external_sources)
        return f"Router selected {planned}. These sources are planned for a later phase and are mocked for now."
    return "No implemented source was available for this query."


def _agent_handlers(query_plan) -> dict:
    tasks = task_by_agent(query_plan)
    handlers = {
        "web_search": lambda: web_search_agent.search(tasks["web_search"].normalized_query),
        "weather": lambda: weather_agent.search(tasks["weather"].normalized_query),
        "finance": lambda: finance_agent.search(tasks["finance"].normalized_query),
        "maps": lambda: maps_agent.search(tasks["maps"].normalized_query),
        "navigation": lambda: navigation_agent.search(tasks["navigation"].normalized_query),
    }
    if local_rag_service.has_documents():
        handlers["local_rag"] = lambda: local_rag_service.search(tasks["local_rag"].normalized_query)
    return handlers


def _agent_cache_contexts(query_plan) -> dict[str, dict]:
    contexts: dict[str, dict] = {}
    for task in query_plan.agent_tasks:
        contexts[task.agent_name] = {
            "query": task.normalized_query,
            "params": task.parameters,
        }
    return contexts


def _skipped_sources(selected_sources: list[str]) -> dict[str, str]:
    skipped: dict[str, str] = {}
    if "local_rag" in selected_sources and not local_rag_service.has_documents():
        skipped["local_rag"] = "No uploaded documents are currently indexed."
    return skipped


def _local_rag_document_state() -> dict:
    document_state = getattr(local_rag_service, "document_state", None)
    if callable(document_state):
        return document_state()
    has_documents = local_rag_service.has_documents()
    return {
        "indexed_document_count": 1 if has_documents else 0,
        "source_filenames": [],
        "persisted_local_store": has_documents,
    }


def _enrich_local_rag_trace(agent_trace: list) -> None:
    state = None
    for trace in agent_trace:
        if trace.agent_name != "local_rag":
            continue
        if state is None:
            state = _local_rag_document_state()
        trace.indexed_document_count = int(state.get("indexed_document_count", 0))
        trace.source_filenames = [str(item) for item in state.get("source_filenames", []) if item]
        trace.persisted_local_store = bool(state.get("persisted_local_store", False))


def _build_response_parts(outcomes: list) -> tuple[list[str], list[str], list, list, list, list]:
    answer_parts: list[str] = []
    all_sources: list[str] = []
    agent_results = []
    retrieved_chunks = []
    evidence_chunks = []
    coverage_chunks = []

    for outcome in outcomes:
        source = outcome.source
        result = outcome.result

        if outcome.status == "skipped":
            answer_parts.append(f"{_source_label(source)} was skipped: {outcome.trace.error}")
            continue

        if source == "local_rag":
            if outcome.status == "success" and isinstance(result, dict):
                answer_parts.append(result["answer"])
                all_sources.extend(result["sources"])
                retrieved_chunks = result["retrieved_chunks"]
                evidence_chunks = result.get("evidence_chunks", [])
                coverage_chunks = result.get("coverage_chunks", [])
            else:
                answer_parts.append(f"Local RAG was unavailable: {outcome.trace.error}")
            continue

        if isinstance(result, list):
            agent_results.extend(result)
            if source == "web_search":
                answer_parts.append(_build_web_search_answer(result))
                all_sources.extend(_web_sources(result))
            else:
                answer_parts.append(_build_agent_answer(_source_label(source), result))
                all_sources.extend(_agent_sources(result))

    return answer_parts, all_sources, agent_results, retrieved_chunks, evidence_chunks, coverage_chunks


def _source_label(source: str) -> str:
    return {
        "local_rag": "Local RAG",
        "web_search": "Web search",
        "weather": "Weather",
        "finance": "Finance",
        "maps": "Maps",
        "navigation": "Navigation",
        "image_search": "Image search",
    }.get(source, source)


def _build_web_search_answer(results: list) -> str:
    usable_results = [result for result in results if result.source_type == "web_search" and not result.error and result.snippet]
    failed_results = [result for result in results if result.error]

    if usable_results:
        snippets = []
        for result in usable_results[:3]:
            title = result.title or "Web result"
            snippet = result.snippet or result.content
            snippets.append(f"{title}: {snippet}")
        return "Based on the top web search snippets: " + " ".join(snippets)

    if failed_results:
        if failed_results[0].error == "No usable web search results after filtering.":
            return "Web search did not return usable results for this query."
        return f"Web search was attempted but failed: {failed_results[0].error}"

    return "Web search did not return usable results for this query."


def _web_sources(results: list) -> list[str]:
    return [result.url for result in results if result.source_type == "web_search" and result.url]


def _build_agent_answer(label: str, results: list) -> str:
    usable_results = [result for result in results if not result.error and result.snippet]
    failed_results = [result for result in results if result.error]

    if usable_results:
        snippets = [result.snippet or result.content for result in usable_results[:3]]
        return f"{label}: " + " ".join(snippets)

    if failed_results:
        return f"{label} lookup was attempted but failed: {failed_results[0].error}"

    return f"{label} lookup did not return usable results."


def _agent_sources(results: list) -> list[str]:
    return [result.url for result in results if result.url and not result.error]


def _dedupe_strings(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value and value not in seen:
            seen.add(value)
            deduped.append(value)
    return deduped
