import logging
from time import perf_counter

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.schemas import SearchRequest, SearchResponse, UploadResponse
from backend.agents.finance_agent import FinanceAgent
from backend.agents.maps_agent import MapsAgent
from backend.agents.navigation_agent import NavigationAgent
from backend.agents.weather_agent import WeatherAgent
from backend.agents.web_search_agent import WebSearchAgent
from backend.rag.local_rag import LocalRAGService
from backend.services.mock_agents import run_mock_agents
from backend.services.router import route_query

router = APIRouter()
local_rag_service = LocalRAGService()
web_search_agent = WebSearchAgent()
weather_agent = WeatherAgent()
finance_agent = FinanceAgent()
maps_agent = MapsAgent()
navigation_agent = NavigationAgent()
logger = logging.getLogger(__name__)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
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
    selected_sources = [source for source in routing.selected_sources if source != "hybrid"]
    should_use_local_rag = "local_rag" in selected_sources and local_rag_service.has_documents()
    should_use_web_search = "web_search" in selected_sources
    should_use_weather = "weather" in selected_sources
    should_use_finance = "finance" in selected_sources
    should_use_maps = "maps" in selected_sources
    should_use_navigation = "navigation" in selected_sources

    answer_parts: list[str] = []
    all_sources: list[str] = []
    agent_results = []
    retrieved_chunks = []
    if should_use_local_rag:
        rag_result = local_rag_service.search(request.query)
        answer_parts.append(rag_result["answer"])
        all_sources.extend(rag_result["sources"])
        retrieved_chunks = rag_result["retrieved_chunks"]

    if should_use_web_search:
        web_results = web_search_agent.search(request.query)
        agent_results.extend(web_results)
        answer_parts.append(_build_web_search_answer(web_results))
        all_sources.extend(_web_sources(web_results))

    if should_use_weather:
        weather_results = weather_agent.search(request.query)
        agent_results.extend(weather_results)
        answer_parts.append(_build_agent_answer("Weather", weather_results))
        all_sources.extend(_agent_sources(weather_results))

    if should_use_finance:
        finance_results = finance_agent.search(request.query)
        agent_results.extend(finance_results)
        answer_parts.append(_build_agent_answer("Finance", finance_results))
        all_sources.extend(_agent_sources(finance_results))

    if should_use_maps:
        maps_results = maps_agent.search(request.query)
        agent_results.extend(maps_results)
        answer_parts.append(_build_agent_answer("Maps", maps_results))
        all_sources.extend(_agent_sources(maps_results))

    if should_use_navigation:
        navigation_results = navigation_agent.search(request.query)
        agent_results.extend(navigation_results)
        answer_parts.append(_build_agent_answer("Navigation", navigation_results))
        all_sources.extend(_agent_sources(navigation_results))

    planned_mock_sources = [
        source
        for source in selected_sources
        if source not in {"local_rag", "web_search", "weather", "finance", "maps", "navigation"} and source in _planned_external_sources()
    ]
    if planned_mock_sources:
        agent_results.extend(_mock_external_agent_results(request.query, planned_mock_sources))
        answer_parts.append(_mock_answer_for_sources(planned_mock_sources))

    if "local_rag" in selected_sources and not local_rag_service.has_documents():
        answer_parts.append("Local RAG was selected, but no indexed documents are available yet. Upload a document first.")

    if answer_parts:
        return SearchResponse(
            query=request.query,
            answer="\n\n".join(answer_parts),
            routing=routing,
            routing_result=routing,
            agent_results=agent_results,
            sources=_dedupe_strings(all_sources),
            used_agents=routing.selected_sources,
            latency_ms=round((perf_counter() - started_at) * 1000, 2),
            retrieved_chunks=retrieved_chunks,
        )

    return SearchResponse(
        query=request.query,
        answer=_mock_answer_for_sources(selected_sources),
        routing=routing,
        routing_result=routing,
        agent_results=agent_results,
        sources=[],
        used_agents=routing.selected_sources,
        latency_ms=round((perf_counter() - started_at) * 1000, 2),
        retrieved_chunks=[],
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
    )


def _planned_external_sources() -> set[str]:
    return {
        "web_search",
        "weather",
        "finance",
        "maps",
        "navigation",
        "image_search",
    }


def _mock_external_agent_results(query: str, sources: list[str]) -> list:
    external_sources = [source for source in sources if source in _planned_external_sources()]
    if not external_sources:
        return []
    return run_mock_agents(query, external_sources)


def _mock_answer_for_sources(sources: list[str]) -> str:
    external_sources = [source for source in sources if source in _planned_external_sources()]
    if external_sources:
        planned = ", ".join(external_sources)
        return f"Router selected {planned}. These sources are planned for a later phase and are mocked for now."
    return "No implemented source was available for this query."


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
