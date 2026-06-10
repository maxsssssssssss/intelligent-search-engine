import logging
from time import perf_counter

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.schemas import SearchRequest, SearchResponse, UploadResponse
from backend.rag.local_rag import LocalRAGService
from backend.services.mock_agents import run_mock_agents
from backend.services.router import route_query

router = APIRouter()
local_rag_service = LocalRAGService()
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

    if should_use_local_rag:
        rag_result = local_rag_service.search(request.query)
        external_sources = [
            source
            for source in selected_sources
            if source != "local_rag" and source in _planned_external_sources()
        ]
        answer = rag_result["answer"]
        agent_results = []
        if external_sources:
            agent_results = _mock_external_agent_results(request.query, external_sources)
            planned = ", ".join(external_sources)
            answer = f"{answer}\n\nPlanned later-phase sources not executed yet: {planned}."

        return SearchResponse(
            query=request.query,
            answer=answer,
            routing=routing,
            routing_result=routing,
            agent_results=agent_results,
            sources=rag_result["sources"],
            used_agents=routing.selected_sources,
            latency_ms=rag_result["latency_ms"],
            retrieved_chunks=rag_result["retrieved_chunks"],
        )

    if "local_rag" in selected_sources and not local_rag_service.has_documents():
        agent_results = _mock_external_agent_results(
            request.query,
            [source for source in selected_sources if source != "local_rag"],
        )
        return SearchResponse(
            query=request.query,
            answer="Local RAG was selected, but no indexed documents are available yet. Upload a document first.",
            routing=routing,
            routing_result=routing,
            agent_results=agent_results,
            sources=[],
            used_agents=routing.selected_sources,
            latency_ms=round((perf_counter() - started_at) * 1000, 2),
            retrieved_chunks=[],
        )

    agent_results = _mock_external_agent_results(request.query, selected_sources)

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
