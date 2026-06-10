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
    routing = route_query(request.query)
    should_use_local_rag = "local_rag" in routing.selected_agents or local_rag_service.has_documents()

    if should_use_local_rag:
        rag_result = local_rag_service.search(request.query)
        return SearchResponse(
            query=request.query,
            answer=rag_result["answer"],
            routing=routing,
            agent_results=[],
            sources=rag_result["sources"],
            used_agents=rag_result["used_agents"],
            latency_ms=rag_result["latency_ms"],
            retrieved_chunks=rag_result["retrieved_chunks"],
        )

    agent_results = run_mock_agents(request.query, routing.selected_agents)

    return SearchResponse(
        query=request.query,
        answer="This is a mock synthesized answer. Phase 1 does not run real retrieval or external APIs.",
        routing=routing,
        agent_results=agent_results,
        sources=[],
        used_agents=routing.selected_agents,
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
