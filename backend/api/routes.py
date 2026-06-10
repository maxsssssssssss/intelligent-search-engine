from fastapi import APIRouter, File, UploadFile

from backend.schemas import SearchRequest, SearchResponse, UploadResponse
from backend.services.mock_agents import run_mock_agents
from backend.services.router import route_query

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    routing = route_query(request.query)
    agent_results = run_mock_agents(request.query, routing.selected_agents)

    return SearchResponse(
        query=request.query,
        answer="This is a mock synthesized answer. Phase 1 does not run real retrieval or external APIs.",
        routing=routing,
        agent_results=agent_results,
        sources=[],
    )


@router.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    return UploadResponse(
        filename=file.filename or "uploaded_file",
        content_type=file.content_type or "application/octet-stream",
        message="File received. Document parsing and indexing will be implemented in a later phase.",
    )
