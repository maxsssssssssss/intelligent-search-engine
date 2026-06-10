from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User search query.")


class RoutingResult(BaseModel):
    selected_agents: list[str]
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str


class AgentResult(BaseModel):
    agent_name: str
    content: str
    sources: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)


class RetrievedChunk(BaseModel):
    text: str
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
    score: float | None = None


class SearchResponse(BaseModel):
    query: str
    answer: str
    routing: RoutingResult
    agent_results: list[AgentResult]
    sources: list[str] = Field(default_factory=list)
    used_agents: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)


class UploadResponse(BaseModel):
    filename: str
    content_type: str
    message: str
    file_type: str | None = None
    pages_loaded: int = 0
    chunks_indexed: int = 0
    latency_ms: float = 0.0
