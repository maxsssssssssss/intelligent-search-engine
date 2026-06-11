from pydantic import BaseModel, Field, computed_field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User search query.")
    bypass_cache: bool = Field(
        default=False,
        description="Skip cached external-agent results and refresh providers.",
    )
    indexed_documents_available: bool | None = Field(
        default=None,
        description="Optional router hint used by tests or future clients.",
    )


class RoutingResult(BaseModel):
    selected_sources: list[str]
    routing_mode: str = "single"
    confidence: float = Field(..., ge=0.0, le=1.0)
    fallback_source: str
    reason: str
    rewritten_query: str | None = None
    required_params: dict[str, str | int | float | bool | None] = Field(default_factory=dict)

    @computed_field
    @property
    def selected_agents(self) -> list[str]:
        return [source for source in self.selected_sources if source != "hybrid"]


class AgentResult(BaseModel):
    agent_name: str
    content: str
    sources: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    title: str | None = None
    snippet: str | None = None
    url: str | None = None
    source_type: str = "mock"
    score: float | None = None
    error: str | None = None
    status: str | None = None
    latency_ms: float | None = None
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class AgentTrace(BaseModel):
    agent_name: str
    status: str
    latency_ms: float
    result_count: int = 0
    error: str | None = None
    cache_hit: bool = False
    cache_key: str | None = None
    ttl_seconds: int | None = None
    cached_at: float | None = None


class SynthesisMetadata(BaseModel):
    synthesis_mode: str = "deterministic"
    provider: str = "local"
    model: str = "deterministic"
    used_sources_count: int = 0
    fallback_used: bool = False
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class RetrievedChunk(BaseModel):
    text: str
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
    score: float | None = None


class SearchResponse(BaseModel):
    query: str
    answer: str
    routing: RoutingResult
    routing_result: RoutingResult
    agent_results: list[AgentResult]
    sources: list[str] = Field(default_factory=list)
    used_agents: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    agent_trace: list[AgentTrace] = Field(default_factory=list)
    synthesis_metadata: SynthesisMetadata = Field(default_factory=SynthesisMetadata)


class UploadResponse(BaseModel):
    filename: str
    content_type: str
    message: str
    file_type: str | None = None
    pages_loaded: int = 0
    chunks_indexed: int = 0
    latency_ms: float = 0.0
