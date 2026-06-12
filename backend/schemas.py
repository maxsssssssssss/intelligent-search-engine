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
    provider_used: str | None = None
    provider_attempts: str | None = None
    fallback_used: bool | None = None
    used_coordinate_resolver: bool | None = None
    failure_reason: str | None = None
    normalized_query: str | None = None
    parameters: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    indexed_document_count: int | None = None
    source_filenames: list[str] = Field(default_factory=list)
    persisted_local_store: bool | None = None
    chunk_profile: str | None = None
    embedding_model: str | None = None
    collection_name: str | None = None
    retrieval_mode: str | None = None
    reranker_used: bool | None = None
    final_top_k: int | None = None
    required_subtopics: list[str] = Field(default_factory=list)
    covered_subtopics: list[str] = Field(default_factory=list)
    missing_subtopics: list[str] = Field(default_factory=list)
    coverage_retrieval_used: bool | None = None
    expanded_context_used: bool | None = None
    expanded_chunk_ids: list[str] = Field(default_factory=list)
    section_context_used: bool | None = None
    evidence_context_char_count: int | None = None
    evidence_chunk_count: int | None = None
    coverage_chunk_count: int | None = None
    max_evidence_chunks: int | None = None
    dynamic_top_k_used: bool | None = None
    missing_subtopics_after_coverage: list[str] = Field(default_factory=list)
    rag_coverage_guard_applied: bool | None = None
    rag_appended_subtopics: list[str] = Field(default_factory=list)
    false_unavailable_repaired: bool | None = None
    false_unavailable_subtopics: list[str] = Field(default_factory=list)
    active_source_filenames: list[str] = Field(default_factory=list)
    duplicate_source_groups: list[str] = Field(default_factory=list)


class AgentTask(BaseModel):
    agent_name: str
    task_query: str
    normalized_query: str
    parameters: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    priority: int = 100
    required: bool = True


class QueryPlan(BaseModel):
    original_query: str
    routing_mode: str
    agent_tasks: list[AgentTask] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    missing_parameters: dict[str, list[str]] = Field(default_factory=dict)
    planner_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    planner_provider: str = "deterministic"
    planner_fallback_used: bool = False
    planner_validation_error: str | None = None


class SynthesisMetadata(BaseModel):
    synthesis_mode: str = "deterministic"
    provider: str = "local"
    model: str = "deterministic"
    used_sources_count: int = 0
    fallback_used: bool = False
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    coverage_guard_applied: bool = False
    omitted_agents: list[str] = Field(default_factory=list)
    appended_agents: list[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    text: str
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
    score: float | None = None
    dense_score: float | None = None
    bm25_score: float | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None
    final_rank: int | None = None
    retrieval_sources: list[str] = Field(default_factory=list)
    evidence_selection_reason: str | None = None
    coverage_subtopic: str | None = None
    coverage_score: float | None = None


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
    evidence_chunks: list[RetrievedChunk] = Field(default_factory=list)
    coverage_chunks: list[RetrievedChunk] = Field(default_factory=list)
    agent_trace: list[AgentTrace] = Field(default_factory=list)
    synthesis_metadata: SynthesisMetadata = Field(default_factory=SynthesisMetadata)
    query_plan: QueryPlan | None = None


class UploadResponse(BaseModel):
    filename: str
    content_type: str
    message: str
    file_type: str | None = None
    pages_loaded: int = 0
    chunks_indexed: int = 0
    latency_ms: float = 0.0
    duplicate_document_skipped: bool = False
    document_hash: str | None = None
