from dataclasses import dataclass
import os


DEFAULT_CHUNK_PROFILE = "sentence_500_50"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass(frozen=True)
class RAGConfig:
    chunk_profile: str = DEFAULT_CHUNK_PROFILE
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    reranker_model: str = DEFAULT_RERANKER_MODEL
    retrieval_mode: str = "dense"
    dense_top_k: int = 30
    bm25_top_k: int = 30
    rerank_top_k: int = 20
    final_top_k: int = 5
    max_evidence_chunks: int = 12
    dynamic_top_k: bool = True
    coverage_top_k_per_subtopic: int = 2
    min_chunks_per_required_subtopic: int = 1
    coverage_retrieval_enabled: bool = True
    coverage_retrieval_mode: str = "hybrid"
    coverage_include_same_section: bool = True
    coverage_include_neighbors: bool = True
    coverage_neighbor_window: int = 1
    coverage_min_score: float = 0.0
    use_reranker: bool = True
    use_mmr: bool = False
    mmr_lambda: float = 0.7
    allow_model_download: bool = False
    semantic_sentence_splitter: str = "spacy"
    semantic_similarity_threshold: float = 0.72
    semantic_min_chars: int = 250
    semantic_max_chars: int = 1000
    semantic_min_sentences: int = 2
    semantic_max_sentences: int = 10
    semantic_batch_size: int = 32
    semantic_use_ruptures: bool = True
    semantic_ruptures_model: str = "rbf"
    semantic_ruptures_penalty: float = 3.0
    semantic_max_sentences_for_full_embed: int = 500
    semantic_coarse_chars: int = 3000
    semantic_fallback_profile: str = DEFAULT_CHUNK_PROFILE
    semantic_overlap_sentences: int = 1
    expand_neighbor_chunks: bool = True
    neighbor_window: int = 1
    use_section_context: bool = True
    max_context_chars: int = 4000
    deduplicate_documents: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "chunk_profile", normalize_chunk_profile(self.chunk_profile))
        object.__setattr__(self, "semantic_fallback_profile", normalize_chunk_profile(self.semantic_fallback_profile))


def load_rag_config() -> RAGConfig:
    return RAGConfig(
        chunk_profile=normalize_chunk_profile(_env_str("RAG_CHUNK_PROFILE", DEFAULT_CHUNK_PROFILE)),
        embedding_model=_env_str("RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        reranker_model=_env_str("RAG_RERANKER_MODEL", DEFAULT_RERANKER_MODEL),
        retrieval_mode=_env_choice("RAG_RETRIEVAL_MODE", "dense", {"dense", "bm25", "hybrid"}),
        dense_top_k=_env_int("RAG_DENSE_TOP_K", 30),
        bm25_top_k=_env_int("RAG_BM25_TOP_K", 30),
        rerank_top_k=_env_int("RAG_RERANK_TOP_K", 20),
        final_top_k=_env_int("RAG_FINAL_TOP_K", 5),
        max_evidence_chunks=_env_int("RAG_MAX_EVIDENCE_CHUNKS", 12),
        dynamic_top_k=_env_bool("RAG_DYNAMIC_TOP_K", True),
        coverage_top_k_per_subtopic=_env_int("RAG_COVERAGE_TOP_K_PER_SUBTOPIC", 2),
        min_chunks_per_required_subtopic=_env_int("RAG_MIN_CHUNKS_PER_REQUIRED_SUBTOPIC", 1),
        coverage_retrieval_enabled=_env_bool("RAG_COVERAGE_RETRIEVAL_ENABLED", True),
        coverage_retrieval_mode=_env_choice("RAG_COVERAGE_RETRIEVAL_MODE", "hybrid", {"dense", "bm25", "hybrid"}),
        coverage_include_same_section=_env_bool("RAG_COVERAGE_INCLUDE_SAME_SECTION", True),
        coverage_include_neighbors=_env_bool("RAG_COVERAGE_INCLUDE_NEIGHBORS", True),
        coverage_neighbor_window=_env_int("RAG_COVERAGE_NEIGHBOR_WINDOW", 1),
        coverage_min_score=_env_float("RAG_COVERAGE_MIN_SCORE", 0.0),
        use_reranker=_env_bool("RAG_USE_RERANKER", True),
        use_mmr=_env_bool("RAG_USE_MMR", False),
        mmr_lambda=_env_float("RAG_MMR_LAMBDA", 0.7),
        allow_model_download=_env_bool("RAG_ALLOW_MODEL_DOWNLOAD", False),
        semantic_sentence_splitter=_env_choice("RAG_SEMANTIC_SENTENCE_SPLITTER", "spacy", {"spacy", "nltk", "regex"}),
        semantic_similarity_threshold=_env_float("RAG_SEMANTIC_SIM_THRESHOLD", 0.72),
        semantic_min_chars=_env_int("RAG_SEMANTIC_MIN_CHARS", 250),
        semantic_max_chars=_env_int("RAG_SEMANTIC_MAX_CHARS", 1000),
        semantic_min_sentences=_env_int("RAG_SEMANTIC_MIN_SENTENCES", 2),
        semantic_max_sentences=_env_int("RAG_SEMANTIC_MAX_SENTENCES", 10),
        semantic_batch_size=_env_int("RAG_SEMANTIC_BATCH_SIZE", 32),
        semantic_use_ruptures=_env_bool("RAG_SEMANTIC_USE_RUPTURES", True),
        semantic_ruptures_model=_env_str("RAG_SEMANTIC_RUPTURES_MODEL", "rbf"),
        semantic_ruptures_penalty=_env_float("RAG_SEMANTIC_RUPTURES_PENALTY", 3.0),
        semantic_max_sentences_for_full_embed=_env_int("RAG_SEMANTIC_MAX_SENTENCES_FOR_FULL_EMBED", 500),
        semantic_coarse_chars=_env_int("RAG_SEMANTIC_COARSE_CHARS", 3000),
        semantic_fallback_profile=normalize_chunk_profile(_env_str("RAG_SEMANTIC_FALLBACK_PROFILE", DEFAULT_CHUNK_PROFILE)),
        semantic_overlap_sentences=_env_int("RAG_SEMANTIC_OVERLAP_SENTENCES", 1),
        expand_neighbor_chunks=_env_bool("RAG_EXPAND_NEIGHBOR_CHUNKS", True),
        neighbor_window=_env_int("RAG_NEIGHBOR_WINDOW", 1),
        use_section_context=_env_bool("RAG_USE_SECTION_CONTEXT", True),
        max_context_chars=_env_int("RAG_MAX_CONTEXT_CHARS", 4000),
        deduplicate_documents=_env_bool("RAG_DEDUPLICATE_DOCUMENTS", True),
    )


def chunk_profile_settings(profile: str) -> tuple[int, int]:
    profile = normalize_chunk_profile(profile)
    profiles = {
        "sentence_300_50": (300, 50),
        "sentence_500_50": (500, 50),
        "sentence_800_100": (800, 100),
        "markdown_heading": (500, 50),
        "parent_child": (300, 50),
        "semantic_similarity": (500, 50),
    }
    return profiles.get(profile, profiles[DEFAULT_CHUNK_PROFILE])


def normalize_chunk_profile(profile: str | None) -> str:
    value = (profile or DEFAULT_CHUNK_PROFILE).strip().lower()
    aliases = {
        "semantic": "semantic_similarity",
        "semantic_ruptures": "semantic_similarity",
    }
    return aliases.get(value, value or DEFAULT_CHUNK_PROFILE)


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default).strip() or default


def _env_choice(name: str, default: str, choices: set[str]) -> str:
    value = _env_str(name, default).lower()
    return value if value in choices else default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default
