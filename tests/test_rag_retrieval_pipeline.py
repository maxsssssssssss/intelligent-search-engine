from backend.rag.config import RAGConfig
from backend.rag.lexical_retriever import BM25Retriever
from backend.rag.retrieval_pipeline import RetrievalPipeline
from backend.rag.vector_store import collection_name_for


class FakeEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        return [1.0]


class FakeVectorStore:
    def __init__(self) -> None:
        self.chunks = [
            {
                "text": "Alpha dense semantic result about Paris.",
                "metadata": {"chunk_id": "dense-1", "source_file": "a.txt", "chunk_index": 0},
                "dense_score": 0.9,
                "score": 0.9,
                "retrieval_sources": ["dense"],
            },
            {
                "text": "Keyword exact result about Eiffel Tower.",
                "metadata": {"chunk_id": "bm25-1", "source_file": "b.txt", "chunk_index": 0},
            },
        ]

    def query(self, query_embedding, top_k: int = 30) -> list[dict]:
        return [dict(self.chunks[0])]

    def all_chunks(self) -> list[dict]:
        return [dict(chunk) for chunk in self.chunks]


class FakeReranker:
    def __init__(self) -> None:
        self.calls = 0

    def rerank(self, query: str, candidates: list[dict], top_k: int = 20) -> list[dict]:
        self.calls += 1
        ranked = []
        for index, candidate in enumerate(candidates):
            item = dict(candidate)
            item["rerank_score"] = 10.0 - index
            ranked.append(item)
        return ranked[:top_k]


def test_collection_name_changes_by_embedding_model_and_chunk_profile() -> None:
    first = collection_name_for("sentence-transformers/all-MiniLM-L6-v2", "sentence_500_50")
    second = collection_name_for("BAAI/bge-small-en-v1.5", "sentence_500_50")
    third = collection_name_for("sentence-transformers/all-MiniLM-L6-v2", "parent_child")

    assert first != second
    assert first != third
    assert first.startswith("local_rag_")


def test_bm25_retriever_returns_keyword_matches() -> None:
    retriever = BM25Retriever(
        [
            {"text": "Paris has the Eiffel Tower.", "metadata": {"chunk_id": "1"}},
            {"text": "Nvidia stock quote data.", "metadata": {"chunk_id": "2"}},
        ]
    )

    results = retriever.retrieve("Eiffel Tower", top_k=1)

    assert results[0]["metadata"]["chunk_id"] == "1"
    assert results[0]["bm25_score"] > 0
    assert results[0]["retrieval_sources"] == ["bm25"]


def test_hybrid_retrieval_merges_dense_and_bm25_candidates() -> None:
    reranker = FakeReranker()
    pipeline = RetrievalPipeline(
        vector_store=FakeVectorStore(),
        embeddings=FakeEmbeddings(),
        reranker=reranker,
        config=RAGConfig(retrieval_mode="hybrid", dense_top_k=5, bm25_top_k=5, rerank_top_k=5, final_top_k=2),
    )

    result = pipeline.retrieve("Eiffel Tower Paris")

    assert result.diagnostics["retrieval_mode"] == "hybrid"
    assert result.diagnostics["dense_candidate_count"] == 1
    assert result.diagnostics["bm25_candidate_count"] >= 1
    assert result.diagnostics["merged_candidate_count"] >= 2
    assert result.chunks[0]["final_rank"] == 1
    assert all("fusion_score" in chunk for chunk in result.chunks)
    assert reranker.calls == 1


def test_reranker_not_called_when_disabled() -> None:
    reranker = FakeReranker()
    pipeline = RetrievalPipeline(
        vector_store=FakeVectorStore(),
        embeddings=FakeEmbeddings(),
        reranker=reranker,
        config=RAGConfig(retrieval_mode="dense", use_reranker=False, final_top_k=1),
    )

    result = pipeline.retrieve("Paris")

    assert reranker.calls == 0
    assert result.diagnostics["reranker_used"] is False
    assert result.chunks[0]["dense_score"] == 0.9
