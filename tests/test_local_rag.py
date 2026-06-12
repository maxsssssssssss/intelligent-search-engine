from pathlib import Path

from backend.rag.embeddings import HashingEmbeddings
from backend.rag.config import RAGConfig
from backend.rag.local_rag import LocalRAGService, _build_answer, _dedupe_chunks


class MemoryVectorStore:
    def __init__(self) -> None:
        self.records = []

    def has_documents(self) -> bool:
        return bool(self.records)

    def add_chunks(self, chunks, embeddings) -> int:
        for chunk, embedding in zip(chunks, embeddings):
            self.records.append(
                {
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "embedding": embedding,
                    "score": 1.0,
                    "distance": 0.0,
                }
            )
        return len(chunks)

    def query(self, query_embedding, top_k: int = 20) -> list[dict]:
        return [
            {
                "text": record["text"],
                "metadata": record["metadata"],
                "score": record["score"],
                "distance": record["distance"],
            }
            for record in self.records[:top_k]
        ]

    def all_chunks(self) -> list[dict]:
        return [
            {"text": record["text"], "metadata": record["metadata"]}
            for record in self.records
        ]

    def metadata(self) -> dict:
        return {
            "embedding_model": "hashing-test",
            "chunk_profile": "sentence_500_50",
            "collection_name": "memory",
        }


class PassthroughReranker:
    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        return candidates[:top_k]


def test_local_rag_indexes_and_retrieves_text_file(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text(
        "Paris is the capital of France. It is known for the Eiffel Tower.",
        encoding="utf-8",
    )
    service = LocalRAGService(
        embeddings=HashingEmbeddings(),
        vector_store=MemoryVectorStore(),
        reranker=PassthroughReranker(),
        config=RAGConfig(embedding_model="hashing-test", reranker_model="test-reranker"),
    )

    index_result = service.index_file(path)
    search_result = service.search("What is the capital of France?")

    assert index_result["chunks_indexed"] == 1
    assert search_result["used_agents"] == ["local_rag"]
    assert "Paris is the capital of France" in search_result["answer"]
    assert search_result["sources"] == ["notes.txt chunk 0"]
    assert search_result["retrieved_chunks"][0]["metadata"]["source_file"] == "notes.txt"
    assert search_result["retrieved_chunks"][0]["dense_score"] == 1.0
    assert search_result["retrieval_metadata"]["retrieval_mode"] == "dense"
    assert search_result["retrieval_metadata"]["chunk_profile"] == "sentence_500_50"
    assert search_result["retrieval_metadata"]["embedding_model"] == "hashing-test"
    assert search_result["retrieval_metadata"]["final_chunk_count"] == 1
    assert search_result["document_state"]["collection_name"] == "memory"


def test_build_answer_extracts_relevant_sentences_without_concatenating_everything() -> None:
    chunks = [
        {
            "text": (
                "The Local RAG pipeline loads uploaded documents. "
                "It chunks text, generates embeddings, stores vectors, retrieves candidates, and reranks results. "
                "This unrelated sentence should not dominate the answer."
            ),
            "metadata": {"source_file": "demo.txt", "chunk_index": 0},
            "score": 1.0,
        }
    ]

    answer = _build_answer("What does the Local RAG pipeline do?", chunks)

    assert "loads uploaded documents" in answer
    assert "chunks text" in answer
    assert len(answer.split(".")) <= 5


def test_dedupe_chunks_removes_identical_and_near_identical_text() -> None:
    chunks = [
        {
            "text": "The Local RAG pipeline chunks text and stores vectors.",
            "metadata": {"source_file": "first.txt", "chunk_index": 0},
        },
        {
            "text": "The Local RAG pipeline chunks text and stores vectors.",
            "metadata": {"source_file": "second.txt", "chunk_index": 0},
        },
        {
            "text": "The Local RAG pipeline chunks text and stores vector data.",
            "metadata": {"source_file": "third.txt", "chunk_index": 0},
        },
        {
            "text": "The Router Agent selects sources for a query.",
            "metadata": {"source_file": "router.txt", "chunk_index": 0},
        },
    ]

    deduped = _dedupe_chunks(chunks)

    assert len(deduped) == 2
    assert deduped[0]["metadata"]["source_file"] == "first.txt"
    assert deduped[1]["metadata"]["source_file"] == "router.txt"
