from pathlib import Path

from backend.rag.embeddings import HashingEmbeddings
from backend.rag.local_rag import LocalRAGService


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
    )

    index_result = service.index_file(path)
    search_result = service.search("What is the capital of France?")

    assert index_result["chunks_indexed"] == 1
    assert search_result["used_agents"] == ["local_rag"]
    assert "Paris is the capital of France" in search_result["answer"]
    assert search_result["sources"] == ["notes.txt chunk 0"]
    assert search_result["retrieved_chunks"][0]["metadata"]["source_file"] == "notes.txt"
