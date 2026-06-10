from pathlib import Path
import logging
from time import perf_counter

from fastapi import UploadFile

from backend.rag.chunker import chunk_documents
from backend.rag.document_loader import load_document, save_upload_file
from backend.rag.embeddings import EmbeddingProvider, SentenceTransformerEmbeddings
from backend.rag.reranker import CrossEncoderReranker
from backend.rag.vector_store import VectorStore


logger = logging.getLogger(__name__)


class LocalRAGService:
    def __init__(
        self,
        embeddings: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.embeddings = embeddings or SentenceTransformerEmbeddings()
        self.vector_store = vector_store or VectorStore()
        self.reranker = reranker or CrossEncoderReranker()

    async def index_upload(self, upload_file: UploadFile) -> dict:
        filename = upload_file.filename or "uploaded_file"
        content_type = upload_file.content_type or "application/octet-stream"
        upload_started_at = perf_counter()
        logger.info("Upload received: filename=%s content_type=%s", filename, content_type)

        step_started_at = perf_counter()
        saved_path = await save_upload_file(upload_file)
        logger.info(
            "Upload file saved: path=%s duration_ms=%.2f",
            saved_path,
            _elapsed_ms(step_started_at),
        )

        result = self.index_file(saved_path)
        result["latency_ms"] = _elapsed_ms(upload_started_at)
        logger.info(
            "Upload completed: filename=%s chunks_indexed=%s total_duration_ms=%.2f",
            result["filename"],
            result["chunks_indexed"],
            result["latency_ms"],
        )
        return result

    def index_file(self, path: Path) -> dict:
        logger.info("Indexing started: path=%s", path)

        step_started_at = perf_counter()
        pages = load_document(path)
        logger.info(
            "Text extracted: filename=%s pages_loaded=%s duration_ms=%.2f",
            path.name,
            len(pages),
            _elapsed_ms(step_started_at),
        )

        step_started_at = perf_counter()
        chunks = chunk_documents(pages)
        logger.info(
            "Chunks created: filename=%s chunks=%s duration_ms=%.2f",
            path.name,
            len(chunks),
            _elapsed_ms(step_started_at),
        )

        step_started_at = perf_counter()
        embeddings = self.embeddings.embed_texts([chunk.text for chunk in chunks])
        logger.info(
            "Embeddings generated: filename=%s embeddings=%s duration_ms=%.2f",
            path.name,
            len(embeddings),
            _elapsed_ms(step_started_at),
        )

        step_started_at = perf_counter()
        indexed_count = self.vector_store.add_chunks(chunks, embeddings)
        logger.info(
            "Vector store indexed: filename=%s chunks_indexed=%s duration_ms=%.2f",
            path.name,
            indexed_count,
            _elapsed_ms(step_started_at),
        )

        return {
            "filename": path.name,
            "file_type": path.suffix.lower().lstrip("."),
            "pages_loaded": len(pages),
            "chunks_indexed": indexed_count,
        }

    def has_documents(self) -> bool:
        return self.vector_store.has_documents()

    def search(self, query: str) -> dict:
        started_at = perf_counter()
        if not self.has_documents():
            return {
                "answer": "No local documents have been indexed yet. Upload a PDF, TXT, or Markdown file first.",
                "sources": [],
                "used_agents": ["local_rag"],
                "latency_ms": _latency_ms(started_at),
                "retrieved_chunks": [],
            }

        query_embedding = self.embeddings.embed_query(query)
        candidates = self.vector_store.query(query_embedding, top_k=20)
        retrieved = self.reranker.rerank(query, candidates, top_k=5)

        return {
            "answer": _build_answer(query, retrieved),
            "sources": _build_sources(retrieved),
            "used_agents": ["local_rag"],
            "latency_ms": _latency_ms(started_at),
            "retrieved_chunks": _serialize_chunks(retrieved),
        }


def _build_answer(query: str, chunks: list[dict]) -> str:
    if not chunks:
        return f"No relevant local document chunks were found for: {query}"

    context = " ".join(chunk["text"] for chunk in chunks[:3])
    if len(context) > 900:
        context = f"{context[:900].rstrip()}..."

    return f"Based on the uploaded documents: {context}"


def _build_sources(chunks: list[dict]) -> list[str]:
    sources: list[str] = []
    seen: set[str] = set()

    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        source = str(metadata.get("source_file", "unknown"))
        if "page_number" in metadata:
            source = f"{source} page {metadata['page_number']}"
        source = f"{source} chunk {metadata.get('chunk_index', '?')}"
        if source not in seen:
            seen.add(source)
            sources.append(source)

    return sources


def _serialize_chunks(chunks: list[dict]) -> list[dict]:
    return [
        {
            "text": chunk.get("text", ""),
            "metadata": chunk.get("metadata", {}),
            "score": chunk.get("rerank_score", chunk.get("score")),
        }
        for chunk in chunks
    ]


def _latency_ms(started_at: float) -> float:
    return round((perf_counter() - started_at) * 1000, 2)


def _elapsed_ms(started_at: float) -> float:
    return round((perf_counter() - started_at) * 1000, 2)
