from pathlib import Path
import logging
import re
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

    def document_state(self) -> dict:
        count = _document_count(self.vector_store)
        return {
            "indexed_document_count": count,
            "source_filenames": _source_files(self.vector_store),
            "persisted_local_store": count > 0,
        }

    def search(self, query: str) -> dict:
        started_at = perf_counter()
        document_state = self.document_state()
        if not self.has_documents():
            return {
                "answer": "No uploaded documents are currently indexed.",
                "sources": [],
                "used_agents": ["local_rag"],
                "latency_ms": _latency_ms(started_at),
                "retrieved_chunks": [],
                "document_state": document_state,
            }

        query_embedding = self.embeddings.embed_query(query)
        candidates = self.vector_store.query(query_embedding, top_k=20)
        retrieved = self.reranker.rerank(query, candidates, top_k=5)
        retrieved = _dedupe_chunks(retrieved)

        return {
            "answer": _build_answer(query, retrieved),
            "sources": _build_sources(retrieved),
            "used_agents": ["local_rag"],
            "latency_ms": _latency_ms(started_at),
            "retrieved_chunks": _serialize_chunks(retrieved),
            "document_state": document_state,
        }


def _build_answer(query: str, chunks: list[dict]) -> str:
    if not chunks:
        return f"No relevant local document chunks were found for: {query}"

    summary_sentences = _select_summary_sentences(query, chunks)
    if not summary_sentences:
        return "The uploaded documents were retrieved, but no concise extractive answer could be formed."

    context = " ".join(summary_sentences)

    return f"Based on the uploaded documents: {context}"


def _select_summary_sentences(query: str, chunks: list[dict], max_sentences: int = 4) -> list[str]:
    query_terms = _terms(query)
    fact_terms = {
        "load",
        "loaded",
        "upload",
        "uploaded",
        "chunk",
        "embed",
        "embedding",
        "store",
        "retrieve",
        "retrieval",
        "rerank",
        "source",
        "metadata",
        "route",
        "router",
        "agent",
        "future",
        "improvement",
    }
    scored_sentences: list[tuple[float, int, str]] = []
    seen: set[str] = set()

    for chunk_index, chunk in enumerate(chunks):
        text = chunk.get("text", "")
        for sentence in _split_sentences(text):
            normalized = _normalize_text(sentence)
            if normalized in seen:
                continue
            seen.add(normalized)

            sentence_terms = _terms(sentence)
            overlap = len(query_terms & sentence_terms)
            fact_overlap = len(fact_terms & sentence_terms)
            if overlap == 0 and fact_overlap == 0 and scored_sentences:
                continue

            score = overlap + (fact_overlap * 0.35) + max(0.0, 1.0 - (chunk_index * 0.1))
            scored_sentences.append((score, chunk_index, sentence))

    selected = sorted(scored_sentences, key=lambda item: (-item[0], item[1]))[:max_sentences]
    selected_in_original_order = sorted(selected, key=lambda item: (item[1], _sentence_position(chunks[item[1]].get("text", ""), item[2])))
    return [sentence for _score, _chunk_index, sentence in selected_in_original_order]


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


def _dedupe_chunks(chunks: list[dict], similarity_threshold: float = 0.85) -> list[dict]:
    unique_chunks: list[dict] = []
    fingerprints: list[set[str]] = []

    for chunk in chunks:
        text = chunk.get("text", "")
        normalized = _normalize_text(text)
        terms = _terms(normalized)
        if not normalized:
            continue

        duplicate = normalized in [_normalize_text(existing.get("text", "")) for existing in unique_chunks]
        if not duplicate:
            duplicate = any(_jaccard_similarity(terms, existing_terms) >= similarity_threshold for existing_terms in fingerprints)

        if duplicate:
            continue

        unique_chunks.append(chunk)
        fingerprints.append(terms)

    return unique_chunks


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def _terms(text: str) -> set[str]:
    return {_simple_stem(term) for term in re.findall(r"\w+", text.lower())}


def _normalize_text(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def _jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _sentence_position(text: str, sentence: str) -> int:
    position = text.find(sentence)
    return position if position >= 0 else len(text)


def _simple_stem(term: str) -> str:
    if len(term) > 4 and term.endswith("ing"):
        return term[:-3]
    if len(term) > 3 and term.endswith("ed"):
        return term[:-2]
    if len(term) > 3 and term.endswith("s"):
        return term[:-1]
    return term


def _latency_ms(started_at: float) -> float:
    return round((perf_counter() - started_at) * 1000, 2)


def _elapsed_ms(started_at: float) -> float:
    return round((perf_counter() - started_at) * 1000, 2)


def _document_count(vector_store) -> int:
    document_count = getattr(vector_store, "document_count", None)
    if callable(document_count):
        return int(document_count())
    records = getattr(vector_store, "records", None)
    if isinstance(records, list):
        return len(records)
    return 1 if vector_store.has_documents() else 0


def _source_files(vector_store) -> list[str]:
    source_files = getattr(vector_store, "source_files", None)
    if callable(source_files):
        return source_files()
    records = getattr(vector_store, "records", None)
    if isinstance(records, list):
        files = {
            str(record.get("metadata", {}).get("source_file"))
            for record in records
            if record.get("metadata", {}).get("source_file")
        }
        return sorted(files)
    return []
