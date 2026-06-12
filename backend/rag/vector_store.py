from pathlib import Path
from hashlib import sha1
import json
import logging
import math
import re
from time import perf_counter
from uuid import uuid4

from backend.rag.chunker import DocumentChunk
from backend.rag.config import DEFAULT_CHUNK_PROFILE, DEFAULT_EMBEDDING_MODEL


CHROMA_DIR = Path("data/chroma")
CHROMA_DB_DIR = CHROMA_DIR / "chromadb"
COLLECTION_NAME = "local_documents"
logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(
        self,
        persist_dir: Path = CHROMA_DIR,
        collection_name: str | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        chunk_profile: str = DEFAULT_CHUNK_PROFILE,
    ) -> None:
        self.persist_dir = persist_dir
        self._chroma_path = self.persist_dir / "chromadb"
        self.embedding_model = embedding_model
        self.chunk_profile = chunk_profile
        self.collection_name = collection_name or collection_name_for(embedding_model, chunk_profile)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._chroma_path.mkdir(parents=True, exist_ok=True)
        self._fallback_path = self.persist_dir / f"{self.collection_name}_fallback_store.json"
        self._client = None
        self._collection = None
        self._use_chroma = self._init_chroma()

    def has_documents(self) -> bool:
        return self.document_count() > 0

    def document_count(self) -> int:
        if self._use_chroma:
            return int(self._collection.count())
        return len(self._load_fallback())

    def source_files(self) -> list[str]:
        if self._use_chroma:
            return self._chroma_source_files()

        files = {
            str(record.get("metadata", {}).get("source_file"))
            for record in self._load_fallback()
            if record.get("metadata", {}).get("source_file")
        }
        return sorted(files)

    def metadata(self) -> dict[str, str]:
        return {
            "embedding_model": self.embedding_model,
            "chunk_profile": self.chunk_profile,
            "collection_name": self.collection_name,
        }

    def add_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        if not chunks:
            return 0

        if self._use_chroma:
            self._collection.upsert(
                ids=[_chunk_id(chunk) for chunk in chunks],
                documents=[chunk.text for chunk in chunks],
                embeddings=embeddings,
                metadatas=[_sanitize_metadata(chunk.metadata) for chunk in chunks],
            )
            return len(chunks)

        records = self._load_fallback()
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            records.append(
                {
                    "id": _chunk_id(chunk),
                    "text": chunk.text,
                    "metadata": _sanitize_metadata(chunk.metadata),
                    "embedding": embedding,
                }
            )
        self._save_fallback(records)
        return len(chunks)

    def query(self, query_embedding: list[float], top_k: int = 20) -> list[dict]:
        if self._use_chroma:
            if self._collection.count() == 0:
                return []

            result = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
            documents = result.get("documents", [[]])[0]
            metadatas = result.get("metadatas", [[]])[0]
            distances = result.get("distances", [[]])[0]
            return [
                {
                    "text": document,
                    "metadata": metadata or {},
                    "distance": distance,
                    "score": 1.0 / (1.0 + float(distance)),
                    "dense_score": 1.0 / (1.0 + float(distance)),
                    "retrieval_sources": ["dense"],
                }
                for document, metadata, distance in zip(documents, metadatas, distances)
            ]

        records = self._load_fallback()
        ranked = sorted(
            records,
            key=lambda record: _cosine_similarity(query_embedding, record["embedding"]),
            reverse=True,
        )
        return [
            {
                "text": record["text"],
                "metadata": record["metadata"],
                "distance": 1.0 - _cosine_similarity(query_embedding, record["embedding"]),
                "score": _cosine_similarity(query_embedding, record["embedding"]),
                "dense_score": _cosine_similarity(query_embedding, record["embedding"]),
                "retrieval_sources": ["dense"],
            }
            for record in ranked[:top_k]
        ]

    def all_chunks(self) -> list[dict]:
        if self._use_chroma:
            count = self.document_count()
            if count == 0:
                return []
            result = self._collection.get(limit=min(count, 10000), include=["documents", "metadatas"])
            return [
                {"text": document, "metadata": metadata or {}}
                for document, metadata in zip(result.get("documents", []), result.get("metadatas", []))
            ]
        return [
            {"text": record["text"], "metadata": record["metadata"]}
            for record in self._load_fallback()
        ]

    def _chroma_source_files(self) -> list[str]:
        try:
            count = self.document_count()
            if count == 0:
                return []
            result = self._collection.get(limit=min(count, 5000), include=["metadatas"])
        except Exception as exc:
            logger.warning("Unable to read ChromaDB source metadata: %s", exc)
            return []

        files = {
            str(metadata.get("source_file"))
            for metadata in result.get("metadatas", [])
            if isinstance(metadata, dict) and metadata.get("source_file")
        }
        return sorted(files)

    def _init_chroma(self) -> bool:
        started_at = perf_counter()
        logger.info("Initializing ChromaDB vector store at %s", self._chroma_path)
        try:
            logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)
            import chromadb
            from chromadb.config import Settings
        except ImportError:
            logger.warning("chromadb is not installed; using JSON vector store fallback")
            return False

        try:
            self._client = chromadb.PersistentClient(
                path=str(self._chroma_path),
                settings=Settings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(name=self.collection_name)
        except Exception as exc:
            logger.warning(
                "ChromaDB initialization failed at %s; using JSON vector store fallback. Error: %s",
                self._chroma_path,
                exc,
            )
            return False

        logger.info("ChromaDB vector store initialized in %.2f ms", (perf_counter() - started_at) * 1000)
        return True

    def _load_fallback(self) -> list[dict]:
        if not self._fallback_path.exists():
            return []
        return json.loads(self._fallback_path.read_text(encoding="utf-8"))

    def _save_fallback(self, records: list[dict]) -> None:
        self._fallback_path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def _chunk_id(chunk: DocumentChunk) -> str:
    if chunk.metadata.get("chunk_id"):
        return str(chunk.metadata["chunk_id"])
    source_file = chunk.metadata.get("source_file", "unknown")
    chunk_index = chunk.metadata.get("chunk_index", uuid4().hex)
    digest = sha1(chunk.text.encode("utf-8")).hexdigest()[:16]
    return f"{source_file}:{chunk_index}:{digest}"


def collection_name_for(embedding_model: str, chunk_profile: str) -> str:
    model_part = _safe_name(embedding_model.split("/")[-1])
    profile_part = _safe_name(chunk_profile)
    return f"local_rag_{model_part}_{profile_part}"[:63]


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_").lower()
    return cleaned or "default"


def _sanitize_metadata(metadata: dict) -> dict[str, int | float | str | bool]:
    return {
        key: value
        for key, value in metadata.items()
        if isinstance(value, (str, int, float, bool))
    }


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0

    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
