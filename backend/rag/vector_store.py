from pathlib import Path
from hashlib import sha1
import json
import logging
import math
from time import perf_counter
from uuid import uuid4

from backend.rag.chunker import DocumentChunk


CHROMA_DIR = Path("data/chroma")
CHROMA_DB_DIR = CHROMA_DIR / "chromadb"
COLLECTION_NAME = "local_documents"
logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(
        self,
        persist_dir: Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.persist_dir = persist_dir
        self._chroma_path = self.persist_dir / "chromadb"
        self.collection_name = collection_name
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._chroma_path.mkdir(parents=True, exist_ok=True)
        self._fallback_path = self.persist_dir / "fallback_store.json"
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
            }
            for record in ranked[:top_k]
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
    source_file = chunk.metadata.get("source_file", "unknown")
    chunk_index = chunk.metadata.get("chunk_index", uuid4().hex)
    digest = sha1(chunk.text.encode("utf-8")).hexdigest()[:16]
    return f"{source_file}:{chunk_index}:{digest}"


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
