from hashlib import sha256
import logging
import math
import os
import re
from typing import Protocol


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FALLBACK_DIMENSIONS = 384
logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class SentenceTransformerEmbeddings:
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None
        self._fallback = HashingEmbeddings()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        model = self._load_model()
        if model is None:
            return self._fallback.embed_texts(texts)
        embeddings = model.encode(texts, normalize_embeddings=True)
        return [embedding.tolist() for embedding in embeddings]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def _load_model(self):
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            logger.warning("sentence-transformers is not installed; using hashing embeddings fallback")
            return None

        allow_download = os.getenv("RAG_ALLOW_MODEL_DOWNLOAD", "false").lower() == "true"
        logger.info(
            "Loading embedding model '%s' with local_files_only=%s",
            self.model_name,
            not allow_download,
        )
        try:
            self._model = SentenceTransformer(
                self.model_name,
                local_files_only=not allow_download,
            )
        except Exception as exc:
            logger.warning(
                "Embedding model '%s' could not be loaded locally; using hashing fallback. "
                "Set RAG_ALLOW_MODEL_DOWNLOAD=true to allow model downloads during startup. Error: %s",
                self.model_name,
                exc,
            )
            return None

        logger.info("Embedding model '%s' loaded", self.model_name)
        return self._model


class HashingEmbeddings:
    """Deterministic fallback used when sentence-transformers is unavailable."""

    def __init__(self, dimensions: int = FALLBACK_DIMENSIONS) -> None:
        self.dimensions = dimensions

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"\w+", text.lower())
        for token in tokens:
            digest = sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector

        return [value / norm for value in vector]
