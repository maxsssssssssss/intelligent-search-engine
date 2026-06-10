import logging
import os
import re


DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        if not candidates:
            return []

        model = self._load_model()
        if model is None:
            return self._fallback_rerank(query, candidates, top_k)

        pairs = [(query, candidate["text"]) for candidate in candidates]
        scores = model.predict(pairs)
        ranked = []
        for candidate, score in zip(candidates, scores):
            candidate = dict(candidate)
            candidate["rerank_score"] = float(score)
            ranked.append(candidate)

        return sorted(ranked, key=lambda item: item["rerank_score"], reverse=True)[:top_k]

    def _load_model(self):
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            logger.warning("sentence-transformers is not installed; using lexical reranker fallback")
            return None

        allow_download = os.getenv("RAG_ALLOW_MODEL_DOWNLOAD", "false").lower() == "true"
        logger.info(
            "Loading reranker model '%s' with local_files_only=%s",
            self.model_name,
            not allow_download,
        )
        try:
            self._model = CrossEncoder(
                self.model_name,
                local_files_only=not allow_download,
            )
        except Exception as exc:
            logger.warning(
                "Reranker model '%s' could not be loaded locally; using lexical fallback. "
                "Set RAG_ALLOW_MODEL_DOWNLOAD=true to allow model downloads during startup. Error: %s",
                self.model_name,
                exc,
            )
            return None

        logger.info("Reranker model '%s' loaded", self.model_name)
        return self._model

    def _fallback_rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        query_terms = set(re.findall(r"\w+", query.lower()))
        ranked = []
        for candidate in candidates:
            text_terms = set(re.findall(r"\w+", candidate["text"].lower()))
            overlap = len(query_terms & text_terms)
            candidate = dict(candidate)
            candidate["rerank_score"] = float(overlap) + float(candidate.get("score", 0.0))
            ranked.append(candidate)

        return sorted(ranked, key=lambda item: item["rerank_score"], reverse=True)[:top_k]
