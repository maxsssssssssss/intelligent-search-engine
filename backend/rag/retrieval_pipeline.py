import re
from dataclasses import dataclass
from typing import Any

from backend.rag.config import RAGConfig
from backend.rag.lexical_retriever import BM25Retriever


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[dict]
    diagnostics: dict[str, Any]


class RetrievalPipeline:
    def __init__(
        self,
        vector_store,
        embeddings,
        reranker=None,
        config: RAGConfig | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.embeddings = embeddings
        self.reranker = reranker
        self.config = config or RAGConfig()

    def retrieve(self, query: str) -> RetrievalResult:
        dense_candidates = self._dense_candidates(query)
        bm25_candidates = self._bm25_candidates(query)
        merged = _merge_candidates(dense_candidates, bm25_candidates)
        candidates = _rank_by_fusion(merged)
        candidates_for_rerank = candidates[: self.config.rerank_top_k]
        reranker_used = False

        if self.config.use_reranker and self.reranker and candidates_for_rerank:
            reranker_used = True
            candidates = self.reranker.rerank(query, candidates_for_rerank, top_k=self.config.rerank_top_k)
        else:
            candidates = candidates_for_rerank

        candidates = _sort_after_rerank(candidates)
        if self.config.use_mmr:
            candidates = _mmr_select(query, candidates, self.config.final_top_k, self.config.mmr_lambda)
        else:
            candidates = candidates[: self.config.final_top_k]

        final_chunks = []
        for final_rank, candidate in enumerate(candidates, start=1):
            item = dict(candidate)
            item["final_rank"] = final_rank
            item.setdefault("retrieval_sources", [])
            final_chunks.append(item)

        return RetrievalResult(
            chunks=final_chunks,
            diagnostics={
                "retrieval_mode": self.config.retrieval_mode,
                "dense_candidate_count": len(dense_candidates),
                "bm25_candidate_count": len(bm25_candidates),
                "merged_candidate_count": len(merged),
                "retrieved_candidate_count": len(merged),
                "fusion_method": "rrf" if self.config.retrieval_mode == "hybrid" else self.config.retrieval_mode,
                "reranker_used": reranker_used,
                "mmr_enabled": self.config.use_mmr,
                "mmr_lambda": self.config.mmr_lambda,
            },
        )

    def _dense_candidates(self, query: str) -> list[dict]:
        if self.config.retrieval_mode not in {"dense", "hybrid"}:
            return []
        query_embedding = self.embeddings.embed_query(query)
        candidates = self.vector_store.query(query_embedding, top_k=self.config.dense_top_k)
        for rank, candidate in enumerate(candidates, start=1):
            candidate.setdefault("dense_score", candidate.get("score"))
            candidate.setdefault("retrieval_sources", [])
            if "dense" not in candidate["retrieval_sources"]:
                candidate["retrieval_sources"].append("dense")
            candidate["dense_rank"] = rank
        return candidates

    def _bm25_candidates(self, query: str) -> list[dict]:
        if self.config.retrieval_mode not in {"bm25", "hybrid"}:
            return []
        retriever = BM25Retriever(self.vector_store.all_chunks())
        candidates = retriever.retrieve(query, top_k=self.config.bm25_top_k)
        for rank, candidate in enumerate(candidates, start=1):
            candidate["bm25_rank"] = rank
        return candidates


def _merge_candidates(dense_candidates: list[dict], bm25_candidates: list[dict]) -> list[dict]:
    merged: dict[str, dict] = {}
    for source_name, candidates in (("dense", dense_candidates), ("bm25", bm25_candidates)):
        for rank, candidate in enumerate(candidates, start=1):
            key = _candidate_key(candidate)
            existing = merged.setdefault(key, {"text": candidate.get("text", ""), "metadata": candidate.get("metadata", {})})
            existing["text"] = existing.get("text") or candidate.get("text", "")
            existing["metadata"] = {**candidate.get("metadata", {}), **existing.get("metadata", {})}
            existing.setdefault("retrieval_sources", [])
            if source_name not in existing["retrieval_sources"]:
                existing["retrieval_sources"].append(source_name)
            if candidate.get("dense_score") is not None:
                existing["dense_score"] = candidate["dense_score"]
                existing["dense_rank"] = candidate.get("dense_rank", rank)
            if candidate.get("bm25_score") is not None:
                existing["bm25_score"] = candidate["bm25_score"]
                existing["bm25_rank"] = candidate.get("bm25_rank", rank)
    return list(merged.values())


def _rank_by_fusion(candidates: list[dict], rrf_k: int = 60) -> list[dict]:
    ranked = []
    for candidate in candidates:
        dense_rank = candidate.get("dense_rank")
        bm25_rank = candidate.get("bm25_rank")
        fusion_score = 0.0
        if isinstance(dense_rank, int):
            fusion_score += 1.0 / (rrf_k + dense_rank)
        if isinstance(bm25_rank, int):
            fusion_score += 1.0 / (rrf_k + bm25_rank)
        if fusion_score == 0:
            fusion_score = float(candidate.get("dense_score") or candidate.get("bm25_score") or 0.0)
        candidate = dict(candidate)
        candidate["fusion_score"] = fusion_score
        ranked.append(candidate)
    return sorted(ranked, key=lambda item: item.get("fusion_score", 0.0), reverse=True)


def _sort_after_rerank(candidates: list[dict]) -> list[dict]:
    return sorted(
        candidates,
        key=lambda item: (
            item.get("rerank_score") is not None,
            float(item.get("rerank_score") or item.get("fusion_score") or item.get("dense_score") or item.get("bm25_score") or 0.0),
        ),
        reverse=True,
    )


def _mmr_select(query: str, candidates: list[dict], top_k: int, lambda_mult: float) -> list[dict]:
    selected: list[dict] = []
    remaining = list(candidates)
    query_terms = _terms(query)

    while remaining and len(selected) < top_k:
        best_index = 0
        best_score = float("-inf")
        for index, candidate in enumerate(remaining):
            relevance = _candidate_relevance(candidate)
            similarity = max((_jaccard(_terms(candidate.get("text", "")), _terms(item.get("text", ""))) for item in selected), default=0.0)
            query_overlap = _jaccard(query_terms, _terms(candidate.get("text", "")))
            score = lambda_mult * (relevance + query_overlap) - (1 - lambda_mult) * similarity
            if score > best_score:
                best_score = score
                best_index = index
        selected.append(remaining.pop(best_index))

    return selected


def _candidate_relevance(candidate: dict) -> float:
    return float(candidate.get("rerank_score") or candidate.get("fusion_score") or candidate.get("dense_score") or candidate.get("bm25_score") or 0.0)


def _candidate_key(candidate: dict) -> str:
    metadata = candidate.get("metadata") or {}
    if metadata.get("chunk_id"):
        return str(metadata["chunk_id"])
    return f"{metadata.get('source_file', '')}:{metadata.get('chunk_index', '')}:{candidate.get('text', '')[:80]}"


def _terms(text: str) -> set[str]:
    return {term for term in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(term) > 1}


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)
