import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any


@dataclass
class IndexedChunk:
    text: str
    metadata: dict[str, Any]
    term_counts: Counter
    length: int


class BM25Retriever:
    def __init__(self, chunks: list[dict] | None = None, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[IndexedChunk] = []
        self._document_frequency: Counter = Counter()
        self._average_length = 0.0
        if chunks:
            self.index(chunks)

    def index(self, chunks: list[dict]) -> None:
        self._chunks = []
        self._document_frequency = Counter()

        for chunk in chunks:
            text = str(chunk.get("text") or "")
            terms = _tokenize(text)
            counts = Counter(terms)
            indexed = IndexedChunk(
                text=text,
                metadata=dict(chunk.get("metadata") or {}),
                term_counts=counts,
                length=max(1, len(terms)),
            )
            self._chunks.append(indexed)
            self._document_frequency.update(set(terms))

        if self._chunks:
            self._average_length = sum(chunk.length for chunk in self._chunks) / len(self._chunks)
        else:
            self._average_length = 0.0

    def retrieve(self, query: str, top_k: int = 30) -> list[dict]:
        if not self._chunks:
            return []

        query_terms = _tokenize(query)
        if not query_terms:
            return []

        scored = []
        for chunk in self._chunks:
            score = self._score(query_terms, chunk)
            if score <= 0:
                continue
            scored.append(
                {
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "bm25_score": score,
                    "retrieval_sources": ["bm25"],
                }
            )

        return sorted(scored, key=lambda item: item["bm25_score"], reverse=True)[:top_k]

    def _score(self, query_terms: list[str], chunk: IndexedChunk) -> float:
        score = 0.0
        total_docs = len(self._chunks)
        for term in query_terms:
            term_frequency = chunk.term_counts.get(term, 0)
            if term_frequency == 0:
                continue
            doc_frequency = self._document_frequency.get(term, 0)
            idf = math.log(1 + (total_docs - doc_frequency + 0.5) / (doc_frequency + 0.5))
            denominator = term_frequency + self.k1 * (
                1 - self.b + self.b * (chunk.length / max(1.0, self._average_length))
            )
            score += idf * ((term_frequency * (self.k1 + 1)) / denominator)
        return float(score)


def _tokenize(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if len(token) > 1
    ]
