from dataclasses import dataclass
from hashlib import sha1
import math
import re
from time import perf_counter
from typing import Any

from backend.rag.config import RAGConfig, chunk_profile_settings
from backend.rag.document_loader import DocumentPage
from backend.rag.embeddings import HashingEmbeddings


@dataclass(frozen=True)
class SemanticChunk:
    text: str
    metadata: dict[str, str | int | float | bool]


def semantic_chunk_page(
    page: DocumentPage,
    config: RAGConfig,
    embeddings=None,
    heading: str | None = None,
) -> list[SemanticChunk]:
    started_at = perf_counter()
    try:
        sentences = split_sentences(page.text, preferred=config.semantic_sentence_splitter)
        if not sentences:
            return []
        windows = _coarse_windows(sentences, config.semantic_coarse_chars, config.semantic_max_sentences_for_full_embed)
        coarse_used = len(windows) > 1 or len(sentences) > config.semantic_max_sentences_for_full_embed
        embedding_provider = embeddings or HashingEmbeddings()
        semantic_chunks: list[SemanticChunk] = []

        for window_index, window_sentences in enumerate(windows):
            semantic_chunks.extend(
                _semantic_chunks_for_window(
                    page=page,
                    sentences=window_sentences,
                    config=config,
                    embeddings=embedding_provider,
                    heading=heading,
                    coarse_used=coarse_used,
                    coarse_window_count=len(windows),
                    coarse_window_index=window_index,
                    started_at=started_at,
                )
            )
        return semantic_chunks
    except Exception as exc:
        return _fallback_chunks(
            page=page,
            config=config,
            heading=heading,
            reason=str(exc) or exc.__class__.__name__,
            started_at=started_at,
        )


def split_sentences(text: str, preferred: str = "spacy") -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    for splitter in _splitter_order(preferred):
        try:
            sentences = splitter(cleaned)
        except Exception:
            sentences = []
        if sentences:
            return [_clean_sentence(sentence) for sentence in sentences if _clean_sentence(sentence)]
    return []


def _semantic_chunks_for_window(
    page: DocumentPage,
    sentences: list[str],
    config: RAGConfig,
    embeddings,
    heading: str | None,
    coarse_used: bool,
    coarse_window_count: int,
    coarse_window_index: int,
    started_at: float,
) -> list[SemanticChunk]:
    sentence_embeddings = _embed_sentences(embeddings, sentences, config.semantic_batch_size)
    similarities = _adjacent_similarities(sentence_embeddings)
    breakpoints, method, ruptures_used = _semantic_breakpoints(sentence_embeddings, similarities, config)
    chunks = _build_semantic_chunks(sentences, breakpoints, similarities, config)
    return [
        SemanticChunk(
            text=" ".join(chunk_sentences),
            metadata=_semantic_metadata(
                page=page,
                text=" ".join(chunk_sentences),
                chunk_sentences=chunk_sentences,
                config=config,
                heading=heading,
                similarities=similarities,
                method=method,
                ruptures_used=ruptures_used,
                break_reason=reason,
                coarse_used=coarse_used,
                coarse_window_count=coarse_window_count,
                coarse_window_index=coarse_window_index,
                started_at=started_at,
            ),
        )
        for chunk_sentences, reason in chunks
    ]


def _embed_sentences(embeddings, sentences: list[str], batch_size: int) -> list[list[float]]:
    vectors: list[list[float]] = []
    batch_size = max(1, batch_size)
    for start in range(0, len(sentences), batch_size):
        batch = sentences[start : start + batch_size]
        vectors.extend(embeddings.embed_texts(batch))
    return vectors


def _semantic_breakpoints(
    sentence_embeddings: list[list[float]],
    similarities: list[float],
    config: RAGConfig,
) -> tuple[set[int], str, bool]:
    if config.semantic_use_ruptures and len(sentence_embeddings) >= 4:
        try:
            import ruptures as rpt

            model = rpt.Pelt(model=config.semantic_ruptures_model).fit(sentence_embeddings)
            detected = model.predict(pen=config.semantic_ruptures_penalty)
            breakpoints = {index for index in detected if 0 < index < len(sentence_embeddings)}
            if breakpoints:
                return breakpoints, "ruptures", True
        except Exception:
            pass

    threshold_breaks = {
        index + 1
        for index, similarity in enumerate(similarities)
        if similarity < config.semantic_similarity_threshold
    }
    return threshold_breaks, "similarity_threshold", False


def _build_semantic_chunks(
    sentences: list[str],
    breakpoints: set[int],
    similarities: list[float],
    config: RAGConfig,
) -> list[tuple[list[str], str]]:
    chunks: list[tuple[list[str], str]] = []
    current: list[str] = []
    previous_tail: list[str] = []

    for index, sentence in enumerate(sentences):
        if not current and previous_tail:
            current = previous_tail[-max(0, config.semantic_overlap_sentences) :]
        current.append(sentence)
        current_chars = len(" ".join(current))
        at_breakpoint = index + 1 in breakpoints
        semantic_ready = current_chars >= config.semantic_min_chars or len(current) >= config.semantic_min_sentences
        forced = current_chars >= config.semantic_max_chars or len(current) >= config.semantic_max_sentences
        is_last = index == len(sentences) - 1

        if is_last or forced or (at_breakpoint and semantic_ready):
            reason = "final" if is_last else "max_limit" if forced else "semantic_break"
            chunks.append((list(current), reason))
            previous_tail = list(current)
            current = []

    if current:
        chunks.append((current, "final"))
    return chunks


def _fallback_chunks(
    page: DocumentPage,
    config: RAGConfig,
    heading: str | None,
    reason: str,
    started_at: float,
) -> list[SemanticChunk]:
    chunk_size, overlap = chunk_profile_settings(config.semantic_fallback_profile)
    chunks = _sentence_chunks(page.text, chunk_size, overlap)
    return [
        SemanticChunk(
            text=chunk,
            metadata={
                "chunk_strategy": "semantic_similarity",
                "semantic_chunking_used": False,
                "semantic_fallback_used": True,
                "semantic_fallback_reason": reason,
                "semantic_break_method": "fallback",
                "ruptures_used": False,
                "ruptures_model": config.semantic_ruptures_model,
                "ruptures_penalty": config.semantic_ruptures_penalty,
                "semantic_similarity_threshold": config.semantic_similarity_threshold,
                "semantic_sentence_count": len(split_sentences(page.text)),
                "semantic_chunk_sentence_count": len(split_sentences(chunk)),
                "semantic_coarse_window_used": False,
                "semantic_coarse_window_count": 1,
                "semantic_embedding_batch_size": config.semantic_batch_size,
                "semantic_processing_ms": _elapsed_ms(started_at),
                **({"heading": heading} if heading else {}),
            },
        )
        for chunk in chunks
    ]


def _semantic_metadata(
    page: DocumentPage,
    text: str,
    chunk_sentences: list[str],
    config: RAGConfig,
    heading: str | None,
    similarities: list[float],
    method: str,
    ruptures_used: bool,
    break_reason: str,
    coarse_used: bool,
    coarse_window_count: int,
    coarse_window_index: int,
    started_at: float,
) -> dict[str, str | int | float | bool]:
    chunk_id = _semantic_id(page, text, coarse_window_index)
    metadata: dict[str, str | int | float | bool] = {
        "chunk_id": chunk_id,
        "parent_id": chunk_id,
        "chunk_strategy": "semantic_similarity",
        "semantic_chunking_used": True,
        "semantic_fallback_used": False,
        "semantic_break_method": method,
        "semantic_similarity_threshold": config.semantic_similarity_threshold,
        "semantic_sentence_count": len(split_sentences(page.text)),
        "semantic_chunk_sentence_count": len(chunk_sentences),
        "semantic_avg_adjacent_similarity": _avg(similarities),
        "semantic_min_adjacent_similarity": min(similarities) if similarities else 1.0,
        "semantic_max_adjacent_similarity": max(similarities) if similarities else 1.0,
        "semantic_break_reason": break_reason,
        "ruptures_used": ruptures_used,
        "ruptures_model": config.semantic_ruptures_model,
        "ruptures_penalty": config.semantic_ruptures_penalty,
        "semantic_coarse_window_used": coarse_used,
        "semantic_coarse_window_count": coarse_window_count,
        "semantic_embedding_batch_size": config.semantic_batch_size,
        "semantic_processing_ms": _elapsed_ms(started_at),
    }
    if heading:
        metadata["heading"] = heading
    return metadata


def _coarse_windows(sentences: list[str], coarse_chars: int, max_sentences: int) -> list[list[str]]:
    windows: list[list[str]] = []
    current: list[str] = []
    for sentence in sentences:
        candidate = " ".join([*current, sentence])
        if current and (len(candidate) > coarse_chars or len(current) >= max_sentences):
            windows.append(current)
            current = [sentence]
        else:
            current.append(sentence)
    if current:
        windows.append(current)
    return windows


def _adjacent_similarities(vectors: list[list[float]]) -> list[float]:
    return [_cosine(left, right) for left, right in zip(vectors, vectors[1:])]


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _splitter_order(preferred: str):
    splitters = {
        "spacy": _split_with_spacy,
        "nltk": _split_with_nltk,
        "regex": _split_with_regex,
    }
    ordered = [splitters.get(preferred, _split_with_spacy), _split_with_spacy, _split_with_nltk, _split_with_regex]
    unique = []
    for splitter in ordered:
        if splitter not in unique:
            unique.append(splitter)
    return unique


def _split_with_spacy(text: str) -> list[str]:
    import spacy

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    return [sent.text.strip() for sent in nlp(text).sents if sent.text.strip()]


def _split_with_nltk(text: str) -> list[str]:
    import nltk

    nltk.data.find("tokenizers/punkt")
    return [sent.strip() for sent in nltk.sent_tokenize(text) if sent.strip()]


def _split_with_regex(text: str) -> list[str]:
    return [sent.strip() for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if sent.strip()]


def _sentence_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    sentences = split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        candidate = " ".join([*current, sentence])
        if current and len(candidate) > chunk_size:
            chunks.append(" ".join(current))
            current = [sentence]
        else:
            current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _clean_sentence(sentence: str) -> str:
    cleaned = re.sub(r"\s+", " ", sentence).strip()
    return cleaned.strip()


def _semantic_id(page: DocumentPage, text: str, index: int) -> str:
    digest = sha1(f"{page.source_file}:semantic_similarity:{index}:{text}".encode("utf-8")).hexdigest()[:16]
    return f"{page.source_file}:semantic_similarity:{index}:{digest}"


def _avg(values: list[float]) -> float:
    if not values:
        return 1.0
    return sum(values) / len(values)


def _elapsed_ms(started_at: float) -> float:
    return round((perf_counter() - started_at) * 1000, 2)
