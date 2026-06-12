from pathlib import Path
from hashlib import sha256
import logging
import re
from time import perf_counter

from fastapi import UploadFile

from backend.rag.chunker import chunk_documents
from backend.rag.config import RAGConfig, load_rag_config
from backend.rag.document_loader import load_document, save_upload_file
from backend.rag.embeddings import EmbeddingProvider, SentenceTransformerEmbeddings
from backend.rag.query_analyzer import analyze_rag_query, covered_subtopics, missing_subtopics
from backend.rag.reranker import CrossEncoderReranker
from backend.rag.retrieval_pipeline import RetrievalPipeline
from backend.rag.vector_store import VectorStore


logger = logging.getLogger(__name__)


class LocalRAGService:
    def __init__(
        self,
        embeddings: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
        reranker: CrossEncoderReranker | None = None,
        config: RAGConfig | None = None,
    ) -> None:
        self.config = config or load_rag_config()
        self.embeddings = embeddings or SentenceTransformerEmbeddings(self.config.embedding_model)
        self.vector_store = vector_store or VectorStore(
            embedding_model=self.config.embedding_model,
            chunk_profile=self.config.chunk_profile,
        )
        self.reranker = reranker or CrossEncoderReranker(self.config.reranker_model)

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
        chunks = chunk_documents(pages, profile=self.config.chunk_profile, embeddings=self.embeddings, config=self.config)
        document_hash = _document_hash(pages)
        if self.config.deduplicate_documents and _document_hash_exists(self.vector_store, document_hash):
            logger.info("Duplicate document skipped: filename=%s document_hash=%s", path.name, document_hash[:12])
            return {
                "filename": path.name,
                "file_type": path.suffix.lower().lstrip("."),
                "pages_loaded": len(pages),
                "chunks_indexed": 0,
                "duplicate_document_skipped": True,
                "document_hash": document_hash,
            }
        for chunk in chunks:
            chunk.metadata["document_hash"] = document_hash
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
            "duplicate_document_skipped": False,
            "document_hash": document_hash,
        }

    def has_documents(self) -> bool:
        return self.vector_store.has_documents()

    def document_state(self) -> dict:
        count = _document_count(self.vector_store)
        return {
            "indexed_document_count": count,
            "source_filenames": _source_files(self.vector_store),
            "active_source_filenames": _source_files(self.vector_store),
            "duplicate_source_groups": _duplicate_source_groups(self.vector_store),
            "persisted_local_store": count > 0,
            **self._store_metadata(),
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

        pipeline = RetrievalPipeline(
            vector_store=self.vector_store,
            embeddings=self.embeddings,
            reranker=self.reranker,
            config=self.config,
        )
        retrieval_result = pipeline.retrieve(query)
        retrieved = _dedupe_chunks(retrieval_result.chunks)
        analysis = analyze_rag_query(query)
        all_chunks = _all_chunks(self.vector_store)
        evidence_chunks, coverage_chunks, coverage_metadata = _build_evidence_context(
            query=query,
            retrieved=retrieved,
            all_chunks=all_chunks,
            analysis=analysis,
            config=self.config,
        )
        answer, guard_metadata = _build_guarded_answer(query, evidence_chunks, analysis.required_subtopics)
        diagnostics = self._retrieval_metadata(
            {**retrieval_result.diagnostics, **coverage_metadata, **guard_metadata},
            len(retrieved),
        )

        return {
            "answer": answer,
            "sources": _build_sources(retrieved),
            "used_agents": ["local_rag"],
            "latency_ms": _latency_ms(started_at),
            "retrieved_chunks": _serialize_chunks(retrieved),
            "evidence_chunks": _serialize_chunks(evidence_chunks),
            "coverage_chunks": _serialize_chunks(coverage_chunks),
            "document_state": document_state,
            "retrieval_metadata": diagnostics,
        }

    def _store_metadata(self) -> dict:
        metadata = getattr(self.vector_store, "metadata", None)
        if callable(metadata):
            return metadata()
        return {
            "embedding_model": self.config.embedding_model,
            "chunk_profile": self.config.chunk_profile,
            "collection_name": "",
        }

    def _retrieval_metadata(self, diagnostics: dict, final_chunk_count: int) -> dict:
        return {
            **self._store_metadata(),
            "retrieval_mode": self.config.retrieval_mode,
            "reranker_model": self.config.reranker_model,
            "reranker_used": diagnostics.get("reranker_used", False),
            "dense_top_k": self.config.dense_top_k,
            "bm25_top_k": self.config.bm25_top_k,
            "rerank_top_k": self.config.rerank_top_k,
            "final_top_k": self.config.final_top_k,
            "retrieved_candidate_count": diagnostics.get("retrieved_candidate_count", 0),
            "final_chunk_count": final_chunk_count,
            **diagnostics,
        }


def _build_answer(query: str, chunks: list[dict]) -> str:
    if not chunks:
        return f"No relevant local document chunks were found for: {query}"

    summary_sentences = _select_summary_sentences(query, chunks)
    if not summary_sentences:
        return "The uploaded documents were retrieved, but no concise extractive answer could be formed."

    context = " ".join(summary_sentences)

    return f"Based on the uploaded documents: {context}"


def _build_guarded_answer(query: str, chunks: list[dict], required_subtopics: list[str]) -> tuple[str, dict]:
    answer = _build_answer(query, chunks)
    false_unavailable_subtopics = _false_unavailable_subtopics(answer, chunks, required_subtopics)
    false_unavailable = bool(false_unavailable_subtopics)
    omitted = _answer_missing_subtopics(answer, chunks, required_subtopics)
    omitted = _dedupe([*omitted, *false_unavailable_subtopics])
    if not omitted:
        return answer, {
            "rag_coverage_guard_applied": False,
            "rag_omitted_subtopics": [],
            "rag_appended_subtopics": [],
            "false_unavailable_repaired": False,
            "false_unavailable_subtopics": [],
        }

    additions = []
    for subtopic in omitted:
        line = _subtopic_evidence_line(subtopic, chunks)
        if line:
            additions.append(f"- {line}")

    if not additions:
        return answer, {
            "rag_coverage_guard_applied": False,
            "rag_omitted_subtopics": [],
            "rag_appended_subtopics": [],
            "false_unavailable_repaired": False,
            "false_unavailable_subtopics": [],
        }

    guarded = answer.rstrip() + "\n\nAdditional retrieved evidence:\n" + "\n".join(additions)
    return guarded, {
        "rag_coverage_guard_applied": True,
        "rag_omitted_subtopics": omitted,
        "rag_appended_subtopics": omitted,
        "false_unavailable_repaired": false_unavailable,
        "false_unavailable_subtopics": false_unavailable_subtopics,
    }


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


def _answer_missing_subtopics(answer: str, chunks: list[dict], required_subtopics: list[str]) -> list[str]:
    if not required_subtopics:
        return []
    evidence_subtopics = covered_subtopics(chunks, required_subtopics)
    lowered_answer = answer.lower()
    missing = [
        subtopic
        for subtopic in evidence_subtopics
        if not _text_contains_subtopic(lowered_answer, subtopic)
    ]
    if "no other specifications" in lowered_answer:
        for subtopic in ("Dimensions", "Propulsion", "Crew Capacity"):
            if subtopic in evidence_subtopics and subtopic not in missing:
                missing.append(subtopic)
    for subtopic in ("Phase II", "Phase III"):
        if f"{subtopic.lower()} unavailable" in lowered_answer and subtopic in evidence_subtopics and subtopic not in missing:
            missing.append(subtopic)
    return missing


def _false_unavailable_subtopics(answer: str, chunks: list[dict], required_subtopics: list[str]) -> list[str]:
    lowered = answer.lower()
    unavailable_phrases = {
        "unavailable",
        "not provided",
        "not explicitly described",
        "no information",
        "no evidence",
        "no other specifications",
    }
    if not any(phrase in lowered for phrase in unavailable_phrases):
        return []
    evidence_subtopics = covered_subtopics(chunks, required_subtopics)
    false_missing = []
    for subtopic in evidence_subtopics:
        if _subtopic_has_unavailable_claim(lowered, subtopic, unavailable_phrases):
            false_missing.append(subtopic)
    if false_missing:
        return false_missing
    return evidence_subtopics


def _subtopic_has_unavailable_claim(lowered_answer: str, subtopic: str, unavailable_phrases: set[str]) -> bool:
    for sentence in _split_sentences(lowered_answer):
        if _text_contains_subtopic(sentence, subtopic) and any(phrase in sentence for phrase in unavailable_phrases):
            return True
    return False


def _subtopic_evidence_line(subtopic: str, chunks: list[dict]) -> str | None:
    for chunk in chunks:
        text = chunk.get("text", "")
        if not _text_contains_subtopic(text, subtopic):
            continue
        fact = _phase_evidence_line(text, subtopic) if subtopic.lower().startswith("phase ") else None
        fact = fact or _sentence_for_subtopic(text, subtopic) or _summarize_text(text)
        return f"{subtopic}: {fact} ({_chunk_source_label(chunk)})"
    return None


def _phase_evidence_line(text: str, subtopic: str) -> str | None:
    sentences = _split_sentences(text)
    matches = [sentence for sentence in sentences if _text_contains_subtopic(sentence, subtopic)]
    if not matches:
        return None
    first_position = min(_sentence_position(text, sentence) for sentence in matches)
    ordered = [
        sentence
        for sentence in sentences
        if _sentence_position(text, sentence) >= first_position
    ]
    return " ".join(ordered[:3]).strip()


def _sentence_for_subtopic(text: str, subtopic: str) -> str | None:
    label_match = re.search(rf"({re.escape(subtopic)}\s*:[^\n.]+)", text, flags=re.IGNORECASE)
    if label_match:
        return label_match.group(1).strip()
    for sentence in _split_sentences(text):
        if _text_contains_subtopic(sentence, subtopic):
            return sentence
    return None


def _chunk_source_label(chunk: dict) -> str:
    metadata = chunk.get("metadata", {})
    source = str(metadata.get("source_file", "unknown"))
    if metadata.get("section_title"):
        source = f"{source} / {metadata['section_title']}"
    return f"{source} chunk {metadata.get('chunk_index', '?')}"


def _summarize_text(text: str) -> str:
    sentences = _split_sentences(text)
    if sentences:
        return " ".join(sentences[:2])
    return text[:240].strip()


def _text_contains_subtopic(text: str, subtopic: str) -> bool:
    lowered = text.lower()
    normalized = subtopic.lower()
    phase_match = re.fullmatch(r"phase\s+(i{1,3})", normalized)
    if phase_match:
        roman = phase_match.group(1)
        return re.search(rf"\bphase\s+{re.escape(roman)}\b(?!i)", lowered) is not None
    if normalized in lowered:
        return True
    aliases = {
        "hull composition": ["hull", "composition"],
        "crew capacity": ["crew", "capacity"],
        "power generation": ["power", "generation"],
        "moon pool": ["moon", "pool"],
    }
    terms = aliases.get(normalized)
    return bool(terms and all(term in lowered for term in terms))


def _dedupe(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            deduped.append(value)
    return deduped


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
            "dense_score": chunk.get("dense_score"),
            "bm25_score": chunk.get("bm25_score"),
            "fusion_score": chunk.get("fusion_score"),
            "rerank_score": chunk.get("rerank_score"),
            "final_rank": chunk.get("final_rank"),
            "retrieval_sources": chunk.get("retrieval_sources", []),
            "evidence_selection_reason": chunk.get("evidence_selection_reason"),
            "coverage_subtopic": chunk.get("coverage_subtopic"),
            "coverage_score": chunk.get("coverage_score"),
        }
        for chunk in chunks
    ]


def _build_evidence_context(
    query: str,
    retrieved: list[dict],
    all_chunks: list[dict],
    analysis,
    config: RAGConfig,
) -> tuple[list[dict], list[dict], dict]:
    top_chunks = [_with_selection_reason(chunk, "top_ranked") for chunk in retrieved]
    evidence = list(top_chunks)
    coverage_chunks: list[dict] = []
    coverage_retrieval_used = False

    missing = missing_subtopics(evidence, analysis.required_subtopics)
    if missing and all_chunks and config.coverage_retrieval_enabled:
        coverage_retrieval_used = True
        coverage_chunks = _targeted_subtopic_chunks(missing, all_chunks, analysis, config)
        evidence.extend(coverage_chunks)

    expanded_ids: list[str] = []
    section_context_used = False
    if all_chunks and (config.expand_neighbor_chunks or config.use_section_context):
        expanded, expanded_ids, section_context_used = _expand_context(evidence, all_chunks, config)
        evidence.extend(expanded)

    evidence = _dedupe_chunks(evidence)
    evidence = _select_evidence_chunks(evidence, analysis.required_subtopics, config)
    evidence = _limit_context(evidence, config.max_context_chars)
    covered = covered_subtopics(evidence, analysis.required_subtopics)
    missing_after = [subtopic for subtopic in analysis.required_subtopics if subtopic not in covered]
    return evidence, coverage_chunks, {
        "required_subtopics": analysis.required_subtopics,
        "subtopic_query_terms": _flatten_query_terms(analysis.subtopic_query_terms),
        "subtopic_detection_reason": analysis.subtopic_detection_reason,
        "covered_subtopics": covered,
        "missing_subtopics": missing_after,
        "missing_subtopics_after_coverage": missing_after,
        "coverage_retrieval_used": coverage_retrieval_used,
        "expanded_context_used": bool(expanded_ids),
        "expanded_chunk_ids": expanded_ids,
        "section_context_used": section_context_used,
        "section_context_chunk_ids": expanded_ids,
        "evidence_context_char_count": sum(len(chunk.get("text", "")) for chunk in evidence),
        "evidence_chunk_count": len(evidence),
        "coverage_chunk_count": len(coverage_chunks),
        "max_evidence_chunks": config.max_evidence_chunks,
        "dynamic_top_k_used": config.dynamic_top_k and len(evidence) > config.final_top_k,
    }


def _targeted_subtopic_chunks(subtopics: list[str], all_chunks: list[dict], analysis, config: RAGConfig) -> list[dict]:
    targeted: list[dict] = []
    for subtopic in subtopics:
        matches = _rank_subtopic_matches(subtopic, all_chunks, analysis)
        for match in matches[: max(1, config.coverage_top_k_per_subtopic)]:
            if float(match.get("coverage_score", 0.0)) < config.coverage_min_score:
                continue
            chunk = _with_selection_reason(match, "coverage_subtopic")
            chunk.setdefault("retrieval_sources", [])
            if "coverage" not in chunk["retrieval_sources"]:
                chunk["retrieval_sources"].append("coverage")
            targeted.append(chunk)
    return targeted


def _expand_context(evidence: list[dict], all_chunks: list[dict], config: RAGConfig) -> tuple[list[dict], list[str], bool]:
    expanded: list[dict] = []
    expanded_ids: list[str] = []
    by_source = {}
    for chunk in all_chunks:
        metadata = chunk.get("metadata", {})
        by_source.setdefault(metadata.get("source_file"), []).append(chunk)
    for chunks in by_source.values():
        chunks.sort(key=lambda item: int(item.get("metadata", {}).get("chunk_index", 0)))

    section_context_used = False
    for chunk in evidence:
        metadata = chunk.get("metadata", {})
        source_chunks = by_source.get(metadata.get("source_file"), [])
        chunk_index = metadata.get("chunk_index")
        section_id = metadata.get("section_id")
        if config.use_section_context and config.coverage_include_same_section and section_id:
            for candidate in source_chunks:
                if candidate.get("metadata", {}).get("section_id") == section_id:
                    _append_expanded(candidate, expanded, expanded_ids, "same_section")
                    section_context_used = True
        if config.expand_neighbor_chunks and config.coverage_include_neighbors and isinstance(chunk_index, int):
            for candidate in source_chunks:
                candidate_index = candidate.get("metadata", {}).get("chunk_index")
                if isinstance(candidate_index, int) and abs(candidate_index - chunk_index) <= config.coverage_neighbor_window:
                    _append_expanded(candidate, expanded, expanded_ids, "neighbor")
    return expanded, expanded_ids, section_context_used


def _append_expanded(candidate: dict, expanded: list[dict], expanded_ids: list[str], reason: str) -> None:
    chunk_id = str(candidate.get("metadata", {}).get("chunk_id", ""))
    if chunk_id and chunk_id in expanded_ids:
        return
    item = _with_selection_reason(candidate, reason)
    item.setdefault("retrieval_sources", [])
    if "expanded_context" not in item["retrieval_sources"]:
        item["retrieval_sources"].append("expanded_context")
    expanded.append(item)
    if chunk_id:
        expanded_ids.append(chunk_id)


def _rank_subtopic_matches(subtopic: str, all_chunks: list[dict], analysis) -> list[dict]:
    query_terms = analysis.subtopic_query_terms.get(subtopic, [subtopic])
    focus_terms = [term.lower() for term in analysis.focus_terms]
    ranked = []
    for chunk in all_chunks:
        text = chunk.get("text", "")
        metadata = chunk.get("metadata", {})
        haystack = f"{metadata.get('section_title', '')} {text}".lower()
        direct = _text_contains_subtopic(haystack, subtopic)
        query_score = max((_term_overlap_score(query, haystack) for query in query_terms), default=0.0)
        focus_score = 0.2 if any(term in haystack for term in focus_terms) else 0.0
        score = (1.0 if direct else 0.0) + query_score + focus_score
        if score <= 0:
            continue
        item = dict(chunk)
        item["coverage_score"] = score
        item["coverage_subtopic"] = subtopic
        ranked.append(item)
    return sorted(ranked, key=lambda item: item.get("coverage_score", 0.0), reverse=True)


def _term_overlap_score(query: str, text: str) -> float:
    terms = {term for term in re.findall(r"[a-zA-Z0-9]+", query.lower()) if len(term) > 1}
    if not terms:
        return 0.0
    overlap = sum(1 for term in terms if term in text)
    return overlap / len(terms)


def _select_evidence_chunks(chunks: list[dict], required_subtopics: list[str], config: RAGConfig) -> list[dict]:
    if not config.dynamic_top_k:
        return chunks[: config.final_top_k]
    selected: list[dict] = []
    for subtopic in required_subtopics:
        matches = [chunk for chunk in chunks if _text_contains_subtopic(chunk.get("text", ""), subtopic)]
        for match in matches[: max(1, config.min_chunks_per_required_subtopic)]:
            _append_unique(selected, match)
    for reason in ("coverage_subtopic", "top_ranked", "same_section", "neighbor"):
        for chunk in chunks:
            if chunk.get("evidence_selection_reason") == reason:
                _append_unique(selected, chunk)
            if len(selected) >= config.max_evidence_chunks:
                return selected
    for chunk in chunks:
        _append_unique(selected, chunk)
        if len(selected) >= config.max_evidence_chunks:
            break
    return selected


def _append_unique(chunks: list[dict], chunk: dict) -> None:
    chunk_id = str(chunk.get("metadata", {}).get("chunk_id", ""))
    if chunk_id and any(str(existing.get("metadata", {}).get("chunk_id", "")) == chunk_id for existing in chunks):
        return
    if not chunk_id and any(existing.get("text") == chunk.get("text") for existing in chunks):
        return
    chunks.append(chunk)


def _with_selection_reason(chunk: dict, reason: str) -> dict:
    item = dict(chunk)
    item["evidence_selection_reason"] = item.get("evidence_selection_reason") or reason
    return item


def _flatten_query_terms(values: dict[str, list[str]]) -> list[str]:
    flattened: list[str] = []
    for subtopic, terms in values.items():
        flattened.extend([f"{subtopic}: {term}" for term in terms])
    return flattened


def _limit_context(chunks: list[dict], max_chars: int) -> list[dict]:
    limited = []
    total = 0
    for chunk in chunks:
        text_len = len(chunk.get("text", ""))
        if limited and total + text_len > max_chars:
            continue
        limited.append(chunk)
        total += text_len
    return limited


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


def _all_chunks(vector_store) -> list[dict]:
    all_chunks = getattr(vector_store, "all_chunks", None)
    if callable(all_chunks):
        return all_chunks()
    records = getattr(vector_store, "records", None)
    if isinstance(records, list):
        return [
            {"text": record.get("text", ""), "metadata": record.get("metadata", {})}
            for record in records
        ]
    return []


def _document_hash(pages) -> str:
    text = "\n".join(page.text for page in pages)
    normalized = _normalize_text(text)
    return sha256(normalized.encode("utf-8")).hexdigest()


def _document_hash_exists(vector_store, document_hash: str) -> bool:
    return any(
        chunk.get("metadata", {}).get("document_hash") == document_hash
        for chunk in _all_chunks(vector_store)
    )


def _duplicate_source_groups(vector_store) -> list[str]:
    groups: dict[str, set[str]] = {}
    basename_groups: dict[str, set[str]] = {}
    for chunk in _all_chunks(vector_store):
        metadata = chunk.get("metadata", {})
        source = metadata.get("source_file")
        if not source:
            continue
        document_hash = metadata.get("document_hash")
        if document_hash:
            groups.setdefault(str(document_hash), set()).add(str(source))
        base = re.sub(r"-[0-9a-f]{8}(?=\.)", "", str(source), flags=re.IGNORECASE)
        basename_groups.setdefault(base, set()).add(str(source))
    duplicates = []
    for sources in [*groups.values(), *basename_groups.values()]:
        if len(sources) > 1:
            label = ", ".join(sorted(sources))
            if label not in duplicates:
                duplicates.append(label)
    return duplicates
