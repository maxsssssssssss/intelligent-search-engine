from dataclasses import dataclass
from hashlib import sha1
import re

from backend.rag.config import DEFAULT_CHUNK_PROFILE, RAGConfig, chunk_profile_settings, normalize_chunk_profile
from backend.rag.document_loader import DocumentPage
from backend.rag.semantic_chunker import semantic_chunk_page
from backend.rag.text_normalizer import normalize_document_text, split_text_sections


DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP = 50


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    metadata: dict[str, int | str | float | bool]


def chunk_documents(
    pages: list[DocumentPage],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    profile: str | None = None,
    embeddings=None,
    config: RAGConfig | None = None,
) -> list[DocumentChunk]:
    chunk_profile = normalize_chunk_profile(profile or (config.chunk_profile if config else DEFAULT_CHUNK_PROFILE))
    semantic_config = config or RAGConfig(chunk_profile=chunk_profile)
    if profile:
        chunk_size, overlap = chunk_profile_settings(chunk_profile)
    chunks_with_page: list[tuple[str, DocumentPage, dict[str, int | str | float | bool]]] = []

    for page in pages:
        normalized_page = DocumentPage(
            text=normalize_document_text(page.text),
            source_file=page.source_file,
            file_type=page.file_type,
            page_number=page.page_number,
        )
        if chunk_profile == "semantic_similarity":
            chunks_with_page.extend(_semantic_chunks(normalized_page, semantic_config, embeddings))
        elif chunk_profile == "markdown_heading" and normalized_page.file_type.lower() in {"md", "markdown"}:
            chunks_with_page.extend(_markdown_heading_chunks(normalized_page, chunk_size, overlap, chunk_profile))
        elif chunk_profile == "parent_child":
            chunks_with_page.extend(_parent_child_chunks(normalized_page, chunk_size, overlap, chunk_profile))
        else:
            for chunk_text in chunk_text_sentence_aware(normalized_page.text, chunk_size, overlap):
                chunks_with_page.append((chunk_text, normalized_page, {}))

    total_chunks = len(chunks_with_page)
    chunks: list[DocumentChunk] = []
    for chunk_index, (text, page, extra_metadata) in enumerate(chunks_with_page):
        chunk_id = _chunk_id(page, text, chunk_index, chunk_profile)
        metadata: dict[str, int | str] = {
            "chunk_id": chunk_id,
            "source_file": page.source_file,
            "file_type": page.file_type,
            "chunk_strategy": chunk_profile,
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
            **extra_metadata,
        }
        metadata.setdefault("parent_id", chunk_id)
        if page.page_number is not None:
            metadata["page_number"] = page.page_number

        chunks.append(DocumentChunk(text=text, metadata=metadata))

    return chunks


def _markdown_heading_chunks(
    page: DocumentPage,
    chunk_size: int,
    overlap: int,
    chunk_profile: str,
) -> list[tuple[str, DocumentPage, dict[str, str]]]:
    sections = _split_markdown_sections(page.text)
    chunks: list[tuple[str, DocumentPage, dict[str, str]]] = []
    for heading, body in sections:
        section_text = f"{heading}\n{body}".strip() if heading else body
        for chunk_text in chunk_text_sentence_aware(section_text, chunk_size, overlap):
            metadata = {"heading": heading, "chunk_strategy": chunk_profile} if heading else {"chunk_strategy": chunk_profile}
            chunks.append((chunk_text, page, metadata))
    return chunks


def _parent_child_chunks(
    page: DocumentPage,
    chunk_size: int,
    overlap: int,
    chunk_profile: str,
) -> list[tuple[str, DocumentPage, dict[str, str]]]:
    parent_size = 800
    parent_overlap = 100
    chunks: list[tuple[str, DocumentPage, dict[str, str]]] = []
    for parent_index, parent_text in enumerate(chunk_text_sentence_aware(page.text, parent_size, parent_overlap)):
        parent_id = _parent_id(page, parent_text, parent_index, chunk_profile)
        for child_text in chunk_text_sentence_aware(parent_text, chunk_size, overlap):
            chunks.append(
                (
                    child_text,
                    page,
                    {
                        "parent_id": parent_id,
                        "parent_text": parent_text,
                        "chunk_strategy": chunk_profile,
                    },
                )
            )
    return chunks


def _semantic_chunks(
    page: DocumentPage,
    config: RAGConfig,
    embeddings,
) -> list[tuple[str, DocumentPage, dict[str, int | str | float | bool]]]:
    chunks: list[tuple[str, DocumentPage, dict[str, int | str | float | bool]]] = []
    sections = (
        _split_markdown_sections(page.text)
        if page.file_type.lower() in {"md", "markdown"}
        else [(title or "", body) for title, body, _index in split_text_sections(page.text)]
    )
    for section_index, (heading, body) in enumerate(sections):
        section_page = DocumentPage(
            text=f"{heading}\n{body}".strip() if heading else body,
            source_file=page.source_file,
            file_type=page.file_type,
            page_number=page.page_number,
        )
        section_id = _section_id(page, heading or "document", section_index)
        for chunk in semantic_chunk_page(section_page, config=config, embeddings=embeddings, heading=heading or None):
            metadata = {
                **chunk.metadata,
                "section_title": heading or "",
                "section_id": section_id,
                "section_index": section_index,
            }
            metadata["parent_id"] = section_id
            chunks.append((chunk.text, page, metadata))
    return chunks


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = []
    current_heading = ""
    current_lines: list[str] = []

    for line in text.splitlines():
        heading_match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if heading_match:
            if current_lines or current_heading:
                sections.append((current_heading, current_lines))
            current_heading = heading_match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines or current_heading:
        sections.append((current_heading, current_lines))

    return [(heading, "\n".join(lines).strip()) for heading, lines in sections if heading or "\n".join(lines).strip()]


def chunk_text_sentence_aware(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    sentences = _split_sentences(cleaned)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(_split_long_text(sentence, chunk_size, overlap))
            continue

        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            current = _with_overlap(chunks[-1], overlap, sentence) if chunks else sentence

    if current:
        chunks.append(current.strip())

    return chunks


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def _split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)

    while start < len(text):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks


def _with_overlap(previous: str, overlap: int, sentence: str) -> str:
    if overlap <= 0:
        return sentence

    prefix = previous[-overlap:].strip()
    return f"{prefix} {sentence}".strip()


def _chunk_id(page: DocumentPage, text: str, chunk_index: int, profile: str) -> str:
    digest = sha1(f"{page.source_file}:{profile}:{chunk_index}:{text}".encode("utf-8")).hexdigest()[:16]
    return f"{page.source_file}:{profile}:{chunk_index}:{digest}"


def _parent_id(page: DocumentPage, text: str, parent_index: int, profile: str) -> str:
    digest = sha1(f"{page.source_file}:{profile}:parent:{parent_index}:{text}".encode("utf-8")).hexdigest()[:16]
    return f"{page.source_file}:{profile}:parent:{parent_index}:{digest}"


def _section_id(page: DocumentPage, title: str, section_index: int) -> str:
    digest = sha1(f"{page.source_file}:section:{section_index}:{title}".encode("utf-8")).hexdigest()[:12]
    return f"{page.source_file}:section:{section_index}:{digest}"
