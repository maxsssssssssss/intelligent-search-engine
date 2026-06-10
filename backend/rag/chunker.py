from dataclasses import dataclass
import re

from backend.rag.document_loader import DocumentPage


DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP = 50


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    metadata: dict[str, int | str]


def chunk_documents(
    pages: list[DocumentPage],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[DocumentChunk]:
    chunks_with_page: list[tuple[str, DocumentPage]] = []

    for page in pages:
        for chunk_text in chunk_text_sentence_aware(page.text, chunk_size, overlap):
            chunks_with_page.append((chunk_text, page))

    total_chunks = len(chunks_with_page)
    chunks: list[DocumentChunk] = []
    for chunk_index, (text, page) in enumerate(chunks_with_page):
        metadata: dict[str, int | str] = {
            "source_file": page.source_file,
            "file_type": page.file_type,
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
        }
        if page.page_number is not None:
            metadata["page_number"] = page.page_number

        chunks.append(DocumentChunk(text=text, metadata=metadata))

    return chunks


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
