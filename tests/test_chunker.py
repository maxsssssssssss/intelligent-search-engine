from backend.rag.chunker import chunk_documents, chunk_text_sentence_aware
from backend.rag.document_loader import DocumentPage


def test_sentence_aware_chunking_prefers_sentence_boundaries() -> None:
    text = "First sentence. Second sentence. Third sentence."

    chunks = chunk_text_sentence_aware(text, chunk_size=32, overlap=5)

    assert chunks == ["First sentence. Second sentence.", "ence. Third sentence."]


def test_chunk_documents_adds_required_metadata() -> None:
    pages = [
        DocumentPage(
            text="One sentence. Two sentence.",
            source_file="notes.txt",
            file_type="txt",
            page_number=3,
        )
    ]

    chunks = chunk_documents(pages, chunk_size=100, overlap=10)

    assert len(chunks) == 1
    assert chunks[0].metadata["source_file"] == "notes.txt"
    assert chunks[0].metadata["file_type"] == "txt"
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["total_chunks"] == 1
    assert chunks[0].metadata["page_number"] == 3
