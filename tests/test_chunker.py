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
    assert chunks[0].metadata["chunk_id"]
    assert chunks[0].metadata["parent_id"]
    assert chunks[0].metadata["chunk_strategy"] == "sentence_500_50"
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["total_chunks"] == 1
    assert chunks[0].metadata["page_number"] == 3


def test_markdown_heading_chunking_preserves_heading_metadata() -> None:
    pages = [
        DocumentPage(
            text="# Overview\nThe Local RAG pipeline retrieves evidence.\n\n## Router\nThe router selects agents.",
            source_file="notes.md",
            file_type="md",
        )
    ]

    chunks = chunk_documents(pages, profile="markdown_heading")

    headings = {chunk.metadata.get("heading") for chunk in chunks}
    assert "Overview" in headings
    assert "Router" in headings
    assert all(chunk.metadata["chunk_strategy"] == "markdown_heading" for chunk in chunks)


def test_parent_child_chunks_preserve_parent_id_and_parent_text() -> None:
    pages = [
        DocumentPage(
            text="First parent sentence. Second child sentence. Third child sentence.",
            source_file="notes.txt",
            file_type="txt",
        )
    ]

    chunks = chunk_documents(pages, profile="parent_child")

    assert chunks
    assert all(chunk.metadata["chunk_strategy"] == "parent_child" for chunk in chunks)
    assert all(chunk.metadata["parent_id"] for chunk in chunks)
    assert all(chunk.metadata["parent_text"] for chunk in chunks)
