from pathlib import Path

from PyPDF2 import PdfWriter

from backend.rag.document_loader import load_document


def test_load_text_document_preserves_metadata(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("Alpha beta gamma.", encoding="utf-8")

    pages = load_document(path)

    assert len(pages) == 1
    assert pages[0].text == "Alpha beta gamma."
    assert pages[0].source_file == "notes.txt"
    assert pages[0].file_type == "txt"
    assert pages[0].page_number is None


def test_load_markdown_document(tmp_path: Path) -> None:
    path = tmp_path / "guide.md"
    path.write_text("# Guide\n\nMarkdown content.", encoding="utf-8")

    pages = load_document(path)

    assert len(pages) == 1
    assert "Markdown content." in pages[0].text
    assert pages[0].file_type == "md"


def test_load_text_document_strips_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "windows-notes.txt"
    path.write_bytes(b"\xef\xbb\xbfWindows text content.")

    pages = load_document(path)

    assert pages[0].text == "Windows text content."


def test_load_pdf_document_preserves_page_metadata(tmp_path: Path) -> None:
    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with path.open("wb") as file:
        writer.write(file)

    pages = load_document(path)

    assert len(pages) == 1
    assert pages[0].source_file == "blank.pdf"
    assert pages[0].file_type == "pdf"
    assert pages[0].page_number == 1
