from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile


UPLOAD_DIR = Path("data/uploads")
SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".markdown"}


@dataclass(frozen=True)
class DocumentPage:
    text: str
    source_file: str
    file_type: str
    page_number: int | None = None


def _safe_filename(filename: str) -> str:
    path_name = Path(filename).name
    if not path_name:
        return f"upload-{uuid4().hex}"
    return path_name


async def save_upload_file(upload_file: UploadFile, upload_dir: Path = UPLOAD_DIR) -> Path:
    upload_dir.mkdir(parents=True, exist_ok=True)
    filename = _safe_filename(upload_file.filename or "")
    destination = upload_dir / filename

    if destination.exists():
        destination = upload_dir / f"{destination.stem}-{uuid4().hex[:8]}{destination.suffix}"

    contents = await upload_file.read()
    destination.write_bytes(contents)
    return destination


def load_document(path: Path) -> list[DocumentPage]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise ValueError(f"Unsupported file type '{suffix}'. Supported types: {supported}")

    if suffix == ".pdf":
        return _load_pdf(path)

    return _load_text_file(path, suffix.lstrip("."))


def _load_text_file(path: Path, file_type: str) -> list[DocumentPage]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1")

    return [
        DocumentPage(
            text=text,
            source_file=path.name,
            file_type=file_type,
            page_number=None,
        )
    ]


def _load_pdf(path: Path) -> list[DocumentPage]:
    try:
        from PyPDF2 import PdfReader
    except ImportError as exc:
        raise RuntimeError("PyPDF2 is required to load PDF files.") from exc

    reader = PdfReader(str(path))
    pages: list[DocumentPage] = []
    for page_index, page in enumerate(reader.pages, start=1):
        pages.append(
            DocumentPage(
                text=page.extract_text() or "",
                source_file=path.name,
                file_type="pdf",
                page_number=page_index,
            )
        )

    return pages
