"""PDF text extraction with pypdf (the maintained successor of PyPDF2)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFError(Exception):
    pass


def extract_pages(source: str | Path | bytes | BinaryIO) -> list[str]:
    """Return the text of each page. Accepts a path, raw bytes, or an open file (e.g. a web upload)."""
    if isinstance(source, bytes):
        source = BytesIO(source)
    try:
        reader = PdfReader(source)
        if reader.is_encrypted:
            # Many "protected" PDFs open with an empty password.
            if not reader.decrypt(""):
                raise PDFError("This PDF is password-protected.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except (PdfReadError, OSError) as e:
        raise PDFError(f"Could not read PDF: {e}") from e

    if not any(pages):
        raise PDFError("No text found. The PDF may be a scanned image (it would need OCR).")
    return pages


def extract_text(source: str | Path | bytes | BinaryIO) -> str:
    return "\n\n".join(p for p in extract_pages(source) if p)
