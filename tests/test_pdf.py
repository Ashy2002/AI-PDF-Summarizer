import pytest

from pdf_summarizer.pdf import PDFError, extract_pages, extract_text
from tests.conftest import make_pdf


def test_extract_from_path(sample_pdf):
    pages = extract_pages(sample_pdf)
    assert len(pages) == 2
    assert "Python developer" in pages[0]
    assert "FastAPI" in extract_text(sample_pdf)


def test_extract_from_bytes():
    assert "hello" in extract_text(make_pdf(["hello world"]))


def test_not_a_pdf():
    with pytest.raises(PDFError):
        extract_pages(b"definitely not a pdf")


def test_pdf_without_text():
    with pytest.raises(PDFError, match="scanned"):
        extract_pages(make_pdf([""]))
