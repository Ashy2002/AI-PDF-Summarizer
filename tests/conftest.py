import pytest
from fpdf import FPDF


class FakeLLM:
    """Stands in for the real model: records every call and returns canned replies."""

    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls = []

    def complete(self, system, user, *, json_mode=False, max_tokens=800):
        self.calls.append({"system": system, "user": user, "json_mode": json_mode})
        return self.replies.pop(0) if self.replies else f"summary #{len(self.calls)}"


@pytest.fixture
def fake_llm():
    return FakeLLM()


def make_pdf(pages: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        pdf.multi_cell(0, 6, text)
    return bytes(pdf.output())


@pytest.fixture
def sample_pdf(tmp_path):
    path = tmp_path / "sample.pdf"
    path.write_bytes(make_pdf(["Yash Patel. Python developer.", "Skills: FastAPI, SQL, Docker."]))
    return path
