import json

import pytest

from pdf_summarizer.core import Summarizer
from tests.conftest import FakeLLM


def test_short_text_single_call(fake_llm):
    out = Summarizer(fake_llm).summarize("short text", max_words=50, style="bullets")
    assert out == "summary #1"
    assert len(fake_llm.calls) == 1
    assert "50 words" in fake_llm.calls[0]["system"]
    assert "bullet" in fake_llm.calls[0]["system"]


def test_long_text_map_reduce(fake_llm):
    text = " ".join(["word"] * 3500)
    progress = []
    out = Summarizer(fake_llm, chunk_words_limit=1500).summarize(text, on_progress=lambda i, n: progress.append(i))
    # 3 chunk summaries + 1 combining call
    assert len(fake_llm.calls) == 4
    assert "summary #1" in fake_llm.calls[-1]["user"]
    assert out == "summary #4"
    assert progress == [1, 2, 3, 4]


def test_rejects_bad_input(fake_llm):
    with pytest.raises(ValueError):
        Summarizer(fake_llm).summarize("   ")
    with pytest.raises(ValueError):
        Summarizer(fake_llm).summarize("text", style="poem")


def test_analyze_resume_parses_fenced_json():
    reply = '```json\n{"name": "Yash", "skills": {"languages": ["Python"]}}\n```'
    data = Summarizer(FakeLLM([reply])).analyze_resume("resume text")
    assert data["name"] == "Yash"
    assert data["skills"]["languages"] == ["Python"]


def test_match_job_clamps_score_and_fills_defaults():
    llm = FakeLLM([json.dumps({"score": 140, "verdict": "Strong"})])
    data = Summarizer(llm).match_job("resume", "job")
    assert data["score"] == 100
    assert data["missing_skills"] == [] and data["suggestions"] == []
    assert llm.calls[0]["json_mode"] is True
    assert "RESUME:" in llm.calls[0]["user"] and "JOB DESCRIPTION:" in llm.calls[0]["user"]


def test_non_json_reply_raises():
    with pytest.raises(ValueError):
        Summarizer(FakeLLM(["sorry, no"])).analyze_resume("resume")
