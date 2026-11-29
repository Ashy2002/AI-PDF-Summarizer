"""The AI features: summarize, analyze a resume, and match a resume to a job."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pdf_summarizer.chunking import chunk_words
from pdf_summarizer.llm import LLM, parse_json

STYLES = {
    "paragraph": "Write a clear, flowing paragraph summary.",
    "bullets": "Write the summary as concise bullet points (one idea per bullet, starting with '- ').",
    "tldr": "Write a one or two sentence TL;DR.",
}


class Summarizer:
    def __init__(self, llm: LLM, chunk_words_limit: int = 1500):
        self.llm = llm
        self.chunk_words_limit = chunk_words_limit

    # ---------- Summaries (map-reduce) ----------

    def summarize(
        self,
        text: str,
        max_words: int = 200,
        style: str = "paragraph",
        on_progress: Callable[[int, int], None] | None = None,
    ) -> str:
        """Summarize text of any length.

        Short text is summarized in one call. Long text is split into chunks,
        each chunk is summarized ("map"), then the partial summaries are
        combined into one final summary ("reduce").
        """
        if style not in STYLES:
            raise ValueError(f"style must be one of {sorted(STYLES)}")
        if not text.strip():
            raise ValueError("Nothing to summarize: the text is empty.")

        chunks = chunk_words(text, self.chunk_words_limit)
        if len(chunks) == 1:
            return self._summarize_once(chunks[0], max_words, style)

        partials = []
        for i, chunk in enumerate(chunks, 1):
            partials.append(
                self.llm.complete(
                    "You summarize one section of a longer document. Keep key facts, names and numbers.",
                    f"Section {i} of {len(chunks)}:\n\n{chunk}",
                    max_tokens=400,
                )
            )
            if on_progress:
                on_progress(i, len(chunks) + 1)

        combined = "\n\n".join(f"[Section {i}] {p}" for i, p in enumerate(partials, 1))
        result = self._summarize_once(combined, max_words, style, combining=True)
        if on_progress:
            on_progress(len(chunks) + 1, len(chunks) + 1)
        return result

    def _summarize_once(self, text: str, max_words: int, style: str, combining: bool = False) -> str:
        what = "these section summaries of one document" if combining else "the following document"
        system = (
            f"You are an expert summarizer. Summarize {what} in at most {max_words} words. "
            f"Focus on the main ideas and key details. {STYLES[style]}"
        )
        return self.llm.complete(system, text, max_tokens=max(200, max_words * 2))

    # ---------- Resume analysis ----------

    def analyze_resume(self, resume_text: str) -> dict[str, Any]:
        """Extract structured data from a resume."""
        system = (
            "You extract information from resumes. Reply with ONLY a JSON object with keys: "
            '"name" (string), "headline" (one-line professional summary), '
            '"skills" (object with keys "languages", "frameworks", "tools", "other": each a list of strings), '
            '"experience" (list of {"title","company","dates","highlights": list of strings}), '
            '"education" (list of {"degree","school","year"}), '
            '"strengths" (list of 3 strings), "improvements" (list of 3 concrete suggestions to improve the resume). '
            "Use only information in the resume; use empty strings or lists when something is missing."
        )
        data = parse_json(self.llm.complete(system, resume_text[:20000], json_mode=True, max_tokens=1500))
        data.setdefault("skills", {})
        return data

    def match_job(self, resume_text: str, job_description: str) -> dict[str, Any]:
        """Score how well a resume fits a job description and explain the gaps."""
        system = (
            "You are a fair technical recruiter. Compare the resume with the job description. "
            "Reply with ONLY a JSON object with keys: "
            '"score" (integer 0-100 for fit), "verdict" (one sentence), '
            '"matching_skills" (list), "missing_skills" (list of requirements the resume does not show), '
            '"suggestions" (list of specific, honest ways to tailor the resume; never suggest claiming skills '
            "the candidate does not have)."
        )
        user = f"RESUME:\n{resume_text[:15000]}\n\nJOB DESCRIPTION:\n{job_description[:8000]}"
        data = parse_json(self.llm.complete(system, user, json_mode=True, max_tokens=1000))
        try:
            data["score"] = max(0, min(100, int(data.get("score", 0))))
        except (TypeError, ValueError):
            data["score"] = 0
        for key in ("matching_skills", "missing_skills", "suggestions"):
            data.setdefault(key, [])
        return data
