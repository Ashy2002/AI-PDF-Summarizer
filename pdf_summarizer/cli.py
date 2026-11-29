"""Command-line interface.

python -m pdf_summarizer summarize report.pdf --style bullets -l 150
python -m pdf_summarizer resume my_resume.pdf
python -m pdf_summarizer match my_resume.pdf job.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pdf_summarizer.core import STYLES, Summarizer
from pdf_summarizer.llm import ChatLLM, LLMConfig
from pdf_summarizer.pdf import PDFError, extract_text


def read_document(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return extract_text(p) if p.suffix.lower() == ".pdf" else p.read_text(encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pdf_summarizer", description="AI PDF summarizer and resume tools")
    parser.add_argument("--provider", choices=["openai", "ollama"], help="LLM provider (default: LLM_PROVIDER)")
    parser.add_argument("--model", help="Model name (default: LLM_MODEL or provider default)")
    parser.add_argument("-o", "--output", help="Also save the result to this file")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("summarize", help="Summarize a PDF")
    s.add_argument("pdf_path")
    s.add_argument("-l", "--max-words", type=int, default=200)
    s.add_argument("-s", "--style", choices=sorted(STYLES), default="paragraph")
    s.add_argument("-c", "--chunk-words", type=int, default=1500)

    r = sub.add_parser("resume", help="Extract skills, experience and suggestions from a resume PDF")
    r.add_argument("pdf_path")

    m = sub.add_parser("match", help="Score a resume against a job description (.txt or .pdf)")
    m.add_argument("pdf_path")
    m.add_argument("job_path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        llm = ChatLLM(LLMConfig.from_env(provider=args.provider, model=args.model))
        summarizer = Summarizer(llm, chunk_words_limit=getattr(args, "chunk_words", 1500))
        text = read_document(args.pdf_path)

        if args.command == "summarize":
            result = summarizer.summarize(text, max_words=args.max_words, style=args.style)
        elif args.command == "resume":
            result = json.dumps(summarizer.analyze_resume(text), indent=2)
        else:
            result = json.dumps(summarizer.match_job(text, read_document(args.job_path)), indent=2)
    except (PDFError, FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(result)
    if args.output:
        Path(args.output).write_text(result, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
