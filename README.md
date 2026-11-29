# AI PDF Summarizer & Resume Analyzer

![CI](https://github.com/Ashy2002/AI-PDF-Summarizer/actions/workflows/ci.yml/badge.svg)

A Python app that summarizes PDFs of any length with an LLM, pulls structured insights out of resumes, and scores a resume against a job description. You can use it from a **Streamlit web UI** or the **command line**. It runs on **OpenAI** or for **free on a local model through Ollama**.

## Features
- **Summarize any PDF**: paragraph, bullet-point or TL;DR styles, with an adjustable length. Long documents go through a **map-reduce** pipeline: each chunk (with overlap) is summarized, then the partial summaries are combined.
- **Resume insights**: extracts name, skills (by category), experience, education, strengths and improvement suggestions as **structured JSON**.
- **Job match**: gives a 0–100 fit score with matching and missing skills, plus honest tailoring suggestions.
- **Provider-agnostic LLM layer**: the same code talks to OpenAI or to a local Ollama model through the OpenAI-compatible API.
- Handles bad input gracefully: encrypted PDFs, image-only (scanned) PDFs and invalid files give clear errors.
- 25+ **pytest** tests that use a fake LLM, so they need no API key and cost nothing. **Ruff**, **Docker** and **GitHub Actions** CI are included.

## Tech stack
Python 3.13 · OpenAI Python SDK · Ollama · pypdf · Streamlit · pytest · Ruff · Docker · GitHub Actions

## Setup

```bash
git clone https://github.com/Ashy2002/AI-PDF-Summarizer.git
cd AI-PDF-Summarizer
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env
```

Then choose a model:

| Option | Cost | Setup |
|---|---|---|
| **OpenAI** | Pay per use (very cheap for summaries) | Put `OPENAI_API_KEY=...` in `.env` |
| **Ollama (local)** | Free | Install [Ollama](https://ollama.com), run `ollama pull llama3.2`, set `LLM_PROVIDER=ollama` in `.env` |

Set `LLM_MODEL` in `.env` to use a different model.

## Usage

**Web UI**
```bash
streamlit run streamlit_app.py
```

**CLI**
```bash
python -m pdf_summarizer summarize report.pdf --style bullets -l 150 -o summary.txt
python -m pdf_summarizer resume my_resume.pdf
python -m pdf_summarizer match my_resume.pdf job_description.txt
python -m pdf_summarizer --provider ollama summarize report.pdf   # free, local
```

**Docker**
```bash
docker build -t pdf-summarizer .
docker run -p 8501:8501 --env-file .env pdf-summarizer
```

## Tests
```bash
pytest -q
ruff check . && ruff format --check .
```

## Project structure
```
pdf_summarizer/
  llm.py        # OpenAI/Ollama client behind one small interface + JSON parsing
  pdf.py        # text extraction with pypdf (bytes, paths or uploads)
  chunking.py   # word chunks with overlap
  core.py       # summarize (map-reduce), analyze_resume, match_job
  cli.py        # argparse subcommands
streamlit_app.py  # web UI
tests/            # pytest suite with a fake LLM and generated PDFs
```
