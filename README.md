# AI PDF Resume Summarizer

A Python CLI tool that extracts and summarizes PDF documents using the OpenAI API. Designed to handle large documents through intelligent chunking and recursive summarization.

## Tech Stack
- Python
- OpenAI API
- PyPDF2
- dotenv

## Features
- Extracts text from PDF files
- Splits large documents into manageable chunks
- Summarizes each chunk efficiently
- Recursively summarizes combined output if needed
- Configurable summary length and chunk size
- CLI-based usage

## Setup

```bash
git clone https://github.com/yourusername/ai-pdf-summarizer.git
cd ai-pdf-summarizer
pip install -r requirements.txt
