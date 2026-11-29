FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pdf_summarizer ./pdf_summarizer
COPY streamlit_app.py .
RUN useradd --create-home appuser
USER appuser
EXPOSE 8501
# To use Ollama running on your computer from inside Docker, set LLM_BASE_URL=http://host.docker.internal:11434/v1
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
