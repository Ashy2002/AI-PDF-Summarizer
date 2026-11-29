"""Web UI.  Run with:  streamlit run streamlit_app.py

Streamlit turns this Python script into a web page: every widget call
(st.button, st.file_uploader...) draws something, and the script re-runs
top to bottom whenever the user interacts.
"""

import streamlit as st

from pdf_summarizer.core import STYLES, Summarizer
from pdf_summarizer.llm import ChatLLM, LLMConfig
from pdf_summarizer.pdf import PDFError, extract_pages

st.set_page_config(page_title="AI PDF Summarizer", page_icon="📄", layout="wide")
st.title("📄 AI PDF Summarizer")
st.caption("Summarize any PDF, analyze a resume, or check how well it fits a job.")

# ---------- Sidebar: model settings ----------
with st.sidebar:
    st.header("Model")
    provider = st.radio(
        "Provider", ["openai", "ollama"], help="Ollama runs a free model on your own computer (ollama.com)."
    )
    model = st.text_input("Model name (optional)", placeholder="gpt-6-luna" if provider == "openai" else "llama3.2")
    api_key = None
    if provider == "openai":
        api_key = st.text_input("OpenAI API key (optional if set in .env)", type="password") or None


@st.cache_data(show_spinner=False)
def read_pdf(data: bytes) -> list[str]:
    return extract_pages(data)


def get_summarizer() -> Summarizer | None:
    try:
        return Summarizer(ChatLLM(LLMConfig.from_env(provider=provider, model=model or None, api_key=api_key)))
    except ValueError as e:
        st.error(str(e))
        return None


uploaded = st.file_uploader("Upload a PDF", type="pdf")
if not uploaded:
    st.info("Upload a PDF to get started.")
    st.stop()

try:
    pages = read_pdf(uploaded.getvalue())
except PDFError as e:
    st.error(str(e))
    st.stop()

text = "\n\n".join(pages)
c1, c2, c3 = st.columns(3)
c1.metric("Pages", len(pages))
c2.metric("Words", f"{len(text.split()):,}")
c3.metric("Est. reading time", f"{max(1, len(text.split()) // 230)} min")

tab_sum, tab_resume, tab_match, tab_text = st.tabs(["Summary", "Resume insights", "Job match", "Extracted text"])

with tab_sum:
    col_a, col_b = st.columns(2)
    style = col_a.selectbox("Style", list(STYLES), format_func=str.title)
    max_words = col_b.slider("Max words", 50, 600, 200, step=25)
    if st.button("Summarize", type="primary") and (s := get_summarizer()):
        bar = st.progress(0.0, "Summarizing…")
        try:
            summary = s.summarize(text, max_words, style, on_progress=lambda i, n: bar.progress(i / n))
            bar.empty()
            st.markdown(summary)
            st.download_button("Download summary", summary, file_name=f"{uploaded.name}-summary.txt")
        except Exception as e:  # show API errors (bad key, model not found…) in the page
            bar.empty()
            st.error(f"LLM error: {e}")

with tab_resume:
    if st.button("Analyze resume", type="primary") and (s := get_summarizer()):
        with st.spinner("Reading resume…"):
            try:
                data = s.analyze_resume(text)
            except Exception as e:
                st.error(f"LLM error: {e}")
                st.stop()
        st.subheader(data.get("name") or "Candidate")
        st.write(data.get("headline", ""))
        for group, items in data.get("skills", {}).items():
            if items:
                st.markdown(f"**{group.title()}:** " + ", ".join(items))
        left, right = st.columns(2)
        left.markdown("#### Strengths\n" + "\n".join(f"- {x}" for x in data.get("strengths", [])))
        right.markdown("#### Suggestions\n" + "\n".join(f"- {x}" for x in data.get("improvements", [])))
        with st.expander("Raw JSON"):
            st.json(data)

with tab_match:
    jd = st.text_area("Paste the job description", height=220)
    if st.button("Score my fit", type="primary", disabled=not jd.strip()) and (s := get_summarizer()):
        with st.spinner("Comparing…"):
            try:
                result = s.match_job(text, jd)
            except Exception as e:
                st.error(f"LLM error: {e}")
                st.stop()
        st.metric("Fit score", f"{result['score']} / 100")
        st.progress(result["score"] / 100)
        st.write(result.get("verdict", ""))
        left, right = st.columns(2)
        left.markdown("#### ✅ Matching\n" + "\n".join(f"- {x}" for x in result["matching_skills"]))
        right.markdown("#### ⚠️ Missing\n" + "\n".join(f"- {x}" for x in result["missing_skills"]))
        st.markdown("#### How to tailor your resume\n" + "\n".join(f"- {x}" for x in result["suggestions"]))

with tab_text:
    for i, page in enumerate(pages, 1):
        with st.expander(f"Page {i}"):
            st.text(page or "(no text on this page)")
