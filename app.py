"""
app.py - StudyRoute Streamlit interface (full version)
=======================================================
Run:
    streamlit run app.py

Two source paths (project document, Section 1):
  1. Lecture notes : LLM -> topic_detect -> doc_search (ChromaDB, topic filter) -> answer
  2. My PDF        : uploaded PDF -> LLM -> file_read -> answer  (no indexing, no classifier)
The user picks the model (Gemini / GPT-OSS); both use the SAME MCP server and tools.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

import llm_client

ROOT = Path(__file__).resolve().parent
CHUNKS_CSV = ROOT / "data" / "chunks.csv"

st.set_page_config(page_title="StudyRoute", layout="wide")

SOURCE_NOTES = "Lecture notes"
SOURCE_PDF = "My PDF"
TOPIC_NAMES = {
    "deep_learning": "Deep Learning", "machine_learning": "Machine Learning", "nlp": "NLP",
    "optimization": "Optimization", "search_algorithms": "Search Algorithms",
}
EXAMPLES = [
    "Why does backpropagation use the chain rule?",
    "What is the margin in an SVM and why is it maximized?",
    "When is uniform cost search optimal?",
    "How does the skip-gram model in Word2Vec work?",
]

st.markdown("""
<style>
div[data-testid="stSidebar"] div[role="radiogroup"] label p { font-size: 1rem; font-weight: 600; }
.sr-label { font-size: 0.8rem; font-weight: 700; letter-spacing: .04em; text-transform: uppercase;
            color: #6b7280; margin: 0 0 .25rem 0; }
.sr-status { display: inline-block; padding: .2rem .6rem; margin: 0 .4rem .4rem 0; border-radius: .4rem;
             background: #eef2ff; color: #1e3a8a; font-size: .9rem; font-weight: 600; }
.sr-q { font-weight: 600; font-size: 1.05rem; }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Shared resources (loaded once per app process)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Starting the MCP server and loading models (about 20 seconds)...")
def get_assistant() -> llm_client.StudyAssistant:
    return llm_client.StudyAssistant()


@st.cache_data
def chunk_table() -> pd.DataFrame:
    if CHUNKS_CSV.exists():
        return pd.read_csv(CHUNKS_CSV, encoding="utf-8").set_index("chunk_id")
    return pd.DataFrame()


def fix_math(text: str) -> str:
    """Streamlit renders $...$ and $$...$$; convert \\( \\) and \\[ \\] to that form."""
    text = re.sub(r"\\\[(.+?)\\\]", lambda m: f"$${m.group(1).strip()}$$", text, flags=re.S)
    text = re.sub(r"\\\((.+?)\\\)", lambda m: f"${m.group(1).strip()}$", text, flags=re.S)
    return text


def provider_label(p: str) -> str:
    return llm_client.PROVIDERS[p]["label"]


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def render_result(r: dict, show_tools: bool) -> None:
    if r.get("error"):
        st.error(r["error"])
        return
    st.markdown(fix_math(r["answer"]) or "_(empty answer)_")
    total = r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"]
    st.caption(f"{provider_label(r['provider'])} · {r['model']} · {r['n_tool_calls']} tool calls · "
               f"{r['n_llm_calls']} LLM calls · {total:,} tokens · {r['seconds']} s")
    if not show_tools:
        return
    with st.expander(f"MCP tool calls ({r['n_tool_calls']})"):
        if not r["tool_calls"]:
            st.write("The model answered without calling a tool.")
        for i, call in enumerate(r["tool_calls"], 1):
            s = call["summary"]
            st.markdown(f"**{i}. `{call['tool']}`** · {call['ms']} ms")
            st.code(json.dumps(call["args"], ensure_ascii=False, indent=1), language="json", wrap_lines=True)
            if "error" in s:
                st.warning(f"Tool error: {s['error']}")
            elif call["tool"] == "topic_detect":
                conf = s.get("confidence") or 0
                note = " · low confidence, search widened to the top two topics" if s.get("low_confidence") else ""
                st.markdown(f"Predicted topic: **{TOPIC_NAMES.get(s['topic'], s['topic'])}** "
                            f"(`{s['topic']}`) · confidence **{conf:.2f}**{note}")
            elif call["tool"] == "doc_search":
                ids = s.get("chunk_ids", [])
                flt = s.get("topic_filter")
                flt = ", ".join(flt) if isinstance(flt, list) else "none (all notes)"
                st.markdown(f"Topic filter: `{flt}` · {len(ids)} passages")
                table = chunk_table()
                if ids:
                    rows = []
                    for cid in ids:
                        known = not table.empty and cid in table.index
                        rows.append({"chunk_id": cid,
                                     "file": table.loc[cid, "source"] if known else "",
                                     "page": int(table.loc[cid, "page"]) if known else None})
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            elif call["tool"] == "file_read":
                st.markdown(f"Pages returned: {s.get('pages_returned')} · {s.get('chars', 0):,} characters")


def render_turn(turn: dict, show_tools: bool) -> None:
    with st.container(border=True):
        st.markdown('<p class="sr-label">Question</p>', unsafe_allow_html=True)
        st.markdown(f'<p class="sr-q">{_escape(turn["question"])}</p>', unsafe_allow_html=True)
        meta = f"Source: {turn['source']}"
        if turn.get("file_name"):
            meta += f" ({turn['file_name']})"
        st.caption(meta)
        results = turn["results"]
        st.markdown('<p class="sr-label">Answer</p>', unsafe_allow_html=True)
        if len(results) == 1:
            render_result(results[0], show_tools)
        else:
            cols = st.columns(len(results), gap="large")
            for col, r in zip(cols, results):
                with col:
                    st.markdown(f"**{provider_label(r['provider'])}**")
                    render_result(r, show_tools)


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def ask(assistant, question: str, provider: str, file_id: str | None) -> dict:
    try:
        return assistant.ask(question, provider=provider, file_id=file_id, tag="app")
    except Exception as e:  # missing key, rate limit, network error...
        return {"provider": provider, "error": f"{provider_label(provider)}: {e}"}


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
providers = llm_client.available_providers()

st.sidebar.title("StudyRoute")
st.sidebar.caption("Topic-aware AI study assistant")

if not providers:
    st.title("StudyRoute")
    st.error("No API key found in the .env file. Copy .env.example to .env, add GEMINI_API_KEY and "
             "GROQ_API_KEY, then restart the app.")
    st.stop()

st.sidebar.markdown('<p class="sr-label">1. Source</p>', unsafe_allow_html=True)
source = st.sidebar.radio(
    "Source", [SOURCE_NOTES, SOURCE_PDF], label_visibility="collapsed", key="source",
    captions=["12 preloaded PDFs, searched by topic", "Answer from a PDF you upload"])

file_id, file_name = None, None
if source == SOURCE_PDF:
    up = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])
    if up is None:
        st.session_state.pop("upload", None)
    else:
        key = f"{up.name}:{up.size}"
        saved = st.session_state.get("upload")
        if not saved or saved["key"] != key:
            try:
                st.session_state.upload = {"key": key, "name": up.name,
                                           "file_id": llm_client.save_upload(up.getvalue(), up.name)}
            except ValueError as e:
                st.session_state.pop("upload", None)
                st.sidebar.error(str(e))
        if st.session_state.get("upload"):
            file_id = st.session_state.upload["file_id"]
            file_name = st.session_state.upload["name"]

st.sidebar.markdown('<p class="sr-label">2. Model</p>', unsafe_allow_html=True)
provider = st.sidebar.radio("Model", providers, format_func=provider_label,
                            label_visibility="collapsed", key="provider",
                            captions=[llm_client.provider_config(p)["model"] for p in providers])

st.sidebar.markdown('<p class="sr-label">3. Options</p>', unsafe_allow_html=True)
can_compare = len(providers) >= 2
compare = st.sidebar.toggle("Compare two models", value=False, disabled=not can_compare,
                            help="Ask the same question to two models and show the answers side by side.")
second = None
if compare and can_compare:
    others = [p for p in providers if p != provider]
    second = st.sidebar.selectbox("Compare with", others, format_func=provider_label, key="second")
show_tools = st.sidebar.toggle("Show MCP tool calls", value=True)
st.sidebar.write("")
if st.sidebar.button("Clear conversation", width="stretch"):
    st.session_state.history = []
    st.rerun()

with st.sidebar.expander("How it works"):
    st.markdown(
        "The user talks only to the LLM. The LLM decides which tools to call, through the MCP server:\n\n"
        "- `topic_detect`: classifies the question with the topic classifier\n"
        "- `doc_search`: searches that topic's lecture notes in ChromaDB\n"
        "- `file_read`: reads the uploaded PDF\n\n"
        "Switching the model does not change the tools.")

# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------
st.title("StudyRoute")
targets = [provider, second] if (compare and second) else [provider]

status = [f"Source: {source}" + (f" · {file_name}" if file_name else ""),
          "Model: " + (" vs ".join(provider_label(p) for p in targets))]
st.markdown("".join(f'<span class="sr-status">{_escape(s)}</span>' for s in status), unsafe_allow_html=True)

if source == SOURCE_NOTES:
    st.caption("Your question is classified into a topic and searched only in that topic's lecture notes. "
               "Topics: " + ", ".join(TOPIC_NAMES.values()) + ".")
else:
    st.caption("Your question is answered from the PDF you upload. This path does not use the lecture-note "
               "index or the topic classifier.")

try:
    assistant = get_assistant()
except Exception as e:
    st.error(f"Could not start the MCP server: {e}\n\nCheck that `python rag_pipeline.py index` and "
             "`python ml_model.py train-final` have been run.")
    st.stop()

history: list[dict] = st.session_state.setdefault("history", [])
for turn in history:
    render_turn(turn, show_tools)

if not history and source == SOURCE_NOTES:
    st.markdown('<p class="sr-label">Example questions</p>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex{i}", width="stretch"):
            st.session_state.pending_question = ex
            st.rerun()

needs_file = source == SOURCE_PDF and not file_id
if needs_file:
    st.info("Upload a PDF in the sidebar to ask questions about it.")

typed = st.chat_input("Upload a PDF first" if needs_file else "Ask a question...", disabled=needs_file)
question = typed or st.session_state.pop("pending_question", None)

if question and not needs_file:
    with st.container(border=True):
        st.markdown('<p class="sr-label">Question</p>', unsafe_allow_html=True)
        st.markdown(f'<p class="sr-q">{_escape(question)}</p>', unsafe_allow_html=True)
        results = []
        for p in targets:
            with st.spinner(f"{provider_label(p)} is calling tools and writing the answer..."):
                results.append(ask(assistant, question, p, file_id if source == SOURCE_PDF else None))
    history.append({"question": question, "results": results, "source": source,
                    "file_name": file_name if source == SOURCE_PDF else None})
    st.rerun()
