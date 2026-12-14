"""Streamlit demo for the MkDocs Guide Agent (bonus 2).

Run from the repository root:

    streamlit run app.py

It uses the Chroma index and Ollama instance produced by the notebook /
scripts.  `?q=...` pre-asks a question, which is handy for screenshots and
demos.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("PROJECT_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.agent import build_agent, run_question  # noqa: E402
from src.config import CHAT_MODEL, CHROMA_DIR, EMBED_MODEL, IMAGE_DIR, MKDOCS_REPO  # noqa: E402

st.set_page_config(page_title="MkDocs Guide Agent", page_icon="📚", layout="centered")


@st.cache_resource(show_spinner=False)
def get_agent():
    return build_agent()


def _image_widgets(tool_calls):
    for call in tool_calls:
        if call["name"] != "search_mkdocs_images":
            continue
        for line in (call.get("result") or "").splitlines():
            if not line.startswith("["):
                continue
            source = line.split("|", 1)[0].split("]", 1)[-1].strip()
            path = MKDOCS_REPO / source
            if path.exists():
                st.image(str(path), caption=source, width=420)


def add_turn(question: str):
    graph = get_agent()
    with st.spinner("Thinking… (the agent plans, calls tools, then answers)"):
        trace = run_question(graph, question)
    st.session_state.turns.append(trace)


st.title("📚 MkDocs Guide Agent")
st.caption(
    "LangGraph ReAct agent · RAG over the official MkDocs user guide · live clock · CLIP image search"
)

with st.sidebar:
    st.subheader("Try a question")
    examples = [
        "How do I add a page to the navigation?",
        "What's today's date?",
        "Give me the copyright line for my mkdocs.yml with the current year.",
        "Hi, what can you help me with?",
        "Show me what the color mode toggle menu looks like.",
    ]
    for example in examples:
        if st.button(example, use_container_width=True):
            add_turn(example)
            st.rerun()
    st.divider()
    st.caption(f"Chat model: `{CHAT_MODEL}`")
    st.caption(f"Embeddings: `{EMBED_MODEL}`")
    st.caption(f"Vector DB: Chroma at `{CHROMA_DIR}`")
    if not CHROMA_DIR.exists():
        st.error("No Chroma index found. Run the notebook's index-building cells first.")
    st.caption(f"Images: `{IMAGE_DIR}`")

if "turns" not in st.session_state:
    st.session_state.turns = []

q = st.query_params.get("q", "")
if q and not st.session_state.get("auto_asked"):
    st.session_state.auto_asked = True
    add_turn(q)
    st.rerun()

for trace in st.session_state.turns:
    with st.chat_message("user"):
        st.markdown(trace["question"])
    with st.chat_message("assistant", avatar="📚"):
        st.markdown(trace["final_answer"] or "_(no answer)_")
        tools = trace.get("tool_sequence") or []
        if tools:
            with st.expander(f"Tool calls: {' → '.join(tools)}"):
                for call in trace["tool_calls"]:
                    st.markdown(f"**`{call['name']}`** `{call['args']}`")
                    st.code((call.get("result") or "")[:2000], language="text")
                _image_widgets(trace["tool_calls"])
        st.caption(f"{trace['latency_s']} s · thread `{trace['thread_id']}`")

question = st.chat_input("Ask about MkDocs…")
if question:
    add_turn(question)
    st.rerun()
