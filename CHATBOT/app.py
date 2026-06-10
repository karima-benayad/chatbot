"""
Streamlit UI for the Vistula University RAG Chatbot.

Run with:
    streamlit run app.py
"""

import logging

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.WARNING)

st.set_page_config(
    page_title="Vistula University Assistant",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .vistula-header {
        background: linear-gradient(135deg, #0d2d6b 0%, #1a5cb8 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        margin-bottom: 1.4rem;
        color: white;
    }
    .vistula-header h2 { margin: 0; font-size: 1.5rem; }
    .vistula-header p  { margin: 0.3rem 0 0; opacity: 0.85; font-size: 0.95rem; }
    .source-card {
        background: #f0f5ff;
        border-left: 4px solid #1a5cb8;
        padding: 0.45rem 0.8rem;
        margin: 0.25rem 0;
        border-radius: 0 6px 6px 0;
        font-size: 0.84rem;
        line-height: 1.4;
    }
    .source-card a { color: #1a5cb8; text-decoration: none; }
    .source-card a:hover { text-decoration: underline; }
    .score-pill {
        display: inline-block;
        background: #1a5cb8;
        color: white;
        font-size: 0.72rem;
        padding: 1px 7px;
        border-radius: 12px;
        margin-left: 6px;
        vertical-align: middle;
    }
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="vistula-header">
        <h2>🎓 Vistula University Assistant</h2>
        <p>Ask me anything about admissions, programs, fees, or campus life</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def _render_sources(sources: list[dict]) -> None:
    with st.expander(f"📚 {len(sources)} source(s) referenced"):
        for src in sources:
            label = src.get("title") or src["url"]
            st.markdown(
                f'<div class="source-card">'
                f'<a href="{src["url"]}" target="_blank">{label}</a>'
                f'<span class="score-pill">{src["score"]:.0%} match</span>'
                f'</div>',
                unsafe_allow_html=True,
            )


if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag" not in st.session_state:
    with st.spinner("Loading knowledge base…"):
        from rag_pipeline import RAGPipeline
        try:
            st.session_state.rag = RAGPipeline()
        except RuntimeError as exc:
            st.error(
                f"**Knowledge base is empty.**\n\n"
                f"Run the setup pipeline first:\n"
                f"```\npython scraper.py\npython processor.py\npython vector_store.py\n```\n\n"
                f"Error: {exc}"
            )
            st.stop()

with st.sidebar:
    st.markdown("## 🎓 Vistula University")
    st.markdown(
        "**Warsaw, Poland**\n\n"
        "This AI assistant answers questions about admissions, academic programs, "
        "campus life, and university services based on the official Vistula website.\n\n"
        "---"
    )
    st.markdown("**Contact the university**")
    st.markdown(
        "📧 rekrutacja@vistula.edu.pl  \n"
        "🌐 [vistula.edu.pl/en](https://vistula.edu.pl/en)"
    )
    st.markdown("---")
    show_sources = st.toggle("Show source citations", value=True)
    st.markdown("---")

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.rag.clear_history()
        st.rerun()

    st.markdown("---")
    st.markdown("**Try asking:**")
    for question in [
        "What degree programs does Vistula offer?",
        "How do I apply as an international student?",
        "What are the tuition fees?",
        "Is student housing available?",
        "What scholarships can I apply for?",
        "Where is the campus located?",
    ]:
        if st.button(question, key=f"eq_{question}", use_container_width=True):
            st.session_state["_prefill"] = question
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🎓" if msg["role"] == "assistant" else None):
        st.markdown(msg["content"])
        if show_sources and msg.get("sources"):
            _render_sources(msg["sources"])

prefill: str | None = st.session_state.pop("_prefill", None)
user_input: str | None = st.chat_input("Ask about Vistula University…") or prefill

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Searching knowledge base…"):
            answer, sources = st.session_state.rag.ask(user_input)
        st.markdown(answer)
        if show_sources and sources:
            _render_sources(sources)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
