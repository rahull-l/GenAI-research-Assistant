"""Streamlit UI for the multi-agent AI research assistant."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents import critique_as_markdown
from src.pipeline import run_research

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
)

st.title("AI Research Assistant")
st.caption(
    "Multi-agent LangChain pipeline: Search → Reader → Writer → Critic"
)

with st.sidebar:
    st.header("How it works")
    st.markdown(
        """
1. **Search Agent** — finds relevant web sources  
2. **Reader Agent** — extracts useful page content  
3. **Writer Agent** — drafts a structured report  
4. **Critic Agent** — scores and reviews quality  

Uses **Ollama + Llama** locally by default (`OLLAMA_MODEL` in `.env`).
"""
    )
    st.divider()
    st.markdown(
        "Make sure Ollama is running and the model is pulled "
        "(`ollama pull llama3.2`)."
    )

query = st.text_input(
    "Enter your research topic",
    placeholder="Impact of Generative AI on Software Development",
)
run = st.button("Research", type="primary", use_container_width=False)

if run:
    if not query.strip():
        st.warning("Please enter a research topic.")
    else:
        status = st.empty()
        progress = st.progress(0, text="Starting pipeline...")

        stage_map = {
            "start": (5, "Initializing shared state..."),
            "search": (25, "Search Agent finding sources..."),
            "reader": (50, "Reader Agent extracting content..."),
            "writer": (75, "Writer Agent drafting report..."),
            "critic": (90, "Critic Agent reviewing report..."),
            "done": (100, "Complete"),
        }

        def on_progress(stage: str, _state) -> None:
            pct, msg = stage_map.get(stage, (50, stage))
            progress.progress(pct, text=msg)
            status.info(msg)

        try:
            with st.spinner("Agents are collaborating..."):
                result = run_research(query, on_progress=on_progress)

            status.success("Research pipeline finished.")
            progress.progress(100, text="Done")

            tab_sources, tab_report, tab_critic, tab_errors = st.tabs(
                ["Search Results", "Research Report", "Critic Review", "Pipeline Notes"]
            )

            with tab_sources:
                results = result.get("search_results") or []
                if not results:
                    st.write("No sources found.")
                for i, item in enumerate(results, start=1):
                    st.markdown(f"**{i}. [{item['title']}]({item['url']})**")
                    st.write(item.get("snippet") or "")
                    st.divider()

                extracted = result.get("extracted_content") or []
                if extracted:
                    st.subheader("Extracted notes")
                    for item in extracted:
                        with st.expander(item["title"] or item["url"]):
                            st.markdown(f"[Source]({item['url']})")
                            st.write(item["content"])

            with tab_report:
                st.markdown(result.get("report") or "_No report generated._")

            with tab_critic:
                critique = result.get("critique") or {}
                score = critique.get("score", 0)
                st.metric("Critic Score", f"{score} / 10")
                st.markdown(critique_as_markdown(critique))

            with tab_errors:
                errors = result.get("errors") or []
                if errors:
                    for err in errors:
                        st.warning(err)
                else:
                    st.success("No pipeline errors recorded.")

        except Exception as exc:  # noqa: BLE001
            status.error(str(exc))
            st.exception(exc)
else:
    st.info("Enter a topic and click **Research** to start the multi-agent pipeline.")
