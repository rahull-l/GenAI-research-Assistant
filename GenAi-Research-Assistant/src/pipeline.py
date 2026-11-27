"""LCEL-style multi-agent research pipeline with shared state."""

from __future__ import annotations

from typing import Callable

from langchain_core.runnables import Runnable, RunnableLambda

from src.agents import (
    run_critic_agent,
    run_reader_agent,
    run_search_agent,
    run_writer_agent,
)
from src.state import ResearchState, new_state

ProgressCallback = Callable[[str, ResearchState], None]


def _wrap(
    name: str,
    fn: Callable[[ResearchState], ResearchState],
    on_progress: ProgressCallback | None,
) -> RunnableLambda:
    def _step(state: ResearchState) -> ResearchState:
        if on_progress:
            on_progress(name, state)
        return fn(state)

    return RunnableLambda(_step)


def build_pipeline(on_progress: ProgressCallback | None = None) -> Runnable:
    """Compose Search → Reader → Writer → Critic with LCEL."""
    return (
        _wrap("search", run_search_agent, on_progress)
        | _wrap("reader", run_reader_agent, on_progress)
        | _wrap("writer", run_writer_agent, on_progress)
        | _wrap("critic", run_critic_agent, on_progress)
    )


def run_research(
    query: str,
    on_progress: ProgressCallback | None = None,
) -> ResearchState:
    """Run the full multi-agent research workflow for a user query."""
    if not query or not query.strip():
        raise ValueError("Please enter a research topic.")

    pipeline = build_pipeline(on_progress=on_progress)
    initial = new_state(query)
    if on_progress:
        on_progress("start", initial)
    final_state: ResearchState = pipeline.invoke(initial)
    if on_progress:
        on_progress("done", final_state)
    return final_state
