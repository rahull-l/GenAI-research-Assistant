"""Shared pipeline state passed between agents."""

from __future__ import annotations

from typing import Any, TypedDict


class SourceResult(TypedDict):
    title: str
    url: str
    snippet: str


class ExtractedSource(TypedDict):
    title: str
    url: str
    content: str


class CriticReview(TypedDict):
    score: int
    strengths: list[str]
    weaknesses: list[str]
    missing: list[str]
    suggestions: list[str]
    summary: str


class ResearchState(TypedDict, total=False):
    query: str
    search_results: list[SourceResult]
    extracted_content: list[ExtractedSource]
    report: str
    critique: CriticReview
    errors: list[str]


def new_state(query: str) -> ResearchState:
    return {
        "query": query.strip(),
        "search_results": [],
        "extracted_content": [],
        "report": "",
        "critique": {
            "score": 0,
            "strengths": [],
            "weaknesses": [],
            "missing": [],
            "suggestions": [],
            "summary": "",
        },
        "errors": [],
    }


def state_to_dict(state: ResearchState) -> dict[str, Any]:
    return dict(state)
