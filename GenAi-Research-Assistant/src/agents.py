"""Specialized LangChain agents for the research pipeline."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.config import get_llms
from src.state import CriticReview, ExtractedSource, ResearchState, SourceResult
from src.tools import fetch_webpage, web_search


class SearchPlan(BaseModel):
    refined_query: str = Field(description="Improved web search query")
    rationale: str = Field(description="Why this query is useful")


class CriticOutput(BaseModel):
    score: int = Field(ge=1, le=10, description="Overall report quality score from 1-10")
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    summary: str = Field(description="Short critique summary")


def _invoke_with_fallback(prompt, inputs, temperature=0.2, schema=None):
    """Try Gemini models one by one until one succeeds."""

    llms = get_llms(temperature=temperature)
    last_error = None

    for index, llm in enumerate(llms):
        try:
            if schema:
                try:
                    result = (prompt | llm.with_structured_output(schema)).invoke(inputs)
                    print(f"Working model: {llm.model}")
                    return result
                except Exception:
                    json_prompt = ChatPromptTemplate.from_messages(
                        [
                            (
                                "system",
                                "Return ONLY valid JSON matching this schema:\n{schema}\n"
                                "No markdown fences, no extra text.",
                            ),
                            ("human", "{payload}"),
                        ]
                    )

                    raw = (json_prompt | llm | StrOutputParser()).invoke(
                        {
                            "schema": json.dumps(
                                schema.model_json_schema(), indent=2
                            ),
                            "payload": json.dumps(inputs, ensure_ascii=False),
                        }
                    )

                    text = raw.strip()
                    if text.startswith("```"):
                        text = text.strip("`")
                        if text.startswith("json"):
                            text = text[4:].strip()

                    start, end = text.find("{"), text.rfind("}")
                    if start != -1 and end != -1:
                        text = text[start:end + 1]

                    result = schema.model_validate_json(text)
                    print(f"Working model: {llm.model}")
                    return result

            else:
                result = (prompt | llm | StrOutputParser()).invoke(inputs)
                print(f"Working model: {llm.model}")
                return result

        except Exception as exc:
            last_error = exc
            print(f"Model {index + 1} failed. Trying next model...")

    raise RuntimeError(f"All Gemini models failed: {last_error}")


def run_search_agent(state: ResearchState) -> ResearchState:
    """Search Agent: refine the topic and collect live web sources."""

    planner = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a Search Agent. Rewrite the user's research topic into a "
                "precise web search query that will find recent, credible sources.",
            ),
            ("human", "Research topic: {query}"),
        ]
    )

    try:
        plan = _invoke_with_fallback(
            planner,
            {"query": state["query"]},
            temperature=0,
            schema=SearchPlan,
        )
    except Exception:
        plan = SearchPlan(
            refined_query=state["query"],
            rationale="Fallback to original query",
        )

    try:
        raw = web_search(plan.refined_query, max_results=5)
    except Exception as exc:
        state.setdefault("errors", []).append(f"Search failed: {exc}")
        raw = []

    results: list[SourceResult] = [
        {
            "title": item["title"],
            "url": item["url"],
            "snippet": item["snippet"],
        }
        for item in raw
    ]

    state["search_results"] = results

    if not results:
        state.setdefault("errors", []).append(
            f"No search results for refined query: {plan.refined_query}"
        )

    return state


def run_reader_agent(state: ResearchState, max_sources: int = 4) -> ResearchState:
    """Reader Agent: open URLs and extract useful page content."""

    extractor = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a Reader Agent. From the raw webpage text, extract only the "
                "information relevant to the research topic. Remove ads, navigation, "
                "and fluff. Keep facts, claims, examples, and key statistics. "
                "Return concise bullet-style notes.",
            ),
            (
                "human",
                "Research topic: {query}\n\nSource title: {title}\nURL: {url}\n\n"
                "Raw content:\n{content}",
            ),
        ]
    )

    extracted: list[ExtractedSource] = []

    for source in state.get("search_results", [])[:max_sources]:
        try:
            page = fetch_webpage(source["url"])

            notes = _invoke_with_fallback(
                extractor,
                {
                    "query": state["query"],
                    "title": page["title"] or source["title"],
                    "url": source["url"],
                    "content": page["content"],
                },
                temperature=0,
            )

            extracted.append(
                {
                    "title": page["title"] or source["title"],
                    "url": source["url"],
                    "content": notes.strip(),
                }
            )

        except Exception as exc:
            state.setdefault("errors", []).append(
                f"Reader failed for {source['url']}: {exc}"
            )

    if not extracted and state.get("search_results"):
        extracted = [
            {
                "title": s["title"],
                "url": s["url"],
                "content": s["snippet"],
            }
            for s in state["search_results"][:max_sources]
        ]

        state.setdefault("errors", []).append(
            "Used search snippets because full-page extraction failed."
        )

    state["extracted_content"] = extracted
    return state


def _format_sources(extracted: list[ExtractedSource]) -> str:
    blocks: list[str] = []

    for i, item in enumerate(extracted, start=1):
        blocks.append(
            f"Source {i}: {item['title']}\nURL: {item['url']}\nNotes:\n{item['content']}"
        )

    return "\n\n".join(blocks) if blocks else "No source material available."


def run_writer_agent(state: ResearchState) -> ResearchState:
    """Writer Agent: produce a structured research report from extracted notes."""

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a Writer Agent. Write a clear, structured research report "
                "using ONLY the provided source notes. Do not invent citations. "
                "Use this outline when relevant:\n"
                "1. Title\n2. Introduction\n3. Key Concepts\n4. Applications / Findings\n"
                "5. Advantages\n6. Challenges\n7. Future Scope\n8. Conclusion\n"
                "9. References (use the provided URLs)\n"
                "Write in markdown.",
            ),
            (
                "human",
                "Research topic: {query}\n\nSource material:\n{sources}",
            ),
        ]
    )

    report = _invoke_with_fallback(
        prompt,
        {
            "query": state["query"],
            "sources": _format_sources(state.get("extracted_content", [])),
        },
        temperature=0.3,
    )

    state["report"] = report.strip()
    return state


def run_critic_agent(state: ResearchState) -> ResearchState:
    """Critic Agent: review the report for quality, gaps, and clarity."""

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a Critic Agent. Evaluate the research report for relevance, "
                "organization, clarity, completeness, and logical structure. "
                "Score from 1 (poor) to 10 (excellent).",
            ),
            (
                "human",
                "Research topic: {query}\n\nReport:\n{report}\n\n"
                "Available sources:\n{sources}",
            ),
        ]
    )

    inputs = {
        "query": state["query"],
        "report": state.get("report") or "",
        "sources": _format_sources(state.get("extracted_content", [])),
    }

    try:
        critique = _invoke_with_fallback(
            prompt,
            inputs,
            temperature=0,
            schema=CriticOutput,
        )

    except Exception as exc:
        state.setdefault("errors", []).append(
            f"Critic structured parse failed: {exc}"
        )

        critique = CriticOutput(
            score=5,
            strengths=[],
            weaknesses=["Could not parse structured critique."],
            missing=[],
            suggestions=["Try running the research again."],
            summary="Fallback critique used because model processing failed.",
        )

    review: CriticReview = {
        "score": critique.score,
        "strengths": critique.strengths,
        "weaknesses": critique.weaknesses,
        "missing": critique.missing,
        "suggestions": critique.suggestions,
        "summary": critique.summary,
    }

    state["critique"] = review
    return state


def critique_as_markdown(critique: CriticReview | dict[str, Any]) -> str:
    strengths = "\n".join(
        f"- {s}" for s in critique.get("strengths", [])
    ) or "- None listed"

    weaknesses = "\n".join(
        f"- {s}" for s in critique.get("weaknesses", [])
    ) or "- None listed"

    missing = "\n".join(
        f"- {s}" for s in critique.get("missing", [])
    ) or "- None listed"

    suggestions = "\n".join(
        f"- {s}" for s in critique.get("suggestions", [])
    ) or "- None listed"

    return (
        f"**Score:** {critique.get('score', 0)} / 10\n\n"
        f"**Summary:** {critique.get('summary', '')}\n\n"
        f"**Strengths**\n{strengths}\n\n"
        f"**Weaknesses**\n{weaknesses}\n\n"
        f"**Missing**\n{missing}\n\n"
        f"**Suggestions**\n{suggestions}"
    )


def state_debug_json(state: ResearchState) -> str:
    return json.dumps(state, indent=2, ensure_ascii=False)
