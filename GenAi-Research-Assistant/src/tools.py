"""Custom tools used by research agents."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from langchain_core.tools import tool

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)


def web_search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Search the web and return title/url/snippet dicts."""
    results: list[dict[str, str]] = []
    with DDGS() as ddgs:
        for item in ddgs.text(query, max_results=max_results):
            results.append(
                {
                    "title": item.get("title") or "Untitled",
                    "url": item.get("href") or item.get("link") or "",
                    "snippet": item.get("body") or item.get("snippet") or "",
                }
            )
    return [r for r in results if r["url"]]


def fetch_webpage(url: str, max_chars: int = 6000) -> dict[str, str]:
    """Download a webpage and extract readable text."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return {"title": "", "url": url, "content": "Unsupported URL scheme."}

    response = requests.get(
        url,
        headers={"User-Agent": USER_AGENT},
        timeout=20,
        allow_redirects=True,
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "lxml")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
        tag.decompose()

    title = (soup.title.string or "").strip() if soup.title else ""
    paragraphs = [
        p.get_text(" ", strip=True)
        for p in soup.find_all(["p", "h1", "h2", "h3", "li"])
        if p.get_text(strip=True)
    ]
    text = "\n".join(paragraphs)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n...[truncated]"

    if not text:
        text = soup.get_text(" ", strip=True)[:max_chars]

    return {"title": title or url, "url": url, "content": text or "No readable content found."}


@tool
def search_web_tool(query: str) -> list[dict[str, Any]]:
    """Search the public web for a research query and return relevant sources."""
    return web_search(query, max_results=5)


@tool
def read_url_tool(url: str) -> dict[str, str]:
    """Fetch a URL and extract the main readable text content."""
    try:
        return fetch_webpage(url)
    except Exception as exc:  # noqa: BLE001 - tool boundary returns error text
        return {"title": "", "url": url, "content": f"Failed to read page: {exc}"}
