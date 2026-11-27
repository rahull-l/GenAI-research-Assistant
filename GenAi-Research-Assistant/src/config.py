"""Load environment configuration for the research pipeline."""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()

# Gemini models to try in order.
# You can override this list using GEMINI_MODELS in your .env file.
GEMINI_MODELS = [
    "gemini-3.6-flash",
]


def _get_provider() -> str:
    return (os.getenv("LLM_PROVIDER") or "ollama").strip().lower()


def _get_gemini_models() -> list[str]:
    models = os.getenv("GEMINI_MODELS", "").strip()

    if models:
        return [m.strip() for m in models.split(",") if m.strip()]

    return GEMINI_MODELS


def _get_gemini_api_key() -> str:
    api_key = (
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or ""
    ).strip()

    if not api_key:
        raise ValueError("Gemini API key missing in .env")

    return api_key


def get_llms(temperature: float = 0.2) -> list[BaseChatModel]:
    """Return configured models in fallback order."""

    provider = _get_provider()

    if provider in {"gemini", "google"}:
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = _get_gemini_api_key()
        model_list = _get_gemini_models()

        if not model_list:
            raise ValueError("No Gemini models configured.")

        return [
            ChatGoogleGenerativeAI(
                model=model_name,
                temperature=temperature,
                google_api_key=api_key,
            )
            for model_name in model_list
        ]

    if provider in {"ollama", "llama", "local"}:
        from langchain_ollama import ChatOllama

        return [
            ChatOllama(
                model=os.getenv("OLLAMA_MODEL", "llama3.2"),
                temperature=temperature,
                base_url=os.getenv(
                    "OLLAMA_BASE_URL",
                    "http://127.0.0.1:11434",
                ),
            )
        ]

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        api_key = os.getenv("OPENAI_API_KEY", "").strip()

        if not api_key:
            raise ValueError("OPENAI_API_KEY missing in .env")

        return [
            ChatOpenAI(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                temperature=temperature,
                api_key=api_key,
            )
        ]

    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


@lru_cache(maxsize=8)
def get_llm(temperature: float = 0.2) -> BaseChatModel:
    """Return the first configured model (backward compatible)."""

    models = get_llms(temperature=temperature)

    if not models:
        raise RuntimeError("No language models are configured.")

    return models[0]
