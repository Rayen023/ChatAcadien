"""Cached OpenRouter-backed ChatOpenAI client factory."""

from functools import lru_cache
from typing import Any

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from backend.core.config import get_env_str

OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


def get_reasoning_effort() -> str | None:
    return get_env_str("REASONING_EFFORT")


def get_fallback_reasoning_effort() -> str | None:
    return get_env_str("FALLBACK_REASONING_EFFORT") or get_env_str("REASONING_EFFORT")


@lru_cache(maxsize=16)
def get_chat_model(
    model: str,
    fallback_model: str | None = None,
    temperature: float = 0.1,
    max_output_tokens: int = 32768,
    timeout_seconds: float = 45.0,
    max_retries: int = 1,
    reasoning_effort: str | None = None,
) -> ChatOpenAI:
    """Return a cached ChatOpenAI instance configured for OpenRouter streaming."""
    models = list(dict.fromkeys(m for m in (model, fallback_model) if m))
    extra_body: dict[str, Any] = {}
    if len(models) > 1:
        extra_body["models"] = models
    effort = reasoning_effort if reasoning_effort is not None else get_reasoning_effort()
    if effort:
        extra_body["reasoning"] = {"effort": effort}
    return ChatOpenAI(
        api_key=SecretStr(get_env_str("OPENROUTER_API_KEY") or ""),
        base_url=get_env_str("OPENROUTER_BASE_URL", OPENROUTER_DEFAULT_BASE_URL),
        model=model,
        extra_body=extra_body or None,
        temperature=temperature,
        max_completion_tokens=max_output_tokens,
        timeout=timeout_seconds,
        max_retries=max_retries,
        streaming=True,
    )
