"""Shared OpenAI-compatible client for the local Ollama server."""

from __future__ import annotations

from typing import Any

import httpx
from openai import OpenAI

OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_API_KEY = "ollama"  # Ollama's OpenAI-compatible endpoint ignores this value.
OLLAMA_MODEL = "llama3.2:3b"
COMPARISON_ANSWER_MAX_TOKENS = 512

_client: OpenAI | None = None


def get_client() -> OpenAI:
    """Return the process-wide client; create it once on first use."""
    global _client
    if _client is None:
        _client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)
    return _client


def validate_ollama() -> None:
    """Fail early with a useful message if Ollama or the configured model is unavailable."""
    from openai import APIConnectionError, APIStatusError

    try:
        models = get_client().models.list()
    except APIConnectionError as exc:
        raise RuntimeError(
            "Cannot connect to Ollama at http://localhost:11434. Start Ollama "
            f"and confirm it is serving requests, then run `ollama pull {OLLAMA_MODEL}`."
        ) from exc
    except APIStatusError as exc:
        raise RuntimeError(
            f"Ollama at http://localhost:11434 returned HTTP {exc.status_code}. "
            "Check that the local Ollama service is running."
        ) from exc

    available = {model.id for model in models.data}
    if OLLAMA_MODEL not in available:
        raise RuntimeError(
            f"Ollama is running, but model `{OLLAMA_MODEL}` is not installed. "
            f"Run `ollama pull {OLLAMA_MODEL}` and try again."
        )


def create_chat_completion(*, messages: list[dict[str, Any]], temperature: float = 0.2,
                           max_tokens: int | None = 2048, stream: bool = False,
                           response_format: dict[str, Any] | None = None) -> Any:
    """Create a completion with a friendly error for local-server failures."""
    from openai import APIConnectionError, APIStatusError

    try:
        request: dict[str, Any] = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            request["max_tokens"] = max_tokens
        if stream:
            request["stream"] = True
        if response_format is not None:
            request["response_format"] = response_format
        return get_client().chat.completions.create(**request)
    except APIConnectionError as exc:
        raise RuntimeError(
            "Cannot connect to Ollama at http://localhost:11434. Start Ollama "
            f"and confirm `ollama list` shows {OLLAMA_MODEL}."
        ) from exc
    except APIStatusError as exc:
        detail = getattr(exc, "message", str(exc))
        if exc.status_code == 404 or "model" in str(detail).lower():
            raise RuntimeError(
                f"Ollama could not find model `{OLLAMA_MODEL}`. "
                f"Run `ollama pull {OLLAMA_MODEL}`."
            ) from exc
        raise RuntimeError(f"Ollama request failed (HTTP {exc.status_code}): {detail}") from exc


def generate_full_context(
    *, messages: list[dict[str, Any]], max_tokens: int, json_mode: bool = False
) -> str:
    """Generate without silently dropping shared evidence from a long prompt."""
    # Start with a practical estimate. Ollama must reject overflow so a retry
    # can grow the window without silently removing evidence.
    prompt_bytes = sum(len(message["content"].encode("utf-8")) for message in messages)
    estimated_tokens = (prompt_bytes + 2) // 3 + max_tokens + 256
    context_size = min(131072, max(4096, ((estimated_tokens + 4095) // 4096) * 4096))
    request = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "truncate": False,
        "shift": False,
        "options": {
            "num_ctx": context_size,
            "num_predict": max_tokens,
            "temperature": 0.2,
        },
    }
    if json_mode:
        request["format"] = "json"
    while True:
        try:
            response = httpx.post(
                OLLAMA_BASE_URL.removesuffix("/v1") + "/api/chat",
                json=request,
                timeout=600.0,
            )
        except httpx.RequestError as exc:
            raise RuntimeError(f"Ollama full-context request failed: {exc}") from exc
        if response.is_success and "error" not in response.json():
            break
        detail = response.text.lower()
        overflow = response.status_code == 413 or any(
            phrase in detail for phrase in (
                "context length", "context window", "input length exceeds",
                "context size", "prompt too long",
            )
        )
        if not overflow or context_size >= 131072:
            raise RuntimeError(f"Ollama request failed: {response.text}")
        context_size = min(131072, context_size * 2)
        request["options"]["num_ctx"] = context_size
    content = response.json()["message"]["content"].strip()
    if not content:
        raise RuntimeError("Ollama returned an empty answer.")
    return content
