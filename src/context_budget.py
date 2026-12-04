"""Context selection for Ollama's default 4K context window.

The local Ollama model in this project runs with a 4096-token context window.
This module keeps whole retrieved passages when possible and limits the rendered
user prompt so that system instructions and generated output still have room.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any


# A conservative byte budget for the rendered user prompt. With a 1024-token
# generation ceiling, this leaves room for system instructions in a 4096 window.
MAX_USER_PROMPT_BYTES = 4000


def select_documents_for_prompt(
    question: str,
    documents: Sequence[dict[str, Any]],
    prompt_builder: Callable[[str, list[dict[str, Any]]], Any],
    *,
    max_prompt_bytes: int = MAX_USER_PROMPT_BYTES,
) -> list[dict[str, Any]]:
    """Keep the highest-ranked whole documents that fit the prompt budget."""
    selected: list[dict[str, Any]] = []
    for document in documents:
        candidate = [*selected, document]
        rendered = prompt_builder(question, candidate)
        if isinstance(rendered, dict):
            rendered = "\n".join(str(value) for value in rendered.values())
        if len(str(rendered).encode("utf-8")) <= max_prompt_bytes:
            selected.append(document)
    return selected
