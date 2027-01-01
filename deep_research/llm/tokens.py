"""Shared tiktoken helpers for estimating prompt token usage.

Centralised so nodes and the tool loop do not each carry their own copy of
the encoding-lookup / counting logic.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import tiktoken

logger = logging.getLogger(__name__)


class _ApproximateEncoding:
    """Offline fallback when tiktoken cannot load its BPE data.

    Tiktoken fetches ``cl100k_base`` from a public blob on first use.  Local
    LLM deployments and hermetic CI must not fail merely because that download
    is unavailable, so token estimates degrade to a deterministic UTF-8 byte
    heuristic.  It is intentionally conservative: ~4 bytes per token.
    """

    name = "cl100k_base"

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return [0] * max(1, (len(text.encode("utf-8")) + 3) // 4)


@lru_cache(maxsize=1)
def _cl100k_encoding() -> Any:
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:
        logger.warning(
            "tiktoken encoding unavailable; using approximate offline counts (%s)",
            type(exc).__name__,
        )
        return _ApproximateEncoding()


@lru_cache(maxsize=128)
def encoding_for_model(model: str) -> Any:
    """Return a tiktoken encoding, or an offline approximation if unavailable."""
    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        return _cl100k_encoding()


def count_text_tokens(text: str, model: str) -> int:
    """Token count of a single string using *model*'s encoding."""
    return len(encoding_for_model(model).encode(text))


def count_message_tokens(messages: list[dict[str, Any]], model: str) -> int:
    """Rough token count of a chat message list using tiktoken."""
    enc = encoding_for_model(model)
    total = 2  # <|start|> overhead
    for m in messages:
        total += 4  # per-message framing overhead
        for _, v in m.items():
            if isinstance(v, str):
                total += len(enc.encode(v))
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        for sv in item.values():
                            if isinstance(sv, str):
                                total += len(enc.encode(sv))
    return total


__all__ = ["count_message_tokens", "count_text_tokens", "encoding_for_model"]
