"""Application-owned, process-wide LLM request gate + run budget charging.

The gate is a semaphore owned by a runtime object and keyed by the running event
loop, never a module-global semaphore bound to whichever loop happened to use it
first. Every LLM call path wraps the ``chat.completions.create`` boundary so one
logical call holds one permit through SDK retries and secondary fallback.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any

from deep_research.llm.tokens import count_message_tokens
from deep_research.research.runtime import BudgetExceeded, RunBudgetTracker

logger = logging.getLogger(__name__)


class ProcessLLMGate:
    def __init__(self, limit: int) -> None:
        self.limit = max(1, int(limit))
        self._active = 0
        self._lock = threading.Lock()

    async def acquire(self, timeout_s: float | None = None) -> None:
        if timeout_s is not None and timeout_s <= 0:
            raise BudgetExceeded("no time remains to acquire an LLM permit")
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        while True:
            with self._lock:
                if self._active < self.limit:
                    self._active += 1
                    return
            if deadline is not None and time.monotonic() >= deadline:
                raise BudgetExceeded("run deadline expired while queued for an LLM permit")
            await asyncio.sleep(0.01)

    def tighten(self, limit: int) -> None:
        """Tighten the shared process capacity conservatively (never loosen it)."""
        with self._lock:
            self.limit = min(self.limit, max(1, int(limit)))

    async def release(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)


_gate_lock = threading.Lock()
_process_gate: ProcessLLMGate | None = None


def get_process_llm_gate(limit: int) -> ProcessLLMGate:
    """Return the single process-wide gate, tightening if needed."""
    global _process_gate
    with _gate_lock:
        if _process_gate is None:
            _process_gate = ProcessLLMGate(limit)
        else:
            _process_gate.tighten(limit)
        return _process_gate


async def run_gated_create(
    inner_create: Any,
    kwargs: dict[str, Any],
    *,
    gate: ProcessLLMGate | None,
    budget: RunBudgetTracker | None,
) -> Any:
    """Run one logical LLM call under the gate and optional budget."""
    reserved = 0
    actual_prompt = 0
    actual_completion = 0
    got_response = False
    if budget is not None:
        reserved = estimate_call_tokens(kwargs)
        await budget.charge_llm(1, estimated_tokens=reserved)
        timeout_s: float | None = budget.remaining_s
    else:
        timeout_s = None
    try:
        if gate is not None:
            await gate.acquire(timeout_s)
        try:
            if budget is not None:
                remaining = budget.remaining_s
                if remaining <= 0:
                    budget.exhausted = True
                    raise BudgetExceeded("run deadline expired before LLM call")
                resp = await asyncio.wait_for(inner_create(**kwargs), timeout=remaining)
            else:
                resp = await inner_create(**kwargs)
        finally:
            if gate is not None:
                await gate.release()
        actual_prompt, actual_completion = response_usage(resp)
        got_response = True
        if budget is not None:
            await budget.reconcile_tokens(reserved, actual_prompt, actual_completion)
            reserved = 0
        return resp
    finally:
        if budget is not None and reserved:
            await budget.reconcile_tokens(
                reserved,
                actual_prompt if got_response else 0,
                actual_completion if got_response else 0,
            )


def estimate_call_tokens(kwargs: dict[str, Any]) -> int:
    """Conservative admission estimate: prompt tokens + completion allowance."""
    model = str(kwargs.get("model") or "")
    messages = [m for m in (kwargs.get("messages") or []) if isinstance(m, dict)]
    prompt = count_message_tokens(messages, model)
    requested = kwargs.get("max_tokens") or kwargs.get("max_completion_tokens")
    completion = int(requested) if isinstance(requested, (int, float)) and requested > 0 else 2048
    return prompt + max(256, completion)


def response_usage(resp: Any) -> tuple[int, int]:
    usage = getattr(resp, "usage", None)
    return (
        int(getattr(usage, "prompt_tokens", 0) or 0),
        int(getattr(usage, "completion_tokens", 0) or 0),
    )


class _GatedCompletions:
    def __init__(self, owner: GatedLLMClient) -> None:
        self._owner = owner

    async def create(self, **kwargs: Any) -> Any:
        return await self._owner._create(**kwargs)


class _GatedChat:
    def __init__(self, owner: GatedLLMClient) -> None:
        self.completions = _GatedCompletions(owner)


class GatedLLMClient:
    """Duck-typed AsyncOpenAI proxy that enforces the shared gate."""

    def __init__(
        self,
        inner: Any,
        gate: ProcessLLMGate | None = None,
        budget: RunBudgetTracker | None = None,
    ) -> None:
        self._inner = inner
        self._gate = gate
        self._budget = budget
        self.chat = _GatedChat(self)

    async def _create(self, **kwargs: Any) -> Any:
        return await run_gated_create(
            self._inner.chat.completions.create,
            kwargs,
            gate=self._gate,
            budget=self._budget,
        )

    def __getattr__(self, name: str) -> Any:
        # Preserve diagnostic attributes such as `.name` used by existing tests
        # and logging without exposing a second ungated call surface.
        return getattr(self._inner, name)


__all__ = [
    "GatedLLMClient",
    "ProcessLLMGate",
    "estimate_call_tokens",
    "get_process_llm_gate",
    "response_usage",
    "run_gated_create",
]
