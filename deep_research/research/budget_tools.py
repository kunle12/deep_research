"""ToolRegistry proxy that charges a run budget and enforces its deadline."""

from __future__ import annotations

import asyncio
from typing import Any

from deep_research.llm.tool_loop import ToolResult
from deep_research.research.runtime import BudgetExceeded, RunBudgetTracker


class BudgetedToolRegistry:
    def __init__(self, parent: Any, tracker: RunBudgetTracker) -> None:
        self._parent = parent
        self._tracker = tracker

    def names(self) -> list[str]:
        return self._parent.names()

    def schemas(self) -> list[dict]:
        return self._parent.schemas()

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        try:
            await self._tracker.charge_tool(1)
        except BudgetExceeded as exc:
            return ToolResult(content="", error=f"BUDGET_EXHAUSTED: {exc}")
        remaining = self._tracker.remaining_s
        if remaining <= 0:
            return ToolResult(content="", error="BUDGET_EXHAUSTED: run deadline expired")
        try:
            return await asyncio.wait_for(self._parent.call(name, arguments), timeout=remaining)
        except TimeoutError:
            return ToolResult(content="", error="BUDGET_EXHAUSTED: run deadline expired during tool call")
        except BudgetExceeded as exc:
            return ToolResult(content="", error=f"BUDGET_EXHAUSTED: {exc}")

    async def call_internal(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        return await self._parent.call_internal(name, arguments)

    async def close(self) -> None:
        await self._parent.close()

    def add_close_hook(self, hook: Any) -> None:
        self._parent.add_close_hook(hook)

    def validate_document_path(self, path: Any) -> Any:
        return self._parent.validate_document_path(path)

    def register_document(self, path: Any) -> str:
        return self._parent.register_document(path)

    def resolve_document(self, document_id: str) -> Any:
        return self._parent.resolve_document(document_id)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._parent, name)


__all__ = ["BudgetedToolRegistry"]
