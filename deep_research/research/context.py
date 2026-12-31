"""Run-scoped context values propagated across asyncio tasks."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

_owner: ContextVar[str] = ContextVar("research_owner", default="")
_engine: ContextVar[str] = ContextVar("research_engine", default="legacy")
_profile: ContextVar[str] = ContextVar("research_profile", default="")
_manifest: ContextVar[Any] = ContextVar("research_manifest", default=None)
_budget: ContextVar[Any] = ContextVar("research_budget", default=None)


def get_owner() -> str:
    return _owner.get()


def get_engine() -> str:
    return _engine.get()


def get_profile() -> str:
    return _profile.get()


def get_manifest() -> Any:
    return _manifest.get()


def get_budget_tracker() -> Any:
    return _budget.get()


def set_research_context(
    *, owner: str, engine: str, profile: str, manifest: Any = None, budget: Any = None
) -> tuple:
    return (
        _owner.set(owner),
        _engine.set(engine),
        _profile.set(profile),
        _manifest.set(manifest),
        _budget.set(budget),
    )


def reset_research_context(tokens: tuple) -> None:
    for var, token in zip((_owner, _engine, _profile, _manifest, _budget), tokens, strict=True):
        var.reset(token)


__all__ = [
    "get_budget_tracker",
    "get_engine",
    "get_manifest",
    "get_owner",
    "get_profile",
    "reset_research_context",
    "set_research_context",
]
