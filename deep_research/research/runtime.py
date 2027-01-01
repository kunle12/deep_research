"""Run-scoped source snapshots, atomic budgets, and manifests.

The source store is deliberately separate from the personal library: evidence
must remain inspectable even when persistence is disabled or a library backend is
unavailable. Files are immutable per content hash and written atomically.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deep_research.research.models import (
    BudgetUsage,
    RunBudget,
    RunManifest,
    SourceSnapshot,
)

logger = logging.getLogger(__name__)

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_SECRET_KEYS = {
    "api_key",
    "vision_api_key",
    "password",
    "secret",
    "token",
    "client_secret",
    "access_token",
    "refresh_token",
}


def safe_run_id(run_id: str) -> str:
    if not _SAFE_ID.fullmatch(run_id):
        raise ValueError("run_id must match ^[A-Za-z0-9_-]{1,80}$")
    return run_id


def redact_config(value: Any, *, _key: str = "") -> Any:
    """Recursively strip credentials from a config snapshot before persistence."""
    key = _key.lower()
    if key in _SECRET_KEYS or key.endswith(("_api_key", "_password", "_secret")):
        return "[redacted]" if value else value
    if isinstance(value, dict):
        return {k: redact_config(v, _key=str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_config(v, _key=key) for v in value]
    return value


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class BudgetExceeded(RuntimeError):
    """Raised when a run attempts to exceed its reserved budget or deadline."""


class RunBudgetTracker:
    """Atomic accounting for one verified run.

    ``reserve`` protects a future stage's allowance (for example post-write
    verification). ``release`` returns unused reserved units before that stage
    charges them. Parallel workers therefore cannot all observe the same
    remaining budget and overspend it.
    """

    def __init__(
        self,
        budget: RunBudget,
        *,
        started_at: float | None = None,
    ) -> None:
        self.budget = budget
        self.started_at = started_at if started_at is not None else time.monotonic()
        self.usage = BudgetUsage()
        self._lock = asyncio.Lock()
        self._reserved: dict[str, dict[str, int]] = {}
        self._reserved_tokens = 0
        self.exhausted = False

    @property
    def elapsed(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)

    @property
    def remaining_s(self) -> float:
        return self.budget.wall_clock_s - self.elapsed

    def _check_deadline(self) -> None:
        if self.remaining_s <= 0:
            self.exhausted = True
            raise BudgetExceeded("run wall-clock budget exhausted")

    async def reserve(self, label: str, *, llm_calls: int = 0, tool_calls: int = 0) -> None:
        async with self._lock:
            reserved_llm = sum(r["llm_calls"] for r in self._reserved.values())
            reserved_tool = sum(r["tool_calls"] for r in self._reserved.values())
            if self.usage.llm_calls + reserved_llm + llm_calls > self.budget.max_llm_calls:
                raise BudgetExceeded("insufficient LLM-call budget for reservation")
            if self.usage.tool_calls + reserved_tool + tool_calls > self.budget.max_tool_calls:
                raise BudgetExceeded("insufficient tool-call budget for reservation")
            self._reserved[label] = {"llm_calls": llm_calls, "tool_calls": tool_calls}

    async def release(self, label: str) -> None:
        async with self._lock:
            self._reserved.pop(label, None)

    async def charge_llm(self, n: int = 1, *, estimated_tokens: int = 0) -> None:
        async with self._lock:
            self._check_deadline()
            reserved_llm = sum(r["llm_calls"] for r in self._reserved.values())
            if self.usage.llm_calls + reserved_llm + n > self.budget.max_llm_calls:
                self.exhausted = True
                raise BudgetExceeded("run LLM-call budget exhausted")
            spent_tokens = self.usage.prompt_tokens + self.usage.completion_tokens
            if spent_tokens + self._reserved_tokens + max(0, estimated_tokens) > self.budget.max_tokens:
                self.exhausted = True
                raise BudgetExceeded("run token budget exhausted")
            self.usage.llm_calls += n
            self._reserved_tokens += max(0, estimated_tokens)

    async def charge_tool(self, n: int = 1) -> None:
        async with self._lock:
            self._check_deadline()
            reserved_tool = sum(r["tool_calls"] for r in self._reserved.values())
            if self.usage.tool_calls + reserved_tool + n > self.budget.max_tool_calls:
                self.exhausted = True
                raise BudgetExceeded("run tool-call budget exhausted")
            self.usage.tool_calls += n

    async def add_tokens(self, prompt: int = 0, completion: int = 0) -> None:
        async with self._lock:
            self.usage.prompt_tokens += max(0, prompt)
            self.usage.completion_tokens += max(0, completion)
            if self.usage.prompt_tokens + self.usage.completion_tokens > self.budget.max_tokens:
                self.exhausted = True

    async def reconcile_tokens(
        self, reserved: int, prompt: int = 0, completion: int = 0
    ) -> None:
        """Release an admission reservation and record actual usage."""
        async with self._lock:
            self._reserved_tokens = max(0, self._reserved_tokens - max(0, reserved))
            self.usage.prompt_tokens += max(0, prompt)
            self.usage.completion_tokens += max(0, completion)
            if self.usage.prompt_tokens + self.usage.completion_tokens > self.budget.max_tokens:
                self.exhausted = True

    async def add_paid(self, n: int = 1) -> None:
        async with self._lock:
            if self.usage.paid_attempts + n > self.budget.max_paid_attempts:
                self.exhausted = True
                raise BudgetExceeded("paid-provider attempt budget exhausted")
            self.usage.paid_attempts += n

    async def snapshot(self) -> BudgetUsage:
        async with self._lock:
            self.usage.elapsed_s = round(self.elapsed, 3)
            self.usage.budget_exhausted = self.usage.budget_exhausted or self.exhausted
            return self.usage.model_copy(deep=True)


class SourceStore:
    """Run-scoped immutable snapshots under ``root/<owner>/<run_id>/``."""

    def __init__(self, root: str | Path, run_id: str, *, owner: str = "") -> None:
        safe_run_id(run_id)
        self.root = Path(root).expanduser().resolve()
        self.run_id = run_id
        self.owner = owner.strip()
        if self.owner:
            safe_run_id(self.owner)
        base = (
            (self.root / self.owner / run_id).resolve()
            if self.owner
            else (self.root / run_id).resolve()
        )
        if not base.is_relative_to(self.root):
            raise ValueError("source store path escaped configured root")
        self.base = base
        self._dir = base / "sources"
        self._lock = asyncio.Lock()

    def _path(self, name: str) -> Path:
        # IDs are generated by us, never taken from model text.
        safe_run_id(name)
        path = (self._dir / f"{name}.txt").resolve()
        if not path.is_relative_to(self._dir.resolve()):
            raise ValueError("source snapshot path escaped store")
        return path

    def has(self, source_id: str) -> bool:
        try:
            return self._path(source_id).exists()
        except ValueError:
            return False

    async def write_snapshot(
        self,
        *,
        source_id: str,
        text: str,
        content_type: str = "text/plain",
        raw_bytes: bytes | None = None,
        page_map: dict[str, str] | None = None,
    ) -> SourceSnapshot:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        text_path = self._path(source_id)
        meta_path = self._dir / f"{source_id}.meta.json"
        async with self._lock:
            if not text_path.exists():
                await asyncio.to_thread(_atomic_write, text_path, text.encode("utf-8"))
                if raw_bytes is not None:
                    raw_path = self._dir / f"{source_id}.raw"
                    await asyncio.to_thread(_atomic_write, raw_path, raw_bytes)
                if page_map:
                    await asyncio.to_thread(
                        _atomic_write,
                        meta_path,
                        json.dumps({"page_map": page_map}, ensure_ascii=False).encode("utf-8"),
                    )
        return SourceSnapshot(
            source_id=source_id,
            text=text,
            content_hash=digest,
            content_type=content_type,
            page_map=page_map or {},
        )

    async def read_snapshot(self, source_id: str) -> SourceSnapshot | None:
        try:
            text_path = self._path(source_id)
        except ValueError:
            return None
        if not text_path.exists():
            return None
        text = await asyncio.to_thread(text_path.read_text, encoding="utf-8", errors="replace")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        page_map: dict[str, str] = {}
        meta_path = self._dir / f"{source_id}.meta.json"
        if meta_path.exists():
            try:
                raw = json.loads(await asyncio.to_thread(meta_path.read_text, encoding="utf-8"))
                page_map = dict(raw.get("page_map") or {})
            except Exception:
                logger.debug("source metadata unreadable for %s", source_id)
        return SourceSnapshot(
            source_id=source_id,
            text=text,
            content_hash=digest,
            content_type="text/plain",
            page_map=page_map,
        )


def make_source_id(tool: str, url: str, content: str, *, salt: str = "") -> str:
    digest = hashlib.sha256(f"{tool}|{url}|{salt}|{content}".encode()).hexdigest()
    return f"src_{digest[:24]}"


def prompt_hashes(prompt_dir: str | Path) -> dict[str, str]:
    root = Path(prompt_dir)
    out: dict[str, str] = {}
    if not root.exists():
        return out
    for path in sorted(root.glob("*.txt")):
        out[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return out


def config_hash(config: Any) -> str:
    raw = redact_config(config.model_dump(mode="json") if hasattr(config, "model_dump") else config)
    return hashlib.sha256(json.dumps(raw, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def provider_availability(config: Any) -> dict[str, bool]:
    """Report whether providers are configured without exposing credentials."""
    env = os.environ
    llm = getattr(config, "llm", None)
    return {
        "llm": bool(llm and (llm.base_url or llm.api_key)),
        "secondary_llm": bool(llm and getattr(llm, "secondary", None) and llm.secondary_enabled),
        "tavily": bool(env.get("TAVILY_API_KEY", "").strip()),
        "firecrawl": bool(env.get("FIRECRAWL_API_KEY", "").strip()),
        "serper": bool(env.get("SERPER_API_KEY", "").strip()),
        "openalex": True,  # public API, no credential required
        "crossref": True,
        "semantic_scholar": bool(env.get("SEMANTIC_SCHOLAR_API_KEY", "").strip()),
    }


def run_budget_from_config(config: Any) -> RunBudget:
    r = getattr(config, "research", None)
    if r is None:
        return RunBudget()
    return RunBudget(
        max_llm_calls=r.max_llm_calls,
        max_tool_calls=r.max_tool_calls,
        max_tokens=r.max_tokens,
        wall_clock_s=r.wall_clock_s,
        max_paid_attempts=r.max_paid_attempts,
        max_papers=r.max_papers,
        max_subquestions=r.max_subquestions,
    )


class RunManifestBuilder:
    def __init__(self, *, run_id: str, engine: str, config: Any, prompt_dir: str | Path) -> None:
        self.started_monotonic = time.monotonic()
        self._manifest = RunManifest(
            run_id=run_id,
            engine=engine,
            profile=getattr(getattr(config, "research", None), "profile", ""),
            config_hash=config_hash(config),
            prompt_hashes=prompt_hashes(prompt_dir),
            providers=provider_availability(config),
            redacted_config=redact_config(config.model_dump(mode="json")),
            started_at=datetime.now(UTC),
        )

    def set_models(self, models: dict[str, str]) -> None:
        self._manifest.models = dict(models)

    def set_engine(self, engine: str) -> None:
        self._manifest.engine = engine

    def redacted_config_snapshot(self) -> dict:
        """Redacted config for early archival before the final manifest exists."""
        return dict(self._manifest.redacted_config)

    def finish(
        self,
        *,
        status: str,
        usage: BudgetUsage | None = None,
        source_count: int = 0,
        profile: str | None = None,
        error: str = "",
    ) -> RunManifest:
        if profile:
            self._manifest.profile = profile
        self._manifest.status = status
        elapsed = round(time.monotonic() - self.started_monotonic, 3)
        if usage is None:
            usage = self._manifest.usage
        usage.elapsed_s = usage.elapsed_s or elapsed
        self._manifest.usage = usage
        self._manifest.source_count = source_count
        self._manifest.finished_at = datetime.now(UTC)
        if error:
            self._manifest.redacted_config.setdefault("_run_error", error[:300])
        return self._manifest


__all__ = [
    "BudgetExceeded",
    "RunBudgetTracker",
    "RunManifestBuilder",
    "SourceStore",
    "config_hash",
    "make_source_id",
    "prompt_hashes",
    "provider_availability",
    "redact_config",
    "run_budget_from_config",
    "safe_run_id",
]
