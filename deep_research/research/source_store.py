"""Capture retrieved tool results as run-scoped immutable source snapshots."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from deep_research.research.models import SourceRecord
from deep_research.research.runtime import SourceStore, make_source_id

logger = logging.getLogger(__name__)


def _access_status(error: str | None, content: str) -> str:
    if error:
        return "blocked" if error.startswith("BLOCKED:") else "failed"
    return "available" if content else "empty"


class SourceTrackingRegistry:
    """Transparent ToolRegistry proxy that snapshots every returned result.

    It delegates schema/registry behavior to the real registry; paths can keep
    using their existing ``tools.call(...)`` and scoped-researcher wrappers.
    """

    def __init__(self, parent: Any, store: SourceStore) -> None:
        self._parent = parent
        self.store = store
        self.records: dict[str, SourceRecord] = {}

    def names(self) -> list[str]:
        return self._parent.names()

    def schemas(self) -> list[dict]:
        return self._parent.schemas()

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:
        result = await self._parent.call(name, arguments)
        await self._capture(name, arguments, result)
        return result

    async def call_internal(self, name: str, arguments: dict[str, Any]) -> Any:
        result = await self._parent.call_internal(name, arguments)
        await self._capture(name, arguments, result)
        return result

    async def close(self) -> None:
        await self._parent.close()

    def add_close_hook(self, hook: Any) -> None:
        self._parent.add_close_hook(hook)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._parent, name)

    def _record(
        self,
        *,
        source_id: str,
        tool: str,
        requested_url: str,
        final_url: str,
        title: str,
        content_type: str,
        status: str,
        content_hash: str = "",
        text_path: str = "",
        raw_path: str | None = None,
        error: str = "",
        canonical_id: str = "",
    ) -> SourceRecord:
        rec = SourceRecord(
            source_id=source_id,
            tool=tool,
            requested_url=requested_url,
            final_url=final_url,
            title=title,
            content_type=content_type,
            access_status=status,  # type: ignore[arg-type]
            content_hash=content_hash,
            text_path=text_path,
            raw_path=raw_path,
            error=error[:500],
            canonical_id=canonical_id[:120],
        )
        self.records[source_id] = rec
        return rec

    def _rel_path(self, source_id: str, suffix: str = ".txt") -> str:
        owner = self.store.owner
        base = f"{owner}/{self.store.run_id}" if owner else self.store.run_id
        return f"{base}/sources/{source_id}{suffix}"

    async def _capture(self, tool: str, arguments: dict[str, Any], result: Any) -> None:
        try:
            requested = ""
            if isinstance(arguments, dict):
                requested = str(arguments.get("url") or arguments.get("file_path") or "")
            content = str(getattr(result, "content", "") or "")
            error = getattr(result, "error", None)
            citations = list(getattr(result, "citations", []) or [])
            status = _access_status(error, content)

            if status != "available":
                source_id = make_source_id(tool, requested, str(error or ""), salt="failure")
                self._record(
                    source_id=source_id,
                    tool=tool,
                    requested_url=requested,
                    final_url=requested,
                    title="",
                    content_type="",
                    status=status,
                    error=str(error or ""),
                )
                result.source_id = source_id
                return

            # One full retrieved document (fetch_page/browser/pdf extraction) is
            # stored once; search-hit citations each get their own snippet
            # snapshot because they are distinct sources, not one document.
            full_doc = len(citations) <= 1 and bool(content)
            handled_urls: set[str] = set()
            if full_doc:
                cit = citations[0] if citations else None
                final_url = str(getattr(cit, "url", "") or requested)
                title = str(getattr(cit, "title", "") or "")
                canonical_id = str(
                    getattr(cit, "canonical_id", "")
                    or getattr(cit, "doi", "")
                    or getattr(cit, "arxiv_id", "")
                    or ""
                )
                raw = getattr(result, "raw_html", None)
                raw_bytes = raw.encode("utf-8", errors="replace") if isinstance(raw, str) else None
                if not raw_bytes:
                    pdf_path = getattr(result, "pdf_path", None)
                    if pdf_path and Path(pdf_path).exists():
                        try:
                            raw_bytes = await _read_bytes(Path(pdf_path))
                        except Exception:
                            raw_bytes = None
                source_id = make_source_id(tool, final_url or requested, content)
                snap = await self.store.write_snapshot(
                    source_id=source_id,
                    text=content,
                    content_type="pdf" if getattr(result, "pdf_path", None) else "text",
                    raw_bytes=raw_bytes,
                )
                raw_path = (
                    self._rel_path(source_id, ".raw") if raw_bytes is not None else None
                )
                self._record(
                    source_id=source_id,
                    tool=tool,
                    requested_url=requested,
                    final_url=final_url,
                    title=title,
                    content_type=snap.content_type,
                    status="available",
                    content_hash=snap.content_hash,
                    text_path=self._rel_path(source_id),
                    raw_path=raw_path,
                    canonical_id=canonical_id,
                )
                result.source_id = source_id
                if cit is not None:
                    cit.source_id = source_id
                    handled_urls.add(final_url)
                # Any extra citations still get snippet snapshots below.

            for cit in citations:
                url = str(getattr(cit, "url", "") or "")
                if url and url in handled_urls:
                    continue
                snippet = str(getattr(cit, "snippet", "") or getattr(cit, "title", "") or "")
                if not snippet:
                    continue
                source_id = make_source_id(tool, url, snippet)
                snap = await self.store.write_snapshot(
                    source_id=source_id,
                    text=snippet,
                    content_type="snippet",
                )
                self._record(
                    source_id=source_id,
                    tool=tool,
                    requested_url=url,
                    final_url=url,
                    title=str(getattr(cit, "title", "") or ""),
                    content_type="snippet",
                    status="available",
                    content_hash=snap.content_hash,
                    text_path=self._rel_path(source_id),
                    canonical_id=str(
                        getattr(cit, "canonical_id", "")
                        or getattr(cit, "doi", "")
                        or getattr(cit, "arxiv_id", "")
                        or ""
                    ),
                )
                cit.source_id = source_id

            if not citations and not result.source_id:
                source_id = make_source_id(tool, requested, content)
                snap = await self.store.write_snapshot(
                    source_id=source_id,
                    text=content,
                    content_type="text",
                )
                self._record(
                    source_id=source_id,
                    tool=tool,
                    requested_url=requested,
                    final_url=requested,
                    title="",
                    content_type=snap.content_type,
                    status="available",
                    content_hash=snap.content_hash,
                    text_path=self._rel_path(source_id),
                )
                result.source_id = source_id
        except Exception as exc:
            # Snapshotting must never turn a successful retrieval into a failed
            # tool call; evidence extraction will simply have no snapshot.
            logger.warning("source capture failed for %s: %s: %s", tool, type(exc).__name__, exc)


async def _read_bytes(path: Path) -> bytes:
    import asyncio

    return await asyncio.to_thread(path.read_bytes)


__all__ = ["SourceTrackingRegistry"]
