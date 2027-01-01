"""Model-facing scholarly metadata tools over the OpenAlex/Crossref service."""

from __future__ import annotations

import json
import logging
from typing import Any

from deep_research.config import AgentTopConfig
from deep_research.llm.tool_loop import ToolRegistry, ToolResult
from deep_research.research.scholarly import ScholarlyService, ScholarlyWork, canonical_key
from deep_research.state import Citation, ToolName

logger = logging.getLogger(__name__)

SEARCH_SCHEMA = {
    "type": "function",
    "description": (
        "Search scholarly metadata (OpenAlex + Crossref) with pagination, date window, "
        "and sort controls. Returns normalized works with canonical IDs, authors, venue, "
        "abstract, citation counts, reference/cited-by identifiers, and retraction flags. "
        "Unsupported filters are reported explicitly."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer", "default": 10},
            "offset": {"type": "integer", "default": 0},
            "from_year": {"type": "integer"},
            "to_year": {"type": "integer"},
            "sort": {"type": "string", "enum": ["relevance", "date", "citations"]},
            "venue": {"type": "string"},
        },
        "required": ["query"],
    },
}

GET_SCHEMA = {
    "type": "function",
    "description": "Fetch normalized metadata by DOI, OpenAlex ID, or canonical identifier.",
    "parameters": {
        "type": "object",
        "properties": {"identifier": {"type": "string"}},
        "required": ["identifier"],
    },
}

RELATED_SCHEMA = {
    "type": "function",
    "description": "Fetch backward references or forward citations for a work identifier.",
    "parameters": {
        "type": "object",
        "properties": {
            "identifier": {"type": "string"},
            "direction": {"type": "string", "enum": ["references", "cited_by"]},
            "limit": {"type": "integer", "default": 10},
        },
        "required": ["identifier", "direction"],
    },
}


def _work_dict(work: ScholarlyWork) -> dict[str, Any]:
    return {
        "canonical_id": canonical_key(work),
        "title": work.title,
        "authors": work.authors,
        "year": work.year,
        "venue": work.venue,
        "abstract": work.abstract[:1200],
        "publication_type": work.publication_type,
        "cited_by_count": work.cited_by_count,
        "doi": work.doi,
        "arxiv_id": work.arxiv_id,
        "openalex_id": work.openalex_id,
        "url": work.url,
        "pdf_url": work.pdf_url,
        "references": work.references[:50],
        "retracted": work.retracted,
        "correction": work.correction,
        "retraction_status": work.retraction_status,
        "providers": work.providers,
    }


def _citation(work: ScholarlyWork) -> Citation:
    url = work.url or (f"https://doi.org/{work.doi}" if work.doi else "")
    return Citation(
        url=url,
        title=work.title or work.canonical_id,
        snippet=work.abstract[:300],
        source_type="scholar",
        confidence_score=0.7,
        discovered_by=ToolName.scholar,
        doi=work.doi or None,
        arxiv_id=work.arxiv_id or None,
        authors=work.authors,
        year=work.year,
        venue=work.venue or None,
        cited_by_count=work.cited_by_count,
        canonical_id=canonical_key(work) or None,
        retraction_status=work.retraction_status,
    )


async def register(reg: ToolRegistry, config: AgentTopConfig) -> None:
    service = ScholarlyService(config)
    reg.scholarly_service = service

    async def _search(
        query: str,
        limit: int = 10,
        offset: int = 0,
        from_year: int | None = None,
        to_year: int | None = None,
        sort: str = "relevance",
        venue: str | None = None,
        **_: Any,
    ) -> ToolResult:
        q = (query or "").strip()
        if not q:
            return ToolResult(content="", error="scholarly_search requires a non-empty query")
        try:
            limit = max(1, min(int(limit), config.research.scholarly.max_results))
            offset = max(0, int(offset))
            works, has_more, unsupported, used, next_offset = await service.search(
                q,
                limit=limit,
                offset=offset,
                from_year=int(from_year) if from_year is not None else None,
                to_year=int(to_year) if to_year is not None else None,
                sort=sort if sort in {"relevance", "date", "citations"} else "relevance",
                venue=venue,
            )
        except Exception as exc:
            return ToolResult(content="", error=f"scholarly_search failed: {type(exc).__name__}: {exc}")
        if not works and not used:
            return ToolResult(content="", error="all scholarly metadata providers failed")
        payload = {
            "works": [_work_dict(w) for w in works],
            "count": len(works),
            "has_more": has_more,
            "next_offset": next_offset if has_more else None,
            "unsupported_filters": unsupported,
            "providers_used": used,
            "note": "Metadata is bibliographic; claims still require evidence from the paper text.",
        }
        return ToolResult(content=json.dumps(payload), citations=[_citation(w) for w in works])

    async def _get(identifier: str, **_: Any) -> ToolResult:
        if not identifier:
            return ToolResult(content="", error="identifier is required")
        try:
            work = await service.get(identifier)
        except Exception as exc:
            return ToolResult(content="", error=f"scholarly_get failed: {type(exc).__name__}: {exc}")
        if work is None:
            return ToolResult(content="", error=f"scholarly work not resolved: {identifier}")
        return ToolResult(content=json.dumps(_work_dict(work)), citations=[_citation(work)])

    async def _related(
        identifier: str, direction: str, limit: int = 10, **_: Any
    ) -> ToolResult:
        if not identifier or direction not in {"references", "cited_by"}:
            return ToolResult(content="", error="identifier and direction=references|cited_by required")
        try:
            limit = max(1, min(int(limit), 25))
            if direction == "references":
                works, has_more, notes = await service.references(identifier, limit=limit)
            else:
                works, has_more, notes = await service.forward_citations(identifier, limit=limit)
        except Exception as exc:
            return ToolResult(content="", error=f"scholarly_related failed: {type(exc).__name__}: {exc}")
        payload = {
            "works": [_work_dict(w) for w in works],
            "count": len(works),
            "has_more": has_more,
            "unsupported": notes,
            "direction": direction,
        }
        return ToolResult(content=json.dumps(payload), citations=[_citation(w) for w in works])

    reg.register("scholarly_search", _search, SEARCH_SCHEMA)
    reg.register("scholarly_get", _get, GET_SCHEMA)
    reg.register("scholarly_related", _related, RELATED_SCHEMA)


__all__ = ["GET_SCHEMA", "RELATED_SCHEMA", "SEARCH_SCHEMA", "register"]
