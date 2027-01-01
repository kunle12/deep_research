"""Scholarly metadata providers (OpenAlex + Crossref) with canonical merging."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field

from deep_research.citations import normalize_url
from deep_research.config import AgentTopConfig

logger = logging.getLogger(__name__)


class ScholarlyWork(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_id: str
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    abstract: str = ""
    publication_type: str = ""
    cited_by_count: int | None = None
    doi: str = ""
    arxiv_id: str = ""
    openalex_id: str = ""
    semantic_scholar_id: str = ""
    url: str = ""
    pdf_url: str = ""
    references: list[str] = Field(default_factory=list)
    cited_by_ids: list[str] = Field(default_factory=list)
    retracted: bool = False
    correction: bool = False
    retraction_status: str = ""
    providers: list[str] = Field(default_factory=list)


def normalize_doi(value: str) -> str:
    text = (value or "").strip()
    text = re.sub(r"^https?://(dx\.)?doi\.org/", "", text, flags=re.I)
    text = text.removeprefix("doi:")
    return text.strip().lower()


def canonical_key(work: ScholarlyWork) -> str:
    if work.doi:
        return "doi:" + normalize_doi(work.doi)
    if work.arxiv_id:
        return "arxiv:" + re.sub(r"v\d+$", "", work.arxiv_id.strip())
    if work.openalex_id:
        return "openalex:" + work.openalex_id.strip().rsplit("/", 1)[-1]
    if work.semantic_scholar_id:
        return "s2:" + work.semantic_scholar_id.strip()
    return "url:" + normalize_url(work.url)


def merge_work(primary: ScholarlyWork, other: ScholarlyWork) -> ScholarlyWork:
    """Merge metadata without letting a short record erase a richer one."""
    providers = list(dict.fromkeys(primary.providers + other.providers))
    update = {
        "title": primary.title or other.title,
        "authors": primary.authors or other.authors,
        "year": primary.year or other.year,
        "venue": primary.venue or other.venue,
        "abstract": primary.abstract if len(primary.abstract) >= len(other.abstract) else other.abstract,
        "publication_type": primary.publication_type or other.publication_type,
        "cited_by_count": primary.cited_by_count
        if primary.cited_by_count is not None
        else other.cited_by_count,
        "doi": primary.doi or other.doi,
        "arxiv_id": primary.arxiv_id or other.arxiv_id,
        "openalex_id": primary.openalex_id or other.openalex_id,
        "semantic_scholar_id": primary.semantic_scholar_id or other.semantic_scholar_id,
        "url": primary.url or other.url,
        "pdf_url": primary.pdf_url or other.pdf_url,
        "references": list(dict.fromkeys(primary.references + other.references)),
        "cited_by_ids": list(dict.fromkeys(primary.cited_by_ids + other.cited_by_ids)),
        "retracted": primary.retracted or other.retracted,
        "correction": primary.correction or other.correction,
        "retraction_status": primary.retraction_status or other.retraction_status,
        "providers": providers,
    }
    merged = primary.model_copy(update=update)
    # Keep the public canonical ID on the same DOI/arXiv-first key used for
    # merging.  Otherwise a merged OpenAlex record retains ``openalex:W...``
    # even though its DOI is known, and source-independence checks cannot see
    # that a DOI/Crossref copy is the same work.
    merged.canonical_id = canonical_key(merged)
    return merged


def _strip_jats(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text or "").replace("\n", " ").strip()


class OpenAlexProvider:
    name = "openalex"

    def __init__(self, cfg: AgentTopConfig) -> None:
        sc = cfg.research.scholarly
        self.base = sc.openalex_base_url.rstrip("/")
        self.timeout = sc.timeout_s
        self.mailto = sc.mailto

    async def _json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        if self.mailto:
            params = {**params, "mailto": self.mailto}
        headers = {"User-Agent": "DeepResearchBot/0.1 (scholarly metadata)"}
        async with httpx.AsyncClient(timeout=self.timeout, headers=headers) as client:
            resp = await client.get(self.base + path, params=params)
            resp.raise_for_status()
            return resp.json()

    def _normalize(self, raw: dict[str, Any]) -> ScholarlyWork:
        aid = str(raw.get("id") or "")
        oa_id = aid.rsplit("/", 1)[-1]
        doi = normalize_doi(str(raw.get("doi") or ""))
        authors = [
            str((a.get("author") or {}).get("display_name") or "")
            for a in (raw.get("authorships") or [])
            if isinstance(a, dict)
        ]
        authors = [a for a in authors if a]
        raw_loc = raw.get("primary_location")
        loc: dict[str, Any] = raw_loc if isinstance(raw_loc, dict) else {}
        raw_source = loc.get("source")
        source: dict[str, Any] = raw_source if isinstance(raw_source, dict) else {}
        venue = str(source.get("display_name") or "")
        pdf_url = str(loc.get("pdf_url") or "")
        url = str(loc.get("landing_page_url") or "") or (f"https://openalex.org/{oa_id}" if oa_id else "")
        inv = raw.get("abstract_inverted_index")
        abstract = ""
        if isinstance(inv, dict):
            positions: dict[int, str] = {}
            for word, places in inv.items():
                for pos in places if isinstance(places, list) else []:
                    if isinstance(pos, int):
                        positions[pos] = str(word)
            abstract = " ".join(positions[k] for k in sorted(positions))
        refs = []
        for ref in raw.get("referenced_works") or []:
            rid = str(ref).rsplit("/", 1)[-1]
            if rid:
                refs.append("openalex:" + rid)
        retracted = bool(raw.get("is_retracted"))
        return ScholarlyWork(
            canonical_id="openalex:" + oa_id if oa_id else "",
            title=str(raw.get("title") or raw.get("display_name") or ""),
            authors=authors,
            year=raw.get("publication_year") if isinstance(raw.get("publication_year"), int) else None,
            venue=venue,
            abstract=abstract,
            publication_type=str(raw.get("type") or ""),
            cited_by_count=raw.get("cited_by_count")
            if isinstance(raw.get("cited_by_count"), int)
            else None,
            doi=doi,
            openalex_id=oa_id,
            url=url,
            pdf_url=pdf_url,
            references=refs,
            retracted=retracted,
            retraction_status="retracted" if retracted else "",
            providers=["openalex"],
        )

    async def search(
        self,
        query: str,
        *,
        limit: int = 10,
        offset: int = 0,
        from_year: int | None = None,
        to_year: int | None = None,
        sort: str = "relevance",
        venue: str | None = None,
    ) -> tuple[list[ScholarlyWork], bool, list[str], int]:
        limit = max(1, limit)
        start = (offset // limit) * limit
        params: dict[str, Any] = {
            "search": query,
            "per-page": limit,
            "page": start // limit + 1,
        }
        filters = []
        if from_year is not None:
            filters.append(f"from_publication_date:{from_year}-01-01")
        if to_year is not None:
            filters.append(f"to_publication_date:{to_year}-12-31")
        if filters:
            params["filter"] = ",".join(filters)
        sort_map = {
            "relevance": "relevance_score:desc",
            "date": "publication_date:desc",
            "citations": "cited_by_count:desc",
        }
        unsupported: list[str] = []
        if sort in sort_map:
            params["sort"] = sort_map[sort]
        else:
            unsupported.append("sort")
        if venue:
            unsupported.append("venue")
        data = await self._json("/works", params)
        results = data.get("results") if isinstance(data, dict) else []
        raw_works = [self._normalize(w) for w in results or [] if isinstance(w, dict)]
        count = int(data.get("meta", {}).get("count", 0) or 0) if isinstance(data, dict) else 0
        returned_end = start + len(raw_works)
        slice_start = offset - start
        works = raw_works[slice_start:] if slice_start > 0 else raw_works
        has_more = returned_end < count and (bool(works) or returned_end > offset)
        return works, has_more, unsupported, returned_end

    async def get(self, identifier: str) -> ScholarlyWork | None:
        ident = identifier.strip()
        if ident.startswith("openalex:"):
            ident = ident.split(":", 1)[1]
        path = "/works/" + ident if ident.startswith("W") else "/works/https://doi.org/" + quote(ident, safe="/")
        try:
            raw = await self._json(path, {})
            return self._normalize(raw) if isinstance(raw, dict) and raw.get("id") else None
        except Exception as exc:
            logger.debug("OpenAlex get %r failed: %s", identifier, exc)
            return None

    async def references(self, identifier: str, limit: int = 20) -> tuple[list[ScholarlyWork], bool, list[str]]:
        work = await self.get(identifier)
        if work is None:
            return [], False, ["backward references unavailable: work not resolved"]
        works: list[ScholarlyWork] = []
        for ref in work.references[:limit]:
            got = await self.get(ref)
            if got is not None:
                works.append(got)
        return works, len(work.references) > limit, []

    async def forward_citations(self, identifier: str, limit: int = 20) -> tuple[list[ScholarlyWork], bool, list[str]]:
        ident = identifier.strip()
        if ident.startswith("openalex:"):
            ident = ident.split(":", 1)[1]
        if not ident.startswith("W"):
            work = await self.get(ident)
            ident = work.openalex_id if work else ""
        if not ident:
            return [], False, ["forward citations require a resolved OpenAlex work"]
        params = {"filter": f"cites:{ident}", "per-page": limit}
        data = await self._json("/works", params)
        results = data.get("results") if isinstance(data, dict) else []
        works = [self._normalize(w) for w in results or [] if isinstance(w, dict)]
        count = int(data.get("meta", {}).get("count", 0) or 0) if isinstance(data, dict) else 0
        return works, len(works) < count, []


class CrossrefProvider:
    name = "crossref"

    def __init__(self, cfg: AgentTopConfig) -> None:
        sc = cfg.research.scholarly
        self.base = sc.crossref_base_url.rstrip("/")
        self.timeout = sc.timeout_s
        self.mailto = sc.mailto

    async def _json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        if self.mailto:
            params = {**params, "mailto": self.mailto}
        headers = {"User-Agent": "DeepResearchBot/0.1 (scholarly metadata)"}
        async with httpx.AsyncClient(timeout=self.timeout, headers=headers) as client:
            resp = await client.get(self.base + path, params=params)
            resp.raise_for_status()
            return resp.json()

    def _normalize(self, msg: dict[str, Any]) -> ScholarlyWork:
        doi = normalize_doi(str(msg.get("DOI") or ""))
        titles = msg.get("title") if isinstance(msg.get("title"), list) else []
        title = str(titles[0] if titles else msg.get("title") or "")
        authors = []
        for a in msg.get("author") or []:
            if not isinstance(a, dict):
                continue
            name = " ".join(
                str(x) for x in (a.get("given"), a.get("family")) if x
            ).strip() or str(a.get("name") or "")
            if name:
                authors.append(name)
        year = None
        for key in ("published-print", "published-online", "issued", "created"):
            raw_part = msg.get(key)
            part: dict[str, Any] = raw_part if isinstance(raw_part, dict) else {}
            raw_dates = part.get("date-parts")
            dates: list[Any] = raw_dates if isinstance(raw_dates, list) else []
            if dates and isinstance(dates[0], list) and dates[0]:
                try:
                    year = int(dates[0][0])
                    break
                except (TypeError, ValueError):
                    pass
        containers = msg.get("container-title") if isinstance(msg.get("container-title"), list) else []
        venue = str(containers[0] if containers else "")
        refs = []
        for ref in msg.get("reference") or []:
            if not isinstance(ref, dict):
                continue
            rd = normalize_doi(str(ref.get("DOI") or ""))
            if rd:
                refs.append("doi:" + rd)
        pub_type = str(msg.get("type") or "")
        raw_update = msg.get("update-to")
        update_to: list[Any] = raw_update if isinstance(raw_update, list) else []
        raw_relation = msg.get("relation")
        relation: dict[str, Any] = raw_relation if isinstance(raw_relation, dict) else {}
        retracted = pub_type == "retraction" or bool(relation.get("is-retracted-by"))
        correction = pub_type == "correction" or any(
            isinstance(u, dict) and str(u.get("type") or "").lower() == "correction"
            for u in update_to
        )
        for u in update_to:
            if isinstance(u, dict) and str(u.get("type") or "").lower() == "retraction":
                retracted = True
        abstract = _strip_jats(str(msg.get("abstract") or ""))
        url = str(msg.get("URL") or (f"https://doi.org/{doi}" if doi else ""))
        return ScholarlyWork(
            canonical_id="doi:" + doi if doi else "",
            title=title,
            authors=authors,
            year=year,
            venue=venue,
            abstract=abstract,
            publication_type=pub_type,
            cited_by_count=msg.get("is-referenced-by-count")
            if isinstance(msg.get("is-referenced-by-count"), int)
            else None,
            doi=doi,
            url=url,
            references=refs,
            retracted=retracted,
            correction=correction,
            retraction_status="retracted" if retracted else ("corrected" if correction else ""),
            providers=["crossref"],
        )

    async def search(
        self,
        query: str,
        *,
        limit: int = 10,
        offset: int = 0,
        from_year: int | None = None,
        to_year: int | None = None,
        sort: str = "relevance",
        venue: str | None = None,
    ) -> tuple[list[ScholarlyWork], bool, list[str], int]:
        params: dict[str, Any] = {"query": query, "rows": limit, "offset": offset}
        filters = []
        if from_year is not None:
            filters.append(f"from-pub-date:{from_year}-01-01")
        if to_year is not None:
            filters.append(f"until-pub-date:{to_year}-12-31")
        if filters:
            params["filter"] = ",".join(filters)
        unsupported: list[str] = []
        if sort == "relevance":
            params["sort"] = "relevance"
        elif sort == "date":
            params["sort"] = "published"
        else:
            unsupported.append("sort")
        if venue:
            unsupported.append("venue")
        data = await self._json("/works", params)
        message = data.get("message") if isinstance(data, dict) else {}
        items = message.get("items") if isinstance(message, dict) else []
        works = [self._normalize(w) for w in items or [] if isinstance(w, dict)]
        total = int(message.get("total-results", 0) or 0) if isinstance(message, dict) else 0
        returned_end = offset + len(works)
        return works, returned_end < total, unsupported, returned_end

    async def get(self, identifier: str) -> ScholarlyWork | None:
        ident = identifier.strip()
        if ident.startswith("doi:"):
            ident = ident.split(":", 1)[1]
        if ident.startswith("https://doi.org/"):
            ident = ident.split("doi.org/", 1)[1]
        try:
            data = await self._json("/works/" + quote(ident, safe="/"), {})
            msg = data.get("message") if isinstance(data, dict) else None
            return self._normalize(msg) if isinstance(msg, dict) else None
        except Exception as exc:
            logger.debug("Crossref get %r failed: %s", identifier, exc)
            return None

    async def references(self, identifier: str, limit: int = 20) -> tuple[list[ScholarlyWork], bool, list[str]]:
        work = await self.get(identifier)
        if work is None:
            return [], False, ["backward references unavailable: work not resolved"]
        works: list[ScholarlyWork] = []
        for ref in work.references[:limit]:
            if not ref.startswith("doi:"):
                continue
            got = await self.get(ref)
            if got is not None:
                works.append(got)
        return works, len(work.references) > limit, []

    async def forward_citations(self, identifier: str, limit: int = 20) -> tuple[list[ScholarlyWork], bool, list[str]]:
        return [], False, ["Crossref forward citation links are unsupported; use OpenAlex"]


class ScholarlyService:
    """Merges OpenAlex + Crossref and caches normalized provider results."""

    def __init__(self, config: AgentTopConfig) -> None:
        self.providers = [OpenAlexProvider(config), CrossrefProvider(config)]
        self.ttl = config.research.scholarly.cache_ttl_hours * 3600
        self._cache: dict[str, tuple[float, Any]] = {}
        self._lock = asyncio.Lock()

    async def _cached(self, key: str, factory):
        now = time.monotonic()
        async with self._lock:
            hit = self._cache.get(key)
            if hit and hit[0] > now:
                return hit[1]
        value = await factory()
        async with self._lock:
            self._cache[key] = (now + self.ttl, value)
        return value

    def _merge(self, works: list[ScholarlyWork]) -> list[ScholarlyWork]:
        merged: dict[str, ScholarlyWork] = {}
        for work in works:
            key = canonical_key(work)
            if not key or key == "url:":
                continue
            if key in merged:
                merged[key] = merge_work(merged[key], work)
            else:
                merged[key] = work
        return list(merged.values())

    async def search(
        self,
        query: str,
        *,
        limit: int = 10,
        offset: int = 0,
        from_year: int | None = None,
        to_year: int | None = None,
        sort: str = "relevance",
        venue: str | None = None,
    ) -> tuple[list[ScholarlyWork], bool, list[str], list[str], int]:
        key = json.dumps([query, limit, offset, from_year, to_year, sort, venue], sort_keys=True)
        limit = max(1, limit)
        offset = max(0, offset)

        async def _run():
            # Fetch a growing prefix from every provider, then interleave before
            # dedupe.  Limiting only after provider-ordered concatenation would
            # let the first provider fill the page forever and discard every
            # unique result from the second; advancing by the provider cursor
            # would also skip merged duplicates.  A stable interleaved prefix
            # lets an integer offset address the merged stream without gaps.
            window = offset + limit
            results = await asyncio.gather(
                *[
                    p.search(
                        query,
                        limit=window,
                        offset=0,
                        from_year=from_year,
                        to_year=to_year,
                        sort=sort,
                        venue=venue,
                    )
                    for p in self.providers
                ],
                return_exceptions=True,
            )
            provider_lists: list[list[ScholarlyWork]] = []
            has_more = False
            unsupported: list[str] = []
            used: list[str] = []
            for provider, result in zip(self.providers, results, strict=True):
                if isinstance(result, Exception):
                    logger.debug("scholarly provider %s failed: %s", provider.name, result)
                    continue
                pworks, pm, pu, _pnext = result
                provider_lists.append(pworks)
                has_more = has_more or pm
                unsupported.extend(pu)
                used.append(provider.name)
            interleaved: list[ScholarlyWork] = []
            for index in range(max((len(items) for items in provider_lists), default=0)):
                for items in provider_lists:
                    if index < len(items):
                        interleaved.append(items[index])
            merged = self._merge(interleaved)
            page = merged[offset : offset + limit]
            next_offset = offset + len(page)
            if not page and has_more:
                # A provider may have returned fewer rows than requested while
                # still reporting more matches. Advance to the requested window
                # so a caller cannot spin forever on the same empty page.
                next_offset = max(next_offset, window)
            return (
                page,
                has_more or len(merged) > offset + len(page),
                list(dict.fromkeys(unsupported)),
                used,
                next_offset,
            )

        return await self._cached(key, _run)

    async def get(self, identifier: str) -> ScholarlyWork | None:
        key = "get:" + identifier.strip().lower()

        async def _run():
            results = await asyncio.gather(
                *[p.get(identifier) for p in self.providers], return_exceptions=True
            )
            works = [r for r in results if isinstance(r, ScholarlyWork)]
            merged = self._merge(works)
            return merged[0] if merged else None

        return await self._cached(key, _run)

    async def references(self, identifier: str, limit: int = 20) -> tuple[list[ScholarlyWork], bool, list[str]]:
        key = f"refs:{identifier.lower()}:{limit}"

        async def _run():
            results = await asyncio.gather(
                *[p.references(identifier, limit=limit) for p in self.providers],
                return_exceptions=True,
            )
            works: list[ScholarlyWork] = []
            has_more = False
            notes: list[str] = []
            for r in results:
                if isinstance(r, Exception):
                    continue
                pw, pm, pu = r
                works.extend(pw)
                has_more = has_more or pm
                notes.extend(pu)
            return self._merge(works)[:limit], has_more, list(dict.fromkeys(notes))

        return await self._cached(key, _run)

    async def forward_citations(self, identifier: str, limit: int = 20) -> tuple[list[ScholarlyWork], bool, list[str]]:
        key = f"forward:{identifier.lower()}:{limit}"
        openalex = self.providers[0]

        async def _run():
            works, has_more, notes = await openalex.forward_citations(identifier, limit=limit)
            return self._merge(works)[:limit], has_more, notes

        return await self._cached(key, _run)


__all__ = [
    "CrossrefProvider",
    "OpenAlexProvider",
    "ScholarlyService",
    "ScholarlyWork",
    "canonical_key",
    "merge_work",
    "normalize_doi",
]
