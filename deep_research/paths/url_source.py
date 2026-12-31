"""url_source path — analyze a single URL provided in the user's query.

P2.5: implemented.
Flow:
  1. classify_url(url) -> arxiv | pdf | html
  2. fetch the source via the appropriate tool:
     - arxiv: arxiv_resolve_id -> get metadata
              arxiv_download_pdf -> local path
              pdf_extract_text + (later: pdf_render_pages + VLM)
     - pdf:   download via httpx (FastPDF-downloader helper inside pdf tool)
              pdf_extract_text + vision
     - html:  fetch_page (httpx + trafilatura); browser fallback if low-yield
  3. analyze_source LLM call -> SourceAnalysis (summary, key_claims, follow_ups, gaps)
  4. If user query asks for critique/gaps -> fan into paths.deep with follow-ups
  5. Build the Markdown report from SourceAnalysis (+ mixed-in deep report if follow-up)
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path

import httpx

from deep_research.config import AgentTopConfig, LLMRole
from deep_research.library.render_archive import archive_html_source
from deep_research.library.writer import LibraryWriter, NullLibraryWriter
from deep_research.llm.router import LLMRouter
from deep_research.llm.tool_loop import ToolRegistry
from deep_research.nodes.analyze_source import analyze as analyze_source_node
from deep_research.progress import ProgressReporter, ensure_reporter
from deep_research.state import BLOCKED_PREFIX, BlockedSource, Citation, Report
from deep_research.tools.fetch_page import (
    _annotate_archived,
    _is_archive_url,
    _wayback_url,
    detect_challenge_vendor,
)
from deep_research.tools.pdf_utils import parse_pdf_path, parse_rendered_pages
from deep_research.tools.url_classifier import (
    UrlType,
    classify_url,
    extract_arxiv_id,
)
from deep_research.tools.url_policy import (
    URLPolicyError,
    make_policy_transport,
    validate_public_url,
)

logger = logging.getLogger(__name__)


_DEFAULT_TRIGGER_PHRASES = [
    "gaps",
    "what's missing",
    "what is missing",
    "omitted",
    "not mentioned",
    "limitation",
    "limitations",
    "shortcoming",
    "shortcomings",
    "weakness",
    "weaknesses",
    "flaw",
    "flaws",
    "counterexample",
    "counterexamples",
    "refute",
    "refutation",
    "disprove",
    "verify",
    "validate",
    "falsify",
    "check the claims",
    "fact-check",
    "fact check",
    "comparison",
    "compare to",
]


def query_asks_for_follow_up(query: str, custom_phrases: list[str] | None = None) -> bool:
    """Conservative heuristic. True if the query asks for critique / gaps / verification."""
    if not query:
        return False
    q = query.lower()
    phrases = list(_DEFAULT_TRIGGER_PHRASES) + (custom_phrases or [])
    return any(p in q for p in phrases)


async def _fetch_arxiv_source(
    arxiv_id: str,
    tools: ToolRegistry,
    *,
    render_pages: bool = False,
    max_pages: int = 25,
    writer: LibraryWriter | NullLibraryWriter | None = None,
    run_id: str = "",
) -> tuple[str, str, list[Citation], list[str]]:
    """Resolve + download + extract text of an arxiv paper.

    Returns (content_text, paper_title, citations, page_image_data_urls).
    When `render_pages=True` and `pdf_render_pages` is registered, also returns
    VLM-ready JPEG data URLs for the first `max_pages` pages.
    """
    if "arxiv_resolve" not in tools.names():
        return ("(arxiv tool not registered)", "", [], [])
    meta_res = await tools.call("arxiv_resolve", {"arxiv_id": arxiv_id})
    title = ""
    cit: Citation | None = None
    if meta_res.citations:
        cit = meta_res.citations[0]
        title = cit.title

    text = ""
    page_urls: list[str] = []
    pdf_path: str | None = None
    if "arxiv_download_pdf" in tools.names():
        dl = await tools.call("arxiv_download_pdf", {"arxiv_id": arxiv_id})
        if dl.error is None:
            pdf_path = parse_pdf_path(dl.content)
            if pdf_path and "pdf_extract_text" in tools.names():
                extract = await tools.call("pdf_extract_text", {"file_path": pdf_path})
                text = extract.content
            if pdf_path and render_pages and "pdf_render_pages" in tools.names():
                render = await tools.call(
                    "pdf_render_pages", {"file_path": pdf_path, "max_pages": max_pages}
                )
                page_urls = parse_rendered_pages(render)
    if not text:
        text = meta_res.content  # at least show meta as fallback content
    citations = list(meta_res.citations)

    # Archive PDF in library if writer is configured
    if isinstance(writer, LibraryWriter) and pdf_path and run_id:
        await writer.archive_pdf(
            Path(pdf_path),
            arxiv_id=arxiv_id,
            source_url=f"https://arxiv.org/abs/{arxiv_id}",
            title=title,
            source_type="arxiv",
        )

    return (text, title, citations, page_urls)


async def _fetch_pdf_source(
    url: str,
    tools: ToolRegistry,
    *,
    render_pages: bool = False,
    max_pages: int = 25,
    writer: LibraryWriter | NullLibraryWriter | None = None,
    run_id: str = "",
    pdf_cache_dir: str | None = None,
    archive_fallback: bool = True,
    size_limit_mb: float | None = None,
) -> tuple[str, list[Citation], list[str]]:
    """Download a PDF from a direct URL and extract text via the pdf tool.

    Returns (content_text, citations, page_image_data_urls). When
    `render_pages=True` and `pdf_render_pages` is registered, also returns
    VLM-ready JPEG data URLs for the first `max_pages` pages.
    """
    download_result, archive_url = await _download_pdf_to_cache(
        url,
        pdf_cache_dir,
        archive_fallback=archive_fallback,
        size_limit_mb=size_limit_mb,
    )
    if isinstance(download_result, str):
        # Download failed — pdf_path is an error message
        return (download_result, [], [])
    pdf_path = download_result

    text = ""
    page_urls: list[str] = []
    if "pdf_extract_text" in tools.names():
        extract = await tools.call("pdf_extract_text", {"file_path": str(pdf_path)})
        text = extract.content
    if render_pages and "pdf_render_pages" in tools.names():
        render = await tools.call(
            "pdf_render_pages", {"file_path": str(pdf_path), "max_pages": max_pages}
        )
        page_urls = parse_rendered_pages(render)
    if not text:
        # Not an error: the PDF downloaded but text extraction is unavailable.
        # This is a partial success — if vision pages were rendered they can
        # still carry the analysis. Must NOT start with "(" (the error sentinel
        # used by `is_fetch_failure`), or it would be misclassified as a fetch
        # failure and the paper would never be analyzed.
        text = "[PDF text extraction unavailable — vision pages (if any) carry the analysis]"
    if archive_url and text.strip():
        text = _annotate_archived(text, url)

    cit = Citation(
        url=archive_url or url,
        title=f"PDF archive of {url[:80]}" if archive_url else f"PDF from {url[:80]}",
        snippet=text[:200],
        source_type="pdf",
        confidence_score=0.5 if archive_url else 0.7,
    )

    # Archive PDF in library if writer is configured
    if isinstance(writer, LibraryWriter) and run_id:
        await writer.archive_pdf(
            Path(pdf_path),
            source_url=url,
            title=cit.title,
            source_type="pdf",
        )

    return (text, [cit], page_urls)


def _pdf_cache_hit(tmp_dir: Path, tmp_pdf: Path) -> bool:
    """Sync: ensure the cache dir exists and report whether a non-empty PDF is
    already cached. Run via asyncio.to_thread (blocking disk I/O)."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return tmp_pdf.exists() and tmp_pdf.stat().st_size > 1024


async def _download_pdf_to_cache(
    url: str,
    cache_dir: str | None = None,
    archive_fallback: bool = True,
    size_limit_mb: float | None = None,
) -> tuple[str | Path, str | None]:
    """Download a PDF from URL to a tmp cache.

    Returns ``(Path, None)`` on success, ``(error_string, None)`` on failure,
    or ``(Path, archive_url)`` when the download was rescued from the Wayback
    Machine (the snapshot URL is returned so callers can cite it).

    Caches by URL digest so repeat calls during the same run don't re-download.
    Uses `cache_dir` if provided, otherwise falls back to ~/.cache/deep_research/pdfs.
    """
    import hashlib
    import os

    digest = hashlib.sha256(url.encode()).hexdigest()[:16]
    default_cache = Path(os.path.expanduser("~/.cache/deep_research/pdfs"))
    tmp_dir = Path(cache_dir).resolve() if cache_dir else default_cache
    tmp_pdf = tmp_dir / f"{digest}.pdf"
    try:
        await validate_public_url(url)
    except URLPolicyError as exc:
        return f"(URL_POLICY: {exc})", None
    # Disk ops are blocking — run them off the event loop.
    if await asyncio.to_thread(_pdf_cache_hit, tmp_dir, tmp_pdf):
        return tmp_pdf, None
    try:
        async with httpx.AsyncClient(
            timeout=60.0,
            follow_redirects=False,
            transport=make_policy_transport(),
        ) as c:
            resp = await _public_redirect_get(c, url)
            resp.raise_for_status()
        if size_limit_mb and len(resp.content) > size_limit_mb * 1024 * 1024:
            return (
                f"(PDF exceeds configured size limit: {len(resp.content)} bytes > "
                f"{size_limit_mb:.1f} MB)",
                None,
            )
        if not resp.content.startswith(b"%PDF-") or b"%%EOF" not in resp.content:
            return f"(download from {url} is not a valid PDF: missing header/trailer)", None
        tmp_dir.mkdir(parents=True, exist_ok=True)
        import tempfile

        fd, tmp = tempfile.mkstemp(dir=str(tmp_dir), suffix=".pdf.tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(resp.content)
            os.replace(tmp, tmp_pdf)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return tmp_pdf, None
    except httpx.HTTPStatusError as e:
        if archive_fallback and not _is_archive_url(url):
            archive_url = await _download_archived_pdf(url, tmp_pdf, size_limit_mb)
            if archive_url is not None:
                return tmp_pdf, archive_url
        status = e.response.status_code
        vendor = detect_challenge_vendor(e.response.text or "")
        if vendor is not None and status in (403, 429):
            return f"{BLOCKED_PREFIX}bot_detection:{vendor} ({status})", None
        if status == 429:
            return f"{BLOCKED_PREFIX}rate_limited (429)", None
        if status == 404:
            return f"{BLOCKED_PREFIX}not_found (404)", None
        return f"{BLOCKED_PREFIX}http_error ({status})", None
    except Exception as e:
        return f"(failed to download PDF: {type(e).__name__}: {e})", None


async def _download_archived_pdf(
    url: str, tmp_pdf: Path, size_limit_mb: float | None = None
) -> str | None:
    """Fetch *url*'s latest Wayback snapshot as a PDF.

    Saves the bytes to *tmp_pdf* and returns the concrete snapshot URL when
    the capture is a real PDF; returns None otherwise (no capture, HTML
    snapshot, oversized capture, or archive.org itself failing).
    """
    import os

    import httpx

    wayback_url = _wayback_url(url)
    try:
        async with httpx.AsyncClient(
            timeout=60.0,
            follow_redirects=False,
            transport=make_policy_transport(),
        ) as c:
            wr = await _public_redirect_get(c, wayback_url)
            wr.raise_for_status()
            if not wr.content.startswith(b"%PDF-") or b"%%EOF" not in wr.content:
                return None
            if size_limit_mb and len(wr.content) > size_limit_mb * 1024 * 1024:
                return None
            import tempfile

            tmp_pdf.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(tmp_pdf.parent), suffix=".pdf.tmp")
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(wr.content)
                os.replace(tmp, tmp_pdf)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            return str(wr.url)
    except Exception:
        return None


async def _public_redirect_get(client: httpx.AsyncClient, url: str) -> httpx.Response:
    """GET with manual redirects; every hop must satisfy the shared policy."""
    from urllib.parse import urljoin

    current = url
    for hop in range(6):
        await validate_public_url(current)
        resp = await client.get(current)
        if resp.is_redirect:
            if hop >= 5:
                raise URLPolicyError("too many redirects")
            location = resp.headers.get("location")
            if not location:
                raise URLPolicyError("redirect has no Location")
            current = urljoin(current, location)
            continue
        return resp
    raise URLPolicyError("too many redirects")


async def _fetch_html_source(
    url: str,
    tools: ToolRegistry,
    config: AgentTopConfig,
    writer: LibraryWriter | NullLibraryWriter | None = None,
    run_id: str = "",
) -> tuple[str, list[Citation], str]:
    """Fetch an HTML page via fetch_page.

    Browser fallback for low-yield JS-heavy pages is handled inside
    `tools/fetch_page.py` itself (P4) so both url_source AND the deep-path
    researcher benefit uniformly. No fallback logic here.
    """
    if "fetch_page" not in tools.names():
        return ("(fetch_page tool not registered)", [], "")
    res = await tools.call("fetch_page", {"url": url})

    # Archive the ORIGINAL HTML (not extracted text) in the library if a
    # writer is configured. Wayback/Firecrawl rescues only have text.
    if isinstance(writer, LibraryWriter) and res.content and run_id:
        await archive_html_source(
            url, res.raw_html or res.content, tools=tools, config=config, writer=writer
        )

    return (res.content, list(res.citations), res.error or "")


def is_fetch_failure(
    content_text: str,
    fetch_error: str,
    page_image_data_urls: list[str],
) -> bool:
    """Whether fetched content represents a genuine failure rather than a
    partial success.

    A PDF that downloaded but whose text extraction is unavailable is still
    analyzable via the vision path when page images were rendered, so it is
    NOT a failure in that case. Error-sentinel content (``BLOCKED:``/``HTTP``/
    ``(`` prefixed) is a real failure unless vision pages can carry the
    analysis.
    """
    if fetch_error or not content_text:
        return True
    if content_text.startswith((BLOCKED_PREFIX, "HTTP", "(")):
        return not page_image_data_urls
    return False


class FetchedSource:
    """Result of classify + fetch + archive for a single source URL.

    Shared by the `url_source` path and the attach-source flow so both reuse
    the exact same fetch/archive pipeline.
    """

    __slots__ = (
        "artifact_id",
        "arxiv_id",
        "citations",
        "content_text",
        "fetch_error",
        "page_image_data_urls",
        "url",
        "url_type",
    )

    def __init__(
        self,
        *,
        url: str,
        url_type: UrlType,
        arxiv_id: str | None,
        content_text: str,
        citations: list[Citation],
        fetch_error: str,
        page_image_data_urls: list[str],
        artifact_id: str = "",
    ) -> None:
        self.url = url
        self.url_type = url_type
        self.arxiv_id = arxiv_id
        self.content_text = content_text
        self.citations = citations
        self.fetch_error = fetch_error
        self.page_image_data_urls = page_image_data_urls
        self.artifact_id = artifact_id


async def fetch_source(
    url: str,
    tools: ToolRegistry,
    config: AgentTopConfig,
    *,
    writer: LibraryWriter | NullLibraryWriter | None = None,
    run_id: str = "",
) -> FetchedSource:
    """Classify, fetch, and archive a single source URL.

    Dispatches to the module-global `_fetch_*` helpers (kept so the existing
    url_source tests can monkeypatch them). Returns a `FetchedSource` with the
    archived artifact_id resolved from the library when a writer is active.
    """
    url_type = await classify_url(url, head_probe_timeout_s=config.url_source.head_probe_timeout_s)
    if url_type.value not in config.url_source.allowed_url_types:
        return FetchedSource(
            url=url,
            url_type=url_type,
            arxiv_id=None,
            content_text="",
            citations=[],
            fetch_error=f"URL type {url_type.value!r} is not enabled in url_source.allowed_url_types",
            page_image_data_urls=[],
        )
    arxiv_id = extract_arxiv_id(url) if url_type == UrlType.arxiv else None
    render_pdf = config.pdf_vision.enabled
    max_pdf_pages = 25

    citations: list[Citation] = []
    content_text = ""
    fetch_error = ""
    page_image_data_urls: list[str] = []

    if url_type == UrlType.arxiv and arxiv_id:
        content_text, _title, citations, page_image_data_urls = await _fetch_arxiv_source(
            arxiv_id,
            tools,
            render_pages=render_pdf,
            max_pages=max_pdf_pages,
            writer=writer,
            run_id=run_id,
        )
    elif url_type == UrlType.pdf:
        content_text, citations, page_image_data_urls = await _fetch_pdf_source(
            url,
            tools,
            render_pages=render_pdf,
            max_pages=max_pdf_pages,
            writer=writer,
            run_id=run_id,
            pdf_cache_dir=config.arxiv.pdf_cache_dir,
            archive_fallback=config.fetch_page.archive_org_fallback,
            size_limit_mb=config.url_source.fetch_pdf_size_limit_mb,
        )
    elif url_type == UrlType.html:
        content_text, citations, fetch_error = await _fetch_html_source(
            url,
            tools,
            config,
            writer=writer,
            run_id=run_id,
        )
    else:
        fetch_error = f"unsupported URL type: {url_type.value}"

    artifact_id = ""
    if isinstance(writer, LibraryWriter) and run_id:
        artifact_id = await _source_artifact_id(writer, url_type, arxiv_id, url)

    return FetchedSource(
        url=url,
        url_type=url_type,
        arxiv_id=arxiv_id,
        content_text=content_text,
        citations=citations,
        fetch_error=fetch_error,
        page_image_data_urls=page_image_data_urls,
        artifact_id=artifact_id,
    )


async def _source_artifact_id(
    writer: LibraryWriter,
    url_type: UrlType,
    arxiv_id: str | None,
    url: str,
) -> str:
    """Resolve the archived artifact_id for a fetched source, if any.

    Mirrors the lookup in `fetch_source`: arxiv sources are keyed by arxiv_id
    (version-stripped), everything else by source_url.
    """
    try:
        art = None
        if url_type == UrlType.arxiv and arxiv_id:
            art = await writer.storage.find_artifact_by_arxiv_id(arxiv_id)
            if art is None:
                from deep_research.util import strip_arxiv_version

                art = await writer.storage.find_artifact_by_arxiv_id(strip_arxiv_version(arxiv_id))
        if art is None:
            art = await writer.storage.find_artifact_by_url(url)
        return art.artifact_id if art is not None else ""
    except Exception as e:
        logger.warning("artifact lookup for source failed: %s", e)
        return ""


def _render_analysis_markdown(
    url: str,
    source_type: str,
    analysis,
    query: str | None,
) -> str:
    """Render a SourceAnalysis into a readable Markdown report."""
    parts: list[str] = []
    parts.append("# Source Analysis\n")
    parts.append(f"**Source:** [{url}]({url})\n")
    parts.append(f"**Detected type:** `{source_type}`\n")
    if analysis.title:
        parts.append(f"**Title:** {analysis.title}\n")
    if query:
        parts.append(f"**Query context:** {query}\n")
    parts.append(f"\n## Summary\n\n{analysis.summary}\n")
    if analysis.key_claims:
        parts.append("\n## Key Claims\n")
        for i, c in enumerate(analysis.key_claims, start=1):
            claim = c.get("claim", "") if isinstance(c, dict) else str(c)
            ev = c.get("evidence", "") if isinstance(c, dict) else ""
            loc = c.get("page_or_section", "") if isinstance(c, dict) else ""
            line = f"{i}. **{claim}**"
            if loc:
                line += f"  _({loc})_"
            if ev:
                line += f"\n   Evidence: {ev}"
            parts.append(line + "\n")
    if analysis.methodology:
        parts.append(f"\n## Methodology\n\n{analysis.methodology}\n")
    if analysis.limitations:
        parts.append("\n## Limitations\n")
        for lim in analysis.limitations:
            parts.append(f"- {lim}")
        parts.append("")
    if analysis.relevance_to_query:
        parts.append(f"\n## Relevance to Query\n\n{analysis.relevance_to_query}\n")
    if analysis.relevance_score is not None:
        parts.append(f"\n**Relevance score:** {analysis.relevance_score:.2f} / 1.00\n")
    if analysis.gaps:
        parts.append("\n## Identified Gaps\n")
        for g in analysis.gaps:
            parts.append(f"- {g}")
        parts.append("")
    if analysis.follow_ups:
        parts.append("\n## Follow-up Research Suggestions\n")
        for fu in analysis.follow_ups:
            topic = fu.get("topic", "") if isinstance(fu, dict) else str(fu)
            why = fu.get("why", "") if isinstance(fu, dict) else ""
            parts.append(f"- **{topic}**")
            if why:
                parts.append(f"  _{why}_")
        parts.append("")
    return "\n".join(parts)


async def url_source(
    url: str,
    query: str,
    router: LLMRouter,
    tools: ToolRegistry,
    config: AgentTopConfig,
    progress: ProgressReporter | None = None,
    writer: LibraryWriter | NullLibraryWriter | None = None,
    run_id: str = "",
) -> Report:
    """Execute the url_source path."""
    reporter: ProgressReporter = ensure_reporter(progress)
    reporter.phase("url.classify", url[:80])
    url_type = await classify_url(url, head_probe_timeout_s=config.url_source.head_probe_timeout_s)
    if url_type.value not in {"arxiv", "pdf", "html"}:
        return Report(
            markdown=f"# Error\n\nUnsupported URL type for `{url}` ({url_type.value}).",
            path="unclear",
            classifier_rationale=f"URL unclassifiable: {url_type.value}",
            created_at=datetime.now(UTC),
            query=query,
        )
    if url_type.value not in config.url_source.allowed_url_types:
        return Report(
            markdown=f"# Error\n\nURL type `{url_type.value}` is not enabled in config.",
            path="unclear",
            classifier_rationale=f"URL type not allowed: {url_type.value}",
            created_at=datetime.now(UTC),
            query=query,
        )
    arxiv_id = extract_arxiv_id(url) if url_type == UrlType.arxiv else None
    wants_follow_up = config.url_source.auto_follow_up or query_asks_for_follow_up(
        query, config.url_source.follow_up_trigger_phrases
    )
    reporter.step(
        "url.classify",
        f"type={url_type.value} arxiv_id={arxiv_id or '-'} followup={wants_follow_up}",
    )

    # Fetch content + initial citation(s)
    citations: list[Citation] = []
    content_text = ""
    fetch_error = ""
    page_image_data_urls: list[str] = []
    render_pdf = config.pdf_vision.enabled
    max_pdf_pages = 25

    if url_type == UrlType.arxiv and arxiv_id:
        reporter.phase("url.fetch", f"arxiv:{arxiv_id}")
        content_text, _title, citations, page_image_data_urls = await _fetch_arxiv_source(
            arxiv_id,
            tools,
            render_pages=render_pdf,
            max_pages=max_pdf_pages,
            writer=writer,
            run_id=run_id,
        )
    elif url_type == UrlType.pdf:
        reporter.phase("url.fetch", f"pdf download: {url[:80]}")
        content_text, citations, page_image_data_urls = await _fetch_pdf_source(
            url,
            tools,
            render_pages=render_pdf,
            max_pages=max_pdf_pages,
            writer=writer,
            run_id=run_id,
            pdf_cache_dir=config.arxiv.pdf_cache_dir,
            archive_fallback=config.fetch_page.archive_org_fallback,
            size_limit_mb=config.url_source.fetch_pdf_size_limit_mb,
        )
    elif url_type == UrlType.html:
        reporter.phase("url.fetch", f"html: {url[:80]}")
        content_text, citations, fetch_error = await _fetch_html_source(
            url,
            tools,
            config,
            writer=writer,
            run_id=run_id,
        )
    else:
        return Report(
            markdown=f"# Error\n\nUnsupported URL type for `{url}` ({url_type.value}).",
            path="unclear",
            classifier_rationale=f"URL unclassifiable: {url_type.value}",
            created_at=datetime.now(UTC),
            query=query,
        )
    reporter.step(
        "url.fetch", f"{len(content_text)} chars; {len(page_image_data_urls)} vision pages"
    )

    reason = fetch_error or content_text or ""
    if is_fetch_failure(content_text, fetch_error, page_image_data_urls):
        # If fetch failed, report it but don't try to analyze
        reporter.phase("url.fetch.failed", reason[:80])
        if reason.startswith(BLOCKED_PREFIX):
            md = (
                "# Source Blocked\n\n"
                f"**URL:** {url}\n\n"
                f"**Reason:** `{reason}`\n\n"
                "This source could not be retrieved automatically — it appears to be "
                "protected by bot detection, rate limiting, or returned a fetch error. "
                "It was skipped rather than circumvented; you can fetch it manually "
                "if needed.\n"
            )
            return Report(
                markdown=md,
                citations=citations,
                blocked_sources=[BlockedSource(url=url, reason=reason)],
                path="url_source",
                classifier_rationale=(
                    f"URL detected ({url_type.value}); source blocked/fetch error"
                ),
                created_at=datetime.now(UTC),
                query=query,
            )
        md = (
            f"# Source Fetch Failed\n\n"
            f"**URL:** {url}\n\n"
            f"**Detected type:** `{url_type.value}`\n\n"
            f"**Fetch result:**\n\n```\n{reason[:2000]}\n```\n"
        )
        return Report(
            markdown=md,
            citations=citations,
            path="url_source",
            classifier_rationale=f"URL detected ({url_type.value}); fetch error encountered",
            created_at=datetime.now(UTC),
            query=query,
        )

    # LLM analysis call. If pdf_vision rendered pages, we attach them as
    # image_url content blocks so the VLM can read figures + tables.
    reporter.phase("url.analyze", f"{url_type.value}; vision_pages={len(page_image_data_urls)}")
    resolved = router.resolve(LLMRole.ANALYSIS, has_images=bool(page_image_data_urls))
    analysis = await analyze_source_node(
        url=url,
        source_type=url_type.value,
        content=content_text,
        user_query=query or "",
        client=resolved.client,
        model=resolved.model,
        page_image_data_urls=page_image_data_urls or None,
    )

    md = _render_analysis_markdown(url, url_type.value, analysis, query or None)

    # Persist the analysis row (with relevance_score) so the source is
    # FTS-searchable and rankable in the library, not just archived as bytes.
    if isinstance(writer, LibraryWriter) and run_id:
        artifact_id = await _source_artifact_id(writer, url_type, arxiv_id, url)
        if artifact_id:
            try:
                from deep_research.nodes.analyze_source import to_record_dict

                await writer.record_analysis(
                    artifact_id, to_record_dict(analysis), run_id, "analyze_source"
                )
            except Exception as e:
                logger.warning("url_source record_analysis failed: %s", e)

    # Optional follow-up: spawn deep path with the analysis gaps as planner seeds
    followup_md = ""
    followup_citations: list[Citation] = []
    if wants_follow_up and (analysis.gaps or analysis.follow_ups):
        reporter.phase(
            "url.followup", f"gaps={len(analysis.gaps)}; follow_ups={len(analysis.follow_ups)}"
        )
        followup_md, followup_citations = await _maybe_run_follow_up(
            analysis=analysis,
            original_url=url,
            user_query=query or "",
            router=router,
            tools=tools,
            config=config,
            progress=reporter,
            writer=writer,
            run_id=run_id,
        )
    else:
        reporter.phase("url.done", "no follow-up")

    # Merge follow-up citations into the main citation list
    all_citations = list(citations)
    if followup_citations:
        seen = {c.url for c in all_citations}
        for c in followup_citations:
            if c.url not in seen:
                all_citations.append(c)
                seen.add(c.url)

    return Report(
        markdown=md + "\n\n" + followup_md if followup_md else md,
        citations=all_citations,
        path="url_source_with_followup" if wants_follow_up else "url_source",
        classifier_rationale=f"URL detected; classified as {url_type.value}",
        created_at=datetime.now(UTC),
        query=query,
    )


async def _maybe_run_follow_up(
    analysis,
    original_url: str,
    user_query: str,
    router: LLMRouter,
    tools: ToolRegistry,
    config: AgentTopConfig,
    progress: ProgressReporter | None = None,
    writer: LibraryWriter | NullLibraryWriter | None = None,
    run_id: str = "",
) -> tuple[str, list[Citation]]:
    """Run deep-path follow-up research seeded from the analysis's gaps/follow_ups.
    Returns (markdown_section, follow_up_citations).
    """
    from deep_research.state import ClassifiedQuery, QueryPlan

    reporter: ProgressReporter = ensure_reporter(progress)
    sub_qs: list[dict] = []
    # Prefer `gaps`; fall back to follow_ups topics.
    for g in analysis.gaps:
        sub_qs.append({"question": g, "rationale": "gap surfaced by source analysis"})
    for fu in analysis.follow_ups:
        if isinstance(fu, dict):
            t = fu.get("topic", "")
            w = fu.get("why", "")
            if t:
                sub_qs.append({"question": t, "rationale": w})
    if not sub_qs:
        return ("", [])

    # Build a synthetic user query the deep planner can work from
    synthetic_query = (
        f"Following analysis of source {original_url}, "
        f"investigate the following gaps below using web + arxiv sources:\n"
        + "\n".join(f"- {sq['question']}" for sq in sub_qs)
    )

    # Hand off to deep path.
    from deep_research.paths.deep import deep_research as deep_path

    classified = ClassifiedQuery(
        path=QueryPlan.deep,
        rationale=f"Follow-up research spawned by url_source analysis of {original_url}",
        search_hint=user_query or synthetic_query,
    )
    # The follow-up is an optional enhancement to an already-completed source
    # analysis. A deep-path failure must never discard the successful base
    # report, so swallow it here and drop the follow-up section.
    try:
        followup_report: Report = await deep_path(
            classified,
            synthetic_query,
            router,
            tools,
            config,
            progress=progress,
            writer=writer,
            run_id=run_id,
        )
    except Exception as e:
        logger.warning(
            "follow-up deep research failed: %s: %s; dropping follow-up section",
            type(e).__name__,
            e,
        )
        return ("", [])

    if not followup_report.markdown:
        return ("", [])

    reporter.phase("url.followup.done", "follow-up research complete")
    return ("## Follow-up Research\n\n" + followup_report.markdown, followup_report.citations)


__all__ = [
    "FetchedSource",
    "fetch_source",
    "is_fetch_failure",
    "query_asks_for_follow_up",
    "url_source",
]
