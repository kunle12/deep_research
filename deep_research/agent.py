"""Deep Research Agent - public async entrypoint."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from deep_research.config import AgentTopConfig, LLMRole
from deep_research.library.citation_archive import archive_cited_pdf
from deep_research.library.writer import LibraryWriter, NullLibraryWriter
from deep_research.llm.router import LLMRouter
from deep_research.llm.tool_loop import ToolRegistry
from deep_research.nodes.auto_tag import auto_tag_report
from deep_research.nodes.glossarize import extract_glossary_from_report
from deep_research.progress import ProgressReporter, ensure_reporter
from deep_research.research.context import reset_research_context, set_research_context
from deep_research.research.runtime import (
    RunBudgetTracker,
    RunManifestBuilder,
    SourceStore,
    run_budget_from_config,
    safe_run_id,
)
from deep_research.research.source_store import SourceTrackingRegistry
from deep_research.state import (
    Citation,
    ClassifiedQuery,
    QueryPlan,
    Report,
)
from deep_research.tools import build_tool_registry
from deep_research.tools.url_detector import extract_first_url, strip_url_from_query
from deep_research.util import prompt_dir, strip_arxiv_version

logger = logging.getLogger(__name__)

PathOverride = Literal["quick", "deep", "academic", "url_source", "applied"]


async def run_research(
    query: str,
    config: AgentTopConfig,
    *,
    path_override: PathOverride | None = None,
    progress: ProgressReporter | None = None,
    run_id: str = "",
    persist: bool | None = None,
    profile: str | None = None,
    engine: str | None = None,
    owner: str = "",
) -> Report:
    """Top-level public entrypoint.

    `path_override` takes precedence over both classifier and URL detection.
    `progress` — when provided, the agent calls phase/step as it moves through routing.
    `persist` — controls personal-library archival. `None` keeps the historical
    behaviour (archive every path when `pdl.enabled`); `False` skips the writer,
    report row, glossary, auto-tagging, and cited-PDF archival entirely. The ROS 2
    integration passes `persist=False` for quick research so the answer is returned
    without a library record.
    """
    reporter: ProgressReporter = ensure_reporter(progress)
    run_id = run_id or uuid.uuid4().hex[:16]
    safe_run_id(run_id)
    effective_owner = owner.strip()
    if not effective_owner and config.pdl.auth.mode == "multi_user":
        # Per-user library roots are `<root>/users/<user_id>`; use that id as
        # the checkpoint/source-store namespace for CLI/web/microservice runs.
        candidate_owner = Path(config.pdl.root_dir).resolve().name
        try:
            safe_run_id(candidate_owner)
            effective_owner = candidate_owner
        except ValueError:
            effective_owner = ""
    selected_engine = engine or config.research.engine
    if selected_engine not in {"legacy", "verified"}:
        raise ValueError("engine must be 'legacy' or 'verified'")
    if profile is not None and profile not in {"auto", "general", "academic", "applied", "mixed"}:
        raise ValueError("profile must be auto|general|academic|applied|mixed")
    manifest_builder = RunManifestBuilder(
        run_id=run_id,
        engine=selected_engine,
        config=config,
        prompt_dir=prompt_dir(),
    )
    tracker = RunBudgetTracker(run_budget_from_config(config)) if selected_engine == "verified" else None

    # LibraryWriter setup (optional, based on config). `persist=False` is a hard
    # opt-out: no backend is opened and no placeholder report row is created.
    writer: LibraryWriter | NullLibraryWriter | None = None
    if config.pdl.enabled and persist is not False:
        backend = None
        try:
            from deep_research.library.storage import get_backend

            backend = await get_backend(config)
            writer = LibraryWriter(backend, config.pdl.root_dir)
            writer.set_run_id(run_id)
        except Exception as e:
            logger.warning(
                "PDL backend init failed: %s: %s; proceeding without library", type(e).__name__, e
            )
            if backend is not None:
                await backend.close()
            writer = None

    if not query or not query.strip():
        reporter.phase("error", "empty query")
        reporter.complete()
        if writer and isinstance(writer, LibraryWriter):
            await writer.storage.close()
        return Report(
            markdown="# Error\n\nEmpty query.",
            path="unclear",
            classifier_rationale="Empty query supplied.",
        )

    # Extract URL for url_source override (needs pre-check before async with)
    override_url: str | None = None
    override_remainder: str | None = None
    if path_override == "url_source":
        override_url = extract_first_url(query) or query.strip()
        override_remainder = (
            strip_url_from_query(query, override_url) if override_url != query.strip() else ""
        )
        if not override_url.startswith(("http://", "https://")):
            reporter.phase("error", "--url-source without URL")
            reporter.complete()
            if writer and isinstance(writer, LibraryWriter):
                await writer.storage.close()
            return Report(
                markdown=f"# Error\n\n`--url-source` requires a URL. Got: `{query!r}`.",
                path="unclear",
                classifier_rationale="--url-source override with non-URL query.",
            )

    # Context is installed only after validation/early returns, so the finally
    # below always owns its reset token in the task that created it.
    context_tokens = set_research_context(
        owner=effective_owner,
        engine=selected_engine,
        profile=profile or "",
        manifest=manifest_builder,
        budget=tracker,
    )
    try:
        # Create the `reports` row up-front so run-scoped rows (analyses,
        # citation_edges, tags, glossary) that reference `reports(run_id)`
        # satisfy their FK before research starts. `archive_report`
        # overwrites the placeholder fields at the end.
        if writer and isinstance(writer, LibraryWriter) and run_id:
            try:
                await writer.begin_report(run_id, query)
            except Exception as e:
                logger.warning("begin_report failed: %s: %s", type(e).__name__, e)

        # Single async with block for LLM router + tools — all routing happens inside
        store = SourceStore(
            config.research.source_store_dir, run_id, owner=effective_owner
        )
        async with LLMRouter(config.llm, budget=tracker) as router, _build_tools(config) as raw_tools:
            tools: ToolRegistry = SourceTrackingRegistry(raw_tools, store)  # type: ignore[assignment]
            source_records = getattr(tools, "records", {})
            report = await _route_and_dispatch(
                query,
                path_override,
                override_url,
                override_remainder,
                router,
                tools,
                config,
                reporter,
                writer,
                run_id,
            )
            # Resolve profile/models now; final manifest waits until all
            # post-processing LLM calls have been accounted for.
            try:
                from deep_research.research.planning import resolve_profile

                if not report.profile:
                    report.profile, _ = resolve_profile(
                        report.path, profile or None, config, report.classifier_rationale
                    )
                manifest_builder.set_engine(report.engine or "legacy")
            except Exception as exc:
                logger.warning("manifest preparation failed: %s", type(exc).__name__)
            report.sources = list(source_records.values())

            # Optional post-run pass: archive PDFs for citations that carry an
            # arXiv id (deep-path researchers cite papers without downloading
            # them, so the web UI would otherwise fall back to the upstream
            # link). Opt-in via pdl.archive_cited_arxiv_pdfs.
            if (
                config.pdl.enabled
                and config.pdl.archive_cited_arxiv_pdfs
                and isinstance(writer, LibraryWriter)
                and run_id
            ):
                try:
                    await _archive_cited_arxiv_pdfs(report, tools, writer, config, run_id)
                except Exception:
                    logger.warning("cited-arxiv-pdf archiving failed", exc_info=True)

            # P10.6: dedicated glossary extraction from report text. Skip when
            # persistence is disabled: there is no library to store the terms in.
            if report.markdown and writer is not None:
                try:
                    post = router.resolve(LLMRole.POST)
                    glossary_entries = await extract_glossary_from_report(
                        report.markdown,
                        post.client,
                        post.model,
                        writer,
                        run_id,
                    )
                    report.glossary_entries = glossary_entries
                except Exception as e:
                    # Post-processing must never discard a finished report.
                    logger.warning(
                        "glossary extraction failed: %s: %s; continuing without glossary",
                        type(e).__name__,
                        e,
                    )

            artifact_id = await _archive_report(
                report,
                writer,
                run_id,
                config_snapshot=manifest_builder.redacted_config_snapshot(),
            )
            if persist is False:
                # Explicit opt-out: a library record was intentionally not made.
                report.persisted = False
            elif writer and isinstance(writer, LibraryWriter) and run_id:
                report.artifact_id = artifact_id
                report.persisted = artifact_id is not None
            if artifact_id is None and writer and isinstance(writer, LibraryWriter) and run_id:
                # archive_report failed — don't leave a placeholder report row
                # (or run-scoped rows) that would misrepresent a broken run.
                try:
                    await writer.delete_report(run_id)
                except Exception as e:
                    logger.warning("failed-archive cleanup error: %s: %s", type(e).__name__, e)

            # P10.7: auto-tag the report artifact with topic tags
            if artifact_id:
                try:
                    post = router.resolve(LLMRole.POST)
                    await auto_tag_report(
                        query,
                        report.markdown,
                        artifact_id,
                        post.client,
                        post.model,
                        writer,
                        run_id,
                    )
                except Exception as e:
                    logger.warning(
                        "auto-tagging failed: %s: %s; continuing without tags",
                        type(e).__name__,
                        e,
                    )

            try:
                manifest_builder.set_models(getattr(router, "models_used", {}))
                report.manifest = manifest_builder.finish(
                    status="done",
                    usage=await tracker.snapshot() if tracker is not None else None,
                    source_count=len(source_records),
                    profile=report.profile or config.research.profile,
                    error="",
                )
            except Exception as exc:
                logger.warning("manifest finalization failed: %s", type(exc).__name__)

            reporter.complete()
    except BaseException:
        # Failed run — drop the placeholder report row (and any run-scoped
        # rows) so a broken/incomplete run leaves no trace, matching the
        # pre-fix behavior where no reports row existed on failure.
        if writer and isinstance(writer, LibraryWriter) and run_id:
            try:
                await writer.delete_report(run_id)
            except Exception as e:
                logger.warning("failed-run cleanup error: %s: %s", type(e).__name__, e)
        raise

    finally:
        reset_research_context(context_tokens)
        if writer and isinstance(writer, LibraryWriter):
            await writer.storage.close()

    return report


async def _route_and_dispatch(
    query: str,
    path_override: PathOverride | None,
    override_url: str | None,
    override_remainder: str,
    router: LLMRouter,
    tools: ToolRegistry,
    config: AgentTopConfig,
    reporter: ProgressReporter,
    writer: LibraryWriter | NullLibraryWriter | None = None,
    run_id: str = "",
) -> Report:
    """Determine route and dispatch to the correct path.

    Priority: path_override > force_path > URL detection > classifier > deep default.
    """
    # Step 1 — explicit override (from CLI flag) wins
    if path_override:
        logger.info("path override: %s", path_override)
        if path_override == "url_source":
            if override_url is None:
                return Report(
                    markdown="# Error\n\n`--url-source` requires a URL.",
                    path="unclear",
                    classifier_rationale="--url-source override without URL.",
                )
            reporter.phase("routing", "--url_source override")
            return await _dispatch_url_source(
                override_url,
                override_remainder or "",
                router,
                tools,
                config,
                reporter,
                writer=writer,
                run_id=run_id,
            )
        reporter.phase(path_override, f"--{path_override} override")
        classified = ClassifiedQuery(
            path=QueryPlan(path_override),
            rationale=f"explicit --{path_override} override",
            search_hint=query,
        )
        return await _dispatch_classified(
            classified,
            query,
            router,
            tools,
            config,
            reporter,
            writer=writer,
            run_id=run_id,
        )

    # Step 2 — config force_path (yaml) second-highest priority
    if config.agent.classifier.force_path:
        force = config.agent.classifier.force_path
        logger.info("config force_path: %s", force)
        reporter.phase("routing", f"config.force_path = {force!r}")
        classified = ClassifiedQuery(
            path=QueryPlan(force),
            rationale=f"config.force_path = {force!r}",
            search_hint=query,
        )
        return await _dispatch_classified(
            classified,
            query,
            router,
            tools,
            config,
            reporter,
            writer=writer,
            run_id=run_id,
        )

    # Step 3 — URL detection routes to url_source
    detected_url = extract_first_url(query)
    if detected_url and config.url_source.enabled:
        remainder = strip_url_from_query(query, detected_url)
        logger.info("URL detected: %s (remainder: %r)", detected_url, remainder)
        reporter.phase("url_source", f"auto-detected URL: {detected_url[:80]}")
        return await _dispatch_url_source(
            detected_url,
            remainder,
            router,
            tools,
            config,
            reporter,
            writer=writer,
            run_id=run_id,
        )

    # Step 4 — classifier (or default to deep if disabled)
    if not config.agent.classifier.enabled:
        logger.info("classifier disabled; defaulting to deep.")
        reporter.phase("deep", "classifier disabled; defaulting to deep")
        classified = ClassifiedQuery(
            path=QueryPlan.deep,
            rationale="classifier disabled by config",
            search_hint=query,
        )
    else:
        reporter.phase("routing", "classifier LLM call")
        from deep_research.paths import classify_query

        cls = router.resolve(LLMRole.CLASSIFIER)
        classified = await classify_query(query, cls.client, cls.model)
        logger.info(
            "classifier returned path=%s rationale=%r", classified.path, classified.rationale
        )
        reporter.phase(
            classified.path.value if hasattr(classified.path, "value") else str(classified.path),
            f"chosen by classifier: {classified.rationale[:80]}",
        )
    return await _dispatch_classified(
        classified,
        query,
        router,
        tools,
        config,
        reporter,
        writer=writer,
        run_id=run_id,
    )


async def _dispatch_classified(
    classified: ClassifiedQuery,
    original_query: str,
    router: LLMRouter,
    tools: ToolRegistry,
    config: AgentTopConfig,
    reporter: ProgressReporter,
    writer: LibraryWriter | NullLibraryWriter | None = None,
    run_id: str = "",
) -> Report:
    """Run the path chosen by the classifier."""
    from deep_research.paths import academic_research, applied_research, deep_research, quick_search
    from deep_research.paths.verified import verified_research
    from deep_research.research.context import get_engine, get_profile

    if classified.path == QueryPlan.unclear:
        reporter.phase("clarify", "need clarification")
        return Report(
            markdown=(
                f"# Clarification needed\n\n{chr(10).join(f'- {q}' for q in classified.clarifying_questions)}"
            ),
            path="unclear",
            classifier_rationale=classified.rationale,
            clarifying_questions=list(classified.clarifying_questions),
        )

    if classified.path == QueryPlan.url_source:
        url = extract_first_url(original_query) or original_query.strip()
        remainder = (
            strip_url_from_query(original_query, url) if url != original_query.strip() else ""
        )
        return await _dispatch_url_source(
            url,
            remainder,
            router,
            tools,
            config,
            reporter,
            writer=writer,
            run_id=run_id,
        )

    if get_engine() == "verified" and classified.path in {
        QueryPlan.deep,
        QueryPlan.academic,
    }:
        return await verified_research(
            classified,
            original_query,
            router,
            tools,
            config,
            reporter,
            writer,
            run_id,
            path_name=classified.path.value,
            profile_override=get_profile() or None,
        )

    _DISPATCH = {
        QueryPlan.quick: quick_search,
        QueryPlan.deep: deep_research,
        QueryPlan.academic: academic_research,
        QueryPlan.applied: applied_research,
    }
    handler = _DISPATCH.get(classified.path, deep_research)
    return await handler(
        classified,
        original_query,
        router,
        tools,
        config,
        reporter,
        writer=writer,
        run_id=run_id,
    )


async def _dispatch_url_source(
    url: str,
    remainder: str,
    router: LLMRouter,
    tools: ToolRegistry,
    config: AgentTopConfig,
    reporter: ProgressReporter,
    writer: LibraryWriter | NullLibraryWriter | None = None,
    run_id: str = "",
) -> Report:
    from deep_research.paths import url_source

    return await url_source(
        url, remainder, router, tools, config, reporter, writer=writer, run_id=run_id
    )


async def _archive_cited_arxiv_pdfs(
    report: Report,
    tools: ToolRegistry,
    writer: LibraryWriter,
    config: AgentTopConfig,
    run_id: str,
) -> int:
    """Download + archive PDFs for citations that carry an arxiv_id.

    Enabled via ``pdl.archive_cited_arxiv_pdfs``. Papers already archived are
    skipped (by arxiv_id), and per-paper failures are logged and ignored so a
    single unreachable PDF never fails the run.
    """
    if (
        not report.citations
        or not config.arxiv.enabled
        or not config.arxiv.download_pdfs
        or "arxiv_download_pdf" not in tools.names()
    ):
        return 0

    sem = asyncio.Semaphore(max(1, config.arxiv.concurrency))
    seen: set[str] = set()
    archived = 0

    async def _archive_one(citation: Citation) -> None:
        nonlocal archived
        aid = (citation.arxiv_id or "").strip()
        base = strip_arxiv_version(aid)
        if not aid or aid.startswith("scholar:") or base in seen:
            return
        seen.add(base)
        async with sem:
            if await archive_cited_pdf(aid, title=citation.title, tools=tools, writer=writer):
                archived += 1

    await asyncio.gather(*[_archive_one(c) for c in report.citations])
    if archived:
        logger.info("run %s: archived %d cited arXiv PDF(s)", run_id, archived)
    return archived


@asynccontextmanager
async def _build_tools(config: AgentTopConfig) -> AsyncIterator[ToolRegistry]:
    """Async context manager wrapping build_tool_registry()."""
    tools = await build_tool_registry(config)
    try:
        yield tools
    finally:
        await tools.close()


async def _archive_report(
    report: Report,
    writer: LibraryWriter | None,
    run_id: str,
    *,
    config_snapshot: dict | None = None,
) -> str | None:
    """Archive report in the personal digital library if writer is configured.

    Returns the artifact_id of the archived report, or None if archiving failed
    or was skipped. Does NOT close storage — caller is responsible for that.
    """
    if isinstance(writer, LibraryWriter) and run_id:
        try:
            return await writer.archive_report(report, run_id, config_snapshot=config_snapshot)
        except Exception as e:
            logger.warning("archive_report failed: %s: %s", type(e).__name__, e)
    return None


__all__ = ["run_research"]
