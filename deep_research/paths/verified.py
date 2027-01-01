"""Verified research engine: profiles -> brief/recon/plan -> evidence loop -> verify/repair.

Legacy paths remain selectable for comparison. This engine never silently
mixes legacy evidence extraction or prose-synthesized citations into a verified
report: only source-backed, quote-validated evidence is writer-visible.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime

from deep_research.checkpoint import (
    checkpoint_resume_allowed,
    discard_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from deep_research.citations import filter_citations_to_referenced, normalize_url
from deep_research.config import AgentTopConfig, LLMRole
from deep_research.library.writer import LibraryWriter, NullLibraryWriter
from deep_research.llm.router import LLMRouter
from deep_research.llm.tool_loop import ToolRegistry
from deep_research.nodes.critic import review as critic_review
from deep_research.nodes.paper_analysis import run_paper_analysis_pass
from deep_research.nodes.writer import write as writer_write
from deep_research.progress import ProgressReporter, ensure_reporter
from deep_research.report.markdown import render_blocked_sources_markdown
from deep_research.research.budget_tools import BudgetedToolRegistry
from deep_research.research.context import get_budget_tracker, get_owner, get_profile
from deep_research.research.evidence import (
    build_coverage,
    coverage_context,
    extract_round_evidence,
    sanitize_report_citations,
    verify_and_repair_report,
)
from deep_research.research.planning import (
    apply_plan_patch,
    fallback_brief,
    fallback_plan,
    make_brief,
    make_plan,
    normalize_brief_facets,
    resolve_profile,
    run_recon,
    validate_plan,
)
from deep_research.research.runtime import (
    BudgetExceeded,
    RunBudgetTracker,
    SourceStore,
    run_budget_from_config,
)
from deep_research.state import (
    BlockedSource,
    ClassifiedQuery,
    PlanPatch,
    Report,
    ResearchState,
    SubQuestion,
)

logger = logging.getLogger(__name__)


def _sync_sources(state: ResearchState, records: dict) -> None:
    for sid, rec in records.items():
        state.source_records[sid] = rec


def _save_verified(state: ResearchState, run_id: str, config: AgentTopConfig, records: dict) -> None:
    _sync_sources(state, records)
    if run_id:
        save_checkpoint(
            state,
            run_id,
            base_dir=config.research.checkpoint_dir,
            owner=get_owner() or None,
            engine="verified",
            profile=state.profile or "",
        )


def _drop_retracted_citations(state: ResearchState) -> None:
    """Remove retracted scholarly records from writer/evidence input.

    A retracted paper must not silently count as normal supporting evidence.
    It stays visible as an explicitly excluded source.  Corrected papers are
    retained with their status flag.
    """
    removed = [
        citation
        for citation in state.citations.values()
        if (citation.retraction_status or "").strip().lower() == "retracted"
    ]
    if not removed:
        return
    urls = {citation.url for citation in removed}
    source_ids = {citation.source_id for citation in removed if citation.source_id}
    for key in list(state.citations):
        if state.citations[key].url in urls:
            state.citations.pop(key, None)
    for sq_id, citations in list(state.sections.items()):
        state.sections[sq_id] = [c for c in citations if c.url not in urls]
    for record in state.source_records.values():
        if (
            record.source_id in source_ids
            or record.final_url in urls
            or record.requested_url in urls
        ):
            record.access_status = "unsupported"
    state.evidence = [
        item
        for item in state.evidence
        if item.source_id not in source_ids and item.source_url not in urls
    ]
    known = {source.url for source in state.blocked_sources}
    for citation in removed:
        if citation.url not in known:
            state.blocked_sources.append(
                BlockedSource(
                    url=citation.url,
                    reason="retracted scholarly record excluded from evidence",
                )
            )


async def _extract_new_evidence(
    state: ResearchState,
    store: SourceStore,
    records: dict,
    router: LLMRouter,
    tracker: RunBudgetTracker,
    config: AgentTopConfig,
    *,
    drain: bool = False,
) -> list[str]:
    """Extract evidence from cited snapshots.

    ``drain=True`` is used after the research loop: keep taking bounded batches
    while there are unprocessed cited sources and the budget permits.  A source
    that made no progress (for example a transient verifier failure) is skipped
    for the remainder of this drain rather than starving later sources.
    """
    _drop_retracted_citations(state)
    all_errors: list[str] = []
    blocked: set[str] = set()
    while not tracker.exhausted:
        ids: list[str] = []
        for c in state.citations.values():
            sid = c.source_id or ""
            if (
                sid
                and sid not in state.extracted_source_ids
                and sid not in ids
                and sid not in blocked
            ):
                ids.append(sid)
        ids = ids[: config.research.evidence_max_sources_per_round]
        if not ids:
            break
        before = {
            sid: (sid in state.extracted_source_ids, state.extracted_source_offsets.get(sid, 0))
            for sid in ids
        }
        source_facets: dict[str, list[str]] = {}
        for sq in state.plan.sub_questions:
            if not sq.facet_id:
                continue
            for citation in state.sections.get(sq.id, []):
                sid = citation.source_id or ""
                if sid in ids:
                    values = source_facets.setdefault(sid, [])
                    if sq.facet_id not in values:
                        values.append(sq.facet_id)
        ev_llm = router.resolve(LLMRole.ANALYSIS)
        included_sids: list[str] = []
        errors, _ = await extract_round_evidence(
            state,
            store,
            records,
            ids,
            ev_llm.client,
            ev_llm.model,
            max_context_tokens=ev_llm.max_context_tokens,
            source_facets=source_facets,
            included_sids=included_sids,
        )
        if errors:
            state.evidence_errors.extend(errors)
            all_errors.extend(errors)
        if not drain:
            break
        progressed = False
        for sid in ids:
            if sid not in included_sids:
                continue
            now = (sid in state.extracted_source_ids, state.extracted_source_offsets.get(sid, 0))
            if now == before[sid]:
                blocked.add(sid)
            else:
                progressed = True
        if not progressed:
            break
    return all_errors


def _source_records(tools: object) -> dict:
    for obj in (tools, getattr(tools, "_parent", None)):
        records = getattr(obj, "records", None)
        if isinstance(records, dict):
            return records
    return {}


def _rebuild_coverage(state: ResearchState, min_sources: int) -> None:
    """Recompute facet coverage without losing recorded replan/iteration gaps."""
    old = state.coverage
    old_gaps: list[str] = []
    if old is not None:
        # Per-facet gap text is derived from the previous round's statuses.
        # Recomputing it from the current claims is the whole point of this
        # function; copying it forward would leave "no verified supporting
        # claim" attached to a facet that later became covered.  Keep only
        # external notes (critic/replan/iteration-cap/evidence errors).
        generated = {gap for fc in old.facets for gap in fc.gaps}
        old_gaps = [gap for gap in old.open_gaps if gap not in generated]
    rebuilt = build_coverage(state, min_independent_sources=min_sources)
    for gap in old_gaps:
        if gap not in rebuilt.open_gaps:
            rebuilt.open_gaps.append(gap)
    rebuilt.budget_exhausted = rebuilt.budget_exhausted or state.budget_exhausted
    state.coverage = rebuilt


async def verified_research(
    classified: ClassifiedQuery,
    original_query: str,
    router: LLMRouter,
    tools: ToolRegistry,
    config: AgentTopConfig,
    progress: ProgressReporter | None = None,
    writer: LibraryWriter | NullLibraryWriter | None = None,
    run_id: str = "",
    *,
    path_name: str | None = None,
    profile_override: str | None = None,
) -> Report:
    reporter = ensure_reporter(progress)
    tracker = get_budget_tracker() or getattr(router, "_budget", None)
    if tracker is None:
        tracker = RunBudgetTracker(run_budget_from_config(config))
        if hasattr(router, "_budget"):
            router._budget = tracker  # type: ignore[attr-defined]
    source_records = _source_records(tools)
    store = getattr(tools, "store", None)
    if store is None:
        store = SourceStore(config.research.source_store_dir, run_id or "direct_run", owner=get_owner())
    budget_tools = (
        tools if isinstance(tools, BudgetedToolRegistry) else BudgetedToolRegistry(tools, tracker)
    )
    quota = getattr(tools, "provider_quota", None)
    if quota is not None:
        quota.tracker = tracker

    mode = path_name or getattr(getattr(classified, "path", None), "value", str(classified.path))
    profile, profile_reason = resolve_profile(
        mode,
        profile_override or get_profile() or None,
        config,
        getattr(classified, "rationale", ""),
    )
    logger.info("verified engine profile=%s (%s)", profile, profile_reason)
    reporter.phase("verified.profile", f"{profile}: {profile_reason}")

    # Reserve post-write calls before research starts so workers cannot consume
    # their allowance. Writer is released immediately before synthesis;
    # verification/repair are released only after the writer finishes.
    try:
        await tracker.reserve("writer", llm_calls=1)
        await tracker.reserve(
            "verification", llm_calls=min(1, max(1, config.research.max_llm_calls - 2))
        )
    except BudgetExceeded as exc:
        logger.warning("could not reserve post-write calls: %s", exc)

    state = ResearchState(query=original_query, profile=profile)
    if run_id:
        loaded = load_checkpoint(
            run_id,
            base_dir=config.research.checkpoint_dir,
            owner=get_owner() or None,
        )
        if loaded is not None:
            candidate, meta = loaded
            if candidate.query == original_query and checkpoint_resume_allowed(
                meta, candidate, engine="verified", profile=profile
            ):
                state = candidate
                if not state.profile:
                    state.profile = profile
                # Each invocation owns a fresh RunBudgetTracker.  A previous
                # invocation's exhaustion flag must not make this fresh budget
                # look spent (or keep a successfully finished checkpoint).
                if state.budget_exhausted:
                    logger.info("resume starts a fresh budget; clearing prior exhaustion flag")
                state.budget_exhausted = False
                if state.coverage is not None:
                    state.coverage.budget_exhausted = False
                reporter.phase("verified.resume", f"resuming at round {state.next_iteration}")
                logger.info("resuming verified research at next_iteration=%d", state.next_iteration)
            else:
                logger.warning(
                    "checkpoint not reusable for verified run (query/engine/profile mismatch)"
                )
                discard_checkpoint(
                    run_id,
                    base_dir=config.research.checkpoint_dir,
                    owner=get_owner() or None,
                )

    # Planning & Recon are bounded and optional; quick lookups never reach here.
    if not state.plan.sub_questions or state.brief is None:
        if config.research.planning_enabled:
            reporter.phase("verified.brief", "deriving research brief")
            planner = router.resolve(LLMRole.PLANNER)
            brief, brief_err = await make_brief(
                original_query, profile, planner.client, planner.model
            )
            state.brief = brief
            state.profile = profile
            if brief_err:
                state.evidence_errors.append(brief_err)
            dropped_facets = normalize_brief_facets(
                state.brief, config.research.max_subquestions
            )
            if dropped_facets:
                state.evidence_errors.append(
                    f"research brief required facets deduplicated/capped by {dropped_facets}"
                )
            brief = state.brief
            recon = None
            if config.research.recon_enabled:
                reporter.phase("verified.recon", "bounded reconnaissance")
                recon, recon_err = await run_recon(
                    original_query, brief, profile, router, budget_tools, tracker, config
                )
                state.recon = recon
                if recon_err:
                    state.evidence_errors.append(recon_err)
            breadth = (
                min(classified.breadth_hint, config.agent.max_subquestions)
                if getattr(classified, "breadth_hint", 0) > 0
                else config.agent.max_subquestions
            )
            reporter.phase("verified.plan", f"building plan (breadth ≤ {breadth})")
            plan, plan_err = await make_plan(
                original_query, brief, recon, profile, router, config, breadth=breadth
            )
            if plan_err:
                state.evidence_errors.append(plan_err)
            state.plan = plan
            state.plan_versions = max(1, plan.version)
        else:
            brief = fallback_brief(original_query, profile)
            state.brief = brief
            plan = fallback_plan(
                original_query,
                brief,
                profile,
                breadth=config.agent.max_subquestions,
                reason="research.planning_enabled=false",
                max_facets=config.research.max_subquestions,
            )
            fb_errors = validate_plan(
                plan,
                brief,
                max_llm_calls=max(1, config.research.max_llm_calls - 2),
                max_tool_calls=config.research.max_tool_calls,
                max_subquestions=config.research.max_subquestions,
            )
            if fb_errors:
                plan.fallback_reason += "; fallback validation: " + "; ".join(fb_errors[:4])
                state.evidence_errors.append(plan.fallback_reason)
            state.plan = plan
            state.plan_versions = 1
        reporter.step(
            "verified.plan",
            f"{len(state.plan.facets)} facets, {len(state.plan.sub_questions)} sub-questions",
        )

    max_iterations = config.agent.max_iterations
    max_subq = config.research.max_subquestions
    min_sources = config.research.min_independent_sources.get(profile, 2)
    sem = asyncio.Semaphore(config.research.max_parallel_subagents)
    _sq_attempts = state.subquestion_attempts
    max_retries = config.agent.max_subquestion_retries

    for iteration in range(state.next_iteration, max_iterations):
        if tracker.exhausted or tracker.remaining_s <= 0:
            state.budget_exhausted = True
            break
        pending = [
            sq
            for sq in state.plan.sub_questions
            if not state.is_covered(sq) and _sq_attempts.get(sq.id, 0) < max_retries
        ]
        if not pending and not (state.drafts and state.next_iteration == iteration):
            break
        state.iteration = iteration
        reporter.phase(
            "verified.research",
            f"round {iteration + 1}/{max_iterations}: {len(pending)} sub-q(s), "
            f"concurrency≤{config.research.max_parallel_subagents}",
        )

        async def _run_one(sq: SubQuestion):
            async with sem:
                try:
                    return await asyncio.wait_for(
                        _run_one_researcher_with_recall(
                            sq,
                            router,
                            config,
                            budget_tools,
                            None,
                            deep_analyses=dict(state.deep_analyses),
                            writer=writer,
                            run_id=run_id,
                        ),
                        timeout=config.agent.researcher_timeout_s,
                    )
                except TimeoutError:
                    logger.warning("verified researcher %s timed out", sq.id)
                    raise

        results = (
            await asyncio.gather(*[_run_one(sq) for sq in pending], return_exceptions=True)
            if pending
            else []
        )
        for sq, result in zip(pending, results, strict=True):
            if isinstance(result, Exception):
                _sq_attempts[sq.id] = _sq_attempts.get(sq.id, 0) + 1
                state.evidence_errors.append(
                    f"researcher {sq.id} failed ({type(result).__name__}): {result}"
                )
                reporter.step("verified.research.fail", sq.id)
                if _sq_attempts[sq.id] >= max_retries:
                    state.absorb_section(sq.id, [], "(research failed after bounded retries)")
                continue
            if not isinstance(result, tuple) or len(result) < 2:
                _sq_attempts[sq.id] = _sq_attempts.get(sq.id, 0) + 1
                continue
            answer_md, citations = result[0], result[1]
            state.absorb_section(sq.id, citations, answer_md)
            if len(result) >= 3:
                state.absorb_refinements(result[2])
            if len(result) >= 4:
                state.absorb_blocked_sources(result[3], sq_id=sq.id)
            _sq_attempts.pop(sq.id, None)
            reporter.step("verified.research.ok", f"{sq.id} ({len(citations)} cites)")

        # Keep the checkpoint at this round's critic boundary: a crash after the
        # researcher batch resumes at the critic without repeating covered work.
        state.next_iteration = iteration
        _save_verified(state, run_id, config, source_records)
        # Evidence extraction is deliberately limited to sources the workers
        # selected for their answer; every fetched source is still snapshotted.
        reporter.phase("verified.evidence", f"round {iteration + 1}")
        await _extract_new_evidence(state, store, source_records, router, tracker, config)
        _rebuild_coverage(state, min_sources)
        _save_verified(state, run_id, config, source_records)

        reporter.phase("verified.critic", f"round {iteration + 1}")
        critic = router.resolve(LLMRole.CRITIC)
        remaining_text = (
            f"llm_calls={max(0, config.research.max_llm_calls - tracker.usage.llm_calls)}; "
            f"seconds={max(0.0, round(tracker.remaining_s, 1))}; "
            f"budget_exhausted={tracker.exhausted}"
        )
        critique = await critic_review(
            state,
            critic.client,
            critic.model,
            max_context_tokens=critic.max_context_tokens,
            iteration=iteration,
            evidence_context=coverage_context(state, remaining_text),
            strict_failure=True,
        )
        if critique.error:
            state.coverage.open_gaps.append(f"critic unavailable: {critique.error}")
            state.evidence_errors.append(f"critic failed: {critique.error}")
            state.next_iteration = iteration + 1
            _save_verified(state, run_id, config, source_records)
            break

        if critique.papers_to_analyze:
            reporter.phase("verified.papers", f"{len(critique.papers_to_analyze)} candidate(s)")
            paper_remaining = max(
                0, config.research.max_papers - len(state.deep_analysis_requested)
            )
            paper_requests = critique.papers_to_analyze[:paper_remaining]
            await run_paper_analysis_pass(
                state,
                paper_requests,
                query=original_query,
                router=router,
                config=config,
                tools=budget_tools,
                writer=writer,
                reporter=reporter,
                run_id=run_id,
            )
            _save_verified(state, run_id, config, source_records)

        coverage_complete = bool(state.coverage.facets) and all(
            fc.status == "covered" for fc in state.coverage.facets
        )

        patch = critique.plan_patch or PlanPatch(reason=critique.rationale)
        for gap in critique.gaps:
            if all(g.question.strip().lower() != gap.question.strip().lower() for g in patch.add_questions):
                patch.add_questions.append(gap)
        pending_refinements = list(state.pending_refinements)
        state.pending_refinements = []
        for refinement in pending_refinements:
            if all(
                q.question.strip().lower() != refinement.question.strip().lower()
                for q in patch.add_questions
            ):
                patch.add_questions.append(refinement)

        if critique.sufficient and coverage_complete and not patch.add_questions and not patch.add_facets:
            reporter.step("verified.critic", "sufficient with covered facets")
            state.next_iteration = iteration + 1
            _save_verified(state, run_id, config, source_records)
            break

        final_round = iteration + 1 >= max_iterations
        if final_round:
            if pending_refinements:
                state.coverage.open_gaps.append(
                    f"{len(pending_refinements)} pending refinement(s) uncompleted at iteration cap"
                )
            if not coverage_complete:
                state.coverage.open_gaps.append("required facet coverage incomplete at iteration cap")
            state.next_iteration = iteration + 1
            _save_verified(state, run_id, config, source_records)
            break

        has_patch_work = bool(
            patch.add_facets
            or patch.add_questions
            or patch.request_counter_evidence
            or patch.revise_facets
            or patch.lane_changes
        )
        if not has_patch_work and not coverage_complete:
            # Give the plan's explicit disconfirming queries one chance rather
            # than accepting an incomplete report just because the critic was
            # silent. The normal sub-question cap still applies.
            used = {sq.question.strip().lower() for sq in state.plan.sub_questions}
            counter = next(
                (q for q in state.plan.disconfirming_queries if q.strip().lower() not in used),
                "",
            )
            if counter:
                patch.request_counter_evidence = [counter]
                has_patch_work = True
            else:
                state.coverage.open_gaps.append(
                    "critic reported insufficient coverage but proposed no valid work"
                )
                state.next_iteration = iteration + 1
                _save_verified(state, run_id, config, source_records)
                break

        if not has_patch_work and coverage_complete:
            # All facets are covered but the critic still says the report is
            # insufficient and supplied no actionable change.  Falling through
            # would leave next_iteration stale and re-enter the critic with no
            # new work; record the disagreement and finish deterministically.
            state.coverage.open_gaps.append(
                "critic reported the report insufficient but proposed no valid work"
            )
            state.next_iteration = iteration + 1
            _save_verified(state, run_id, config, source_records)
            break

        if has_patch_work:
            accepted, note = apply_plan_patch(
                state,
                patch,
                max_subquestions=max_subq,
                max_plan_versions=config.research.max_plan_versions,
            )
            if accepted:
                reporter.step("verified.replan", f"plan v{state.plan.version}")
            else:
                state.coverage.open_gaps.append(f"replan rejected: {note}")
                state.next_iteration = iteration + 1
                _save_verified(state, run_id, config, source_records)
                break
            state.next_iteration = iteration + 1
            _save_verified(state, run_id, config, source_records)

    # Ensure evidence for any selected sources that survived a crash/resume or
    # were beyond a round's per-call cap.  This final drain is still bounded by
    # the reserved writer/verification budget and skips sources that fail to
    # make progress.
    await _extract_new_evidence(state, store, source_records, router, tracker, config, drain=True)
    state.budget_exhausted = state.budget_exhausted or tracker.exhausted
    _rebuild_coverage(state, min_sources)
    if state.evidence_errors:
        for err in state.evidence_errors[:8]:
            if err not in state.coverage.open_gaps:
                state.coverage.open_gaps.append(err)

    reporter.phase("verified.writer", f"synthesizing {len(state.citations)} citations")
    await tracker.release("writer")
    writer_llm = router.resolve(LLMRole.WRITER)
    final_md = await writer_write(
        state,
        writer_llm.client,
        writer_llm.model,
        writer=writer,
        run_id=run_id,
        max_context_tokens=writer_llm.max_context_tokens,
    )
    _sync_sources(state, source_records)
    final_md, removed_inline = sanitize_report_citations(final_md, state)
    if removed_inline:
        state.evidence_errors.append(
            f"removed {len(removed_inline)} inline URL(s) without captured provenance"
        )

    await tracker.release("verification")
    verified_records: list = []
    unsupported_records: list = []
    verification_status = "not_applied"
    repair_attempted = False
    if config.research.verification_enabled and not tracker.exhausted:
        reporter.phase("verified.verify", "post-write claim verification")
        outcome = await verify_and_repair_report(
            final_md,
            state,
            store,
            writer_llm.client,
            writer_llm.model,
            max_claims=config.research.max_verification_claims,
            repair_enabled=config.research.repair_enabled,
            max_context_tokens=writer_llm.max_context_tokens,
            enforce_removal=config.research.strict_verification
            and not config.research.allow_unverified_draft,
        )
        verification_status = outcome.status
        repair_attempted = outcome.repair_attempted
        if outcome.repaired_markdown is not None:
            final_md = outcome.repaired_markdown
            final_md, _ = sanitize_report_citations(final_md, state)
        verified_records = [r for r in outcome.records if r.status == "supported"]
        failed_statuses = {
            "unsupported",
            "contradicted",
            "insufficient",
            "unverified",
            "partially_supported",
        }
        unsupported_records = [r for r in outcome.records if r.status in failed_statuses]
        if outcome.error:
            state.evidence_errors.append(outcome.error)
        state.verifications = outcome.records
        reporter.step(
            "verified.verify",
            f"{verification_status}: {len(verified_records)} supported, "
            f"{len(unsupported_records)} unsupported",
        )
    else:
        verification_status = "insufficient"
        state.evidence_errors.append(
            "post-write verification unavailable (disabled or budget exhausted)"
        )

    # A verified report's bibliography only contains sources the final report
    # references and that resolve to captured run snapshots.
    available_ids = {
        record.source_id
        for record in state.source_records.values()
        if record.access_status == "available"
    }
    allowed_urls = {
        normalize_url(url)
        for rec in state.source_records.values()
        if rec.access_status == "available"
        for url in (rec.final_url, rec.requested_url)
        if url
    }
    cited = [
        c
        for c in filter_citations_to_referenced(final_md, list(state.citations.values()))
        if (c.source_id and c.source_id in available_ids)
        or normalize_url(c.url) in allowed_urls
    ]
    all_citations = sorted(cited, key=lambda c: c.confidence_score, reverse=True)

    blocked_md = render_blocked_sources_markdown(state.blocked_sources)
    if blocked_md:
        final_md = final_md.rstrip() + "\n\n" + blocked_md

    if run_id:
        if state.budget_exhausted or verification_status not in {"supported"}:
            # Keep a partial run resumable; discard only a fully covered run.
            _save_verified(state, run_id, config, source_records)
        else:
            discard_checkpoint(
                run_id,
                base_dir=config.research.checkpoint_dir,
                owner=get_owner() or None,
            )

    reporter.phase("verified.done", f"{len(all_citations)} citations")
    return Report(
        markdown=final_md,
        citations=all_citations,
        blocked_sources=state.blocked_sources,
        evidence=state.evidence,
        contradictions=state.contradictions,
        verification_status=verification_status,  # type: ignore[arg-type]
        verified_claim_count=len(verified_records),
        unsupported_claim_count=len(unsupported_records),
        verified_claims=verified_records,
        unsupported_claims=unsupported_records,
        coverage=state.coverage,
        brief=state.brief,
        sources=list(state.source_records.values()),
        profile=profile,
        engine="verified",
        budget_exhausted=state.budget_exhausted or tracker.exhausted,
        repair_attempted=repair_attempted,
        path=mode or "deep",
        classifier_rationale=getattr(classified, "rationale", ""),
        iterations=state.next_iteration,
        created_at=datetime.now(UTC),
        query=original_query,
    )


# Reuse the existing recall/researcher helper without duplicating its logic.
from deep_research.paths.deep import _run_one_researcher_with_recall  # noqa: E402

__all__ = ["verified_research"]
