"""Regressions for the second adversarial review of the research upgrade."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx

from deep_research.agent import run_research
from deep_research.checkpoint import discard_checkpoint, save_checkpoint
from deep_research.citations import filter_citations_to_referenced
from deep_research.config import AgentTopConfig
from deep_research.paths.deep import _resume_start_iteration
from deep_research.paths.verified import (
    _drop_retracted_citations,
    _rebuild_coverage,
)
from deep_research.research.evaluation import score_result, summarize_scores
from deep_research.research.evidence import (
    build_coverage,
    extract_round_evidence,
    sanitize_report_citations,
    split_claim_sentences,
    verify_and_repair_report,
)
from deep_research.research.models import (
    Claim,
    CoverageReport,
    EvidenceSpan,
    FacetCoverage,
    ResearchBrief,
    ResearchFacet,
    SourceRecord,
)
from deep_research.research.planning import (
    apply_plan_patch,
    fallback_plan,
    normalize_brief_facets,
    run_recon,
    validate_plan,
)
from deep_research.research.runtime import (
    RunBudgetTracker,
    RunManifestBuilder,
    SourceStore,
    run_budget_from_config,
)
from deep_research.research.scholarly import ScholarlyService, ScholarlyWork
from deep_research.state import (
    Citation,
    ClassifiedQuery,
    Critique,
    PlanPatch,
    QueryPlan,
    ResearchPlan,
    ResearchState,
    SubQuestion,
)
from deep_research.tools import build_tool_registry
from deep_research.tools.url_classifier import head_probe_content_type
from deep_research.tools.url_policy import PinnedDNSBackend, make_policy_transport
from deep_research.util import prompt_dir


def _text(kwargs: dict[str, Any]) -> str:
    return "\n".join(
        str(message.get("content") or "")
        for message in kwargs.get("messages", [])
        if isinstance(message, dict)
    )


def _resp(payload: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))
        ]
    )


def _claim_ids(prompt: str) -> list[str]:
    return re.findall(r'"claim_id": "([^"]+)"', prompt)


def _evidence_state(facet_id: str = "f1") -> ResearchState:
    return ResearchState(
        query="q",
        plan=ResearchPlan(
            facets=[ResearchFacet(id=facet_id, question="effect")],
            sub_questions=[
                SubQuestion(id="sq1", question="effect", facet_id=facet_id)
            ],
        ),
    )


@pytest.mark.asyncio
async def test_extractor_sees_facet_catalogue_and_covers_two_facets(tmp_path) -> None:
    store = SourceStore(tmp_path / "sources", "run_facets")
    await store.write_snapshot(
        source_id="src_1",
        text="Costs fell 7% in 2024. Latency rose to 3 ms.",
    )
    state = ResearchState(
        query="q",
        plan=ResearchPlan(
            facets=[
                ResearchFacet(id="f1", question="cost"),
                ResearchFacet(id="f2", question="latency"),
            ]
        ),
    )
    record = SourceRecord(
        source_id="src_1",
        tool="fetch_page",
        final_url="https://example.com/study",
    )
    shown: list[str] = []

    class Client:
        chat = SimpleNamespace(completions=None)

        async def create(self, **kwargs: Any) -> SimpleNamespace:
            prompt = _text(kwargs)
            if "Extract atomic factual claims" in prompt:
                ids = re.findall(r'"id": "([^"]+)"', prompt)
                shown.extend(ids)
                quotes = {
                    "f1": "Costs fell 7% in 2024.",
                    "f2": "Latency rose to 3 ms.",
                }
                return _resp(
                    {
                        "claims": [
                            {
                                "claim": quotes[fid],
                                "source_id": "src_1",
                                "quote": quotes[fid],
                                "stance": "supports",
                                "facet_id": fid,
                            }
                            for fid in ids
                        ]
                    }
                )
            return _resp(
                {
                    "claims": [
                        {"claim_id": cid, "status": "supported", "explanation": "ok"}
                        for cid in _claim_ids(prompt)
                    ]
                }
            )

    client = Client()
    client.chat = SimpleNamespace(completions=client)
    errors, _ = await extract_round_evidence(
        state, store, {"src_1": record}, ["src_1"], client, "m"
    )
    assert not errors
    assert set(shown) == {"f1", "f2"}
    coverage = build_coverage(state, min_independent_sources=1)
    assert [facet.status for facet in coverage.facets] == ["covered", "covered"]


@pytest.mark.asyncio
async def test_page_assertion_is_metadata_without_map_but_still_checked_with_map(
    tmp_path,
) -> None:
    async def run_case(page_map: dict[str, str] | None) -> tuple[str, str]:
        store = SourceStore(tmp_path / f"source_{page_map is not None}", "run_page")
        await store.write_snapshot(
            source_id="src_1",
            text="The trial observed a 12% reduction.",
            page_map=page_map,
        )
        state = _evidence_state()
        record = SourceRecord(
            source_id="src_1", tool="pdf_extract_text", final_url="https://example.com/paper"
        )

        class Client:
            chat = SimpleNamespace(completions=None)

            async def create(self, **kwargs: Any) -> SimpleNamespace:
                prompt = _text(kwargs)
                if "Extract atomic factual claims" in prompt:
                    return _resp(
                        {
                            "claims": [
                                {
                                    "claim": "The trial observed a 12% reduction",
                                    "source_id": "src_1",
                                    "quote": "The trial observed a 12% reduction.",
                                    "stance": "supports",
                                    "facet_id": "f1",
                                    "page_or_section": "p.7",
                                }
                            ]
                        }
                    )
                return _resp(
                    {
                        "claims": [
                            {"claim_id": cid, "status": "supported", "explanation": "ok"}
                            for cid in _claim_ids(prompt)
                        ]
                    }
                )

        client = Client()
        client.chat = SimpleNamespace(completions=client)
        await extract_round_evidence(
            state, store, {"src_1": record}, ["src_1"], client, "m"
        )
        return (
            state.evidence_spans["ev_1"].validation_status,
            state.claims["cl_1"].status,
        )

    assert await run_case(None) == ("verified", "supported")
    assert await run_case({"p.7": "A different page."}) == ("unverified", "unverified")


@pytest.mark.asyncio
async def test_transient_semantic_failure_keeps_source_retryable(tmp_path) -> None:
    store = SourceStore(tmp_path / "sources", "run_retry")
    await store.write_snapshot(source_id="src_1", text="A 12% reduction was observed.")
    state = _evidence_state()
    record = SourceRecord(
        source_id="src_1", tool="fetch_page", final_url="https://example.com/study"
    )

    class Client:
        chat = SimpleNamespace(completions=None)
        fail = True

        async def create(self, **kwargs: Any) -> SimpleNamespace:
            prompt = _text(kwargs)
            if "Extract atomic factual claims" in prompt:
                return _resp(
                    {
                        "claims": [
                            {
                                "claim": "A 12% reduction was observed",
                                "source_id": "src_1",
                                "quote": "A 12% reduction was observed.",
                                "stance": "supports",
                                "facet_id": "f1",
                            }
                        ]
                    }
                )
            if self.fail:
                raise RuntimeError("temporary verifier outage")
            return _resp(
                {
                    "claims": [
                        {"claim_id": cid, "status": "supported", "explanation": "ok"}
                        for cid in _claim_ids(prompt)
                    ]
                }
            )

    client = Client()
    client.chat = SimpleNamespace(completions=client)
    errors, verified = await extract_round_evidence(
        state, store, {"src_1": record}, ["src_1"], client, "m"
    )
    assert errors and not verified
    assert state.extracted_source_ids == []
    assert state.claims["cl_1"].status == "unverified"

    client.fail = False
    errors, verified = await extract_round_evidence(
        state, store, {"src_1": record}, ["src_1"], client, "m"
    )
    assert not errors
    assert state.extracted_source_ids == ["src_1"]
    assert state.claims["cl_2"].status == "supported"
    assert state.claims["cl_2"].id in verified


@pytest.mark.asyncio
async def test_long_snapshot_advances_through_chunks_to_the_tail(tmp_path) -> None:
    store = SourceStore(tmp_path / "sources", "run_chunk")
    tail = "TAIL_SENTINEL: A 73% improvement was measured."
    await store.write_snapshot(source_id="src_1", text=("x" * 2600) + "\n\n" + tail)
    state = _evidence_state()
    record = SourceRecord(
        source_id="src_1", tool="fetch_page", final_url="https://example.com/long"
    )
    prompts: list[str] = []

    class Client:
        chat = SimpleNamespace(completions=None)

        async def create(self, **kwargs: Any) -> SimpleNamespace:
            prompt = _text(kwargs)
            if "Extract atomic factual claims" in prompt:
                prompts.append(prompt)
                if tail not in prompt:
                    return _resp({"claims": []})
                return _resp(
                    {
                        "claims": [
                            {
                                "claim": "A 73% improvement was measured",
                                "source_id": "src_1",
                                "quote": "A 73% improvement was measured.",
                                "stance": "supports",
                                "facet_id": "f1",
                            }
                        ]
                    }
                )
            return _resp(
                {
                    "claims": [
                        {"claim_id": cid, "status": "supported", "explanation": "ok"}
                        for cid in _claim_ids(prompt)
                    ]
                }
            )

    client = Client()
    client.chat = SimpleNamespace(completions=client)
    await extract_round_evidence(
        state,
        store,
        {"src_1": record},
        ["src_1"],
        client,
        "m",
        max_context_tokens=6000,
    )
    assert state.extracted_source_ids == []
    assert state.extracted_source_offsets["src_1"] > 0
    assert len(prompts) == 1

    await extract_round_evidence(
        state,
        store,
        {"src_1": record},
        ["src_1"],
        client,
        "m",
        max_context_tokens=6000,
    )
    assert state.extracted_source_ids == ["src_1"]
    assert state.claims["cl_1"].status == "supported"


@pytest.mark.asyncio
async def test_unclear_stance_is_not_support(tmp_path) -> None:
    store = SourceStore(tmp_path / "sources", "run_stance")
    await store.write_snapshot(source_id="src_1", text="A 12% reduction was observed.")
    state = _evidence_state()
    record = SourceRecord(
        source_id="src_1", tool="fetch_page", final_url="https://example.com/study"
    )

    class Client:
        chat = SimpleNamespace(completions=None)

        async def create(self, **kwargs: Any) -> SimpleNamespace:
            prompt = _text(kwargs)
            if "Extract atomic factual claims" in prompt:
                return _resp(
                    {
                        "claims": [
                            {
                                "claim": "A 12% reduction was observed",
                                "source_id": "src_1",
                                "quote": "A 12% reduction was observed.",
                                "stance": "unclear",
                                "facet_id": "f1",
                            }
                        ]
                    }
                )
            return _resp(
                {
                    "claims": [
                        {"claim_id": cid, "status": "supported", "explanation": "ok"}
                        for cid in _claim_ids(prompt)
                    ]
                }
            )

    client = Client()
    client.chat = SimpleNamespace(completions=client)
    await extract_round_evidence(state, store, {"src_1": record}, ["src_1"], client, "m")
    assert state.claims["cl_1"].status == "unverified"
    assert state.evidence == []


def test_sentence_verification_includes_short_claims_and_skips_fenced_code() -> None:
    markdown = (
        "# Claim 42%\n\n"
        "GDP grew 3.1% in 2024.\n\n"
        "```python\nforged_claim_like_call(123456789)\n```\n\n"
        "[ref]: https://example.com/link\n"
    )
    sentences, skipped = split_claim_sentences(markdown, 20)
    assert skipped == 0
    assert "# Claim 42%" in sentences
    assert "GDP grew 3.1% in 2024." in sentences
    assert not any("forged_claim_like_call" in sentence for sentence in sentences)
    assert "[ref]" not in " ".join(sentences)


@pytest.mark.asyncio
async def test_verification_evidence_digest_respects_context_budget(tmp_path) -> None:
    store = SourceStore(tmp_path / "sources", "run_verify_budget")
    await store.write_snapshot(source_id="src_1", text="x" * 5000)
    state = ResearchState(query="q")
    state.source_records["src_1"] = SourceRecord(
        source_id="src_1",
        tool="fetch_page",
        final_url="https://example.com/huge",
        access_status="available",
    )
    prompts: list[str] = []

    class Client:
        chat = SimpleNamespace(completions=None)

        async def create(self, **kwargs: Any) -> SimpleNamespace:
            prompt = _text(kwargs)
            prompts.append(prompt)
            claim_ids = re.findall(r"CLAIM_ID: (\d+)", prompt)
            return _resp(
                {
                    "claims": [
                        {"claim_id": int(cid), "status": "supported", "explanation": "ok"}
                        for cid in claim_ids
                    ]
                }
            )

    client = Client()
    client.chat = SimpleNamespace(completions=client)
    outcome = await verify_and_repair_report(
        "See <https://example.com/huge> for the detailed claim.",
        state,
        store,
        client,
        "m",
        max_claims=24,
        repair_enabled=True,
        max_context_tokens=3000,
    )
    assert outcome.status == "supported"
    assert len(prompts) == 1
    assert "x" * 2100 not in prompts[0]


def test_parenthesised_bare_urls_are_sanitized_but_known_ones_are_kept() -> None:
    state = ResearchState(query="q")
    state.source_records["src_1"] = SourceRecord(
        source_id="src_1",
        tool="fetch_page",
        final_url="https://kept.example/x",
        access_status="available",
    )
    clean, removed = sanitize_report_citations(
        "Keep (https://kept.example/x) and remove (https://invented.example/x).",
        state,
    )
    assert "kept.example/x" in clean
    assert "invented.example/x" not in clean
    assert "https://invented.example/x" in removed


def test_coverage_rebuild_drops_resolved_generated_gaps_only() -> None:
    state = ResearchState(
        query="q",
        plan=ResearchPlan(facets=[ResearchFacet(id="f1", question="cost")]),
    )
    state.source_records["src_1"] = SourceRecord(
        source_id="src_1", tool="fetch_page", final_url="https://example.com/a"
    )
    state.claims["cl_1"] = Claim(
        id="cl_1", text="cost fell", facet_id="f1", status="supported"
    )
    state.evidence_spans["ev_1"] = EvidenceSpan(
        id="ev_1",
        source_id="src_1",
        quote="cost fell",
        claim_id="cl_1",
        validation_status="verified",
    )
    state.coverage = CoverageReport(
        facets=[FacetCoverage(facet_id="f1", gaps=["no verified supporting claim"])],
        open_gaps=["no verified supporting claim", "critic recorded gap"],
    )
    _rebuild_coverage(state, 1)
    assert state.coverage is not None
    assert state.coverage.facets[0].status == "covered"
    assert "critic recorded gap" in state.coverage.open_gaps
    assert "no verified supporting claim" not in state.coverage.open_gaps


def test_resume_start_iteration_accepts_zero_as_a_valid_boundary() -> None:
    state = ResearchState(query="q")
    state.iteration = 0
    state.next_iteration = 0
    assert _resume_start_iteration(state, resumed=True) == 0
    state.iteration = 2
    assert _resume_start_iteration(state, resumed=True) == 3
    state.next_iteration = 2
    assert _resume_start_iteration(state, resumed=True) == 2


@pytest.mark.asyncio
async def test_scholarly_pagination_does_not_starve_second_provider() -> None:
    cfg = AgentTopConfig()
    service = ScholarlyService(cfg)
    first = [
        ScholarlyWork(
            canonical_id=f"openalex:W{i}",
            title=f"First {i}",
            doi=f"10.1/first{i}",
            providers=["openalex"],
        )
        for i in range(10)
    ]
    second = [
        ScholarlyWork(
            canonical_id=f"crossref:{i}",
            title=f"Second {i}",
            doi=("10.1/first" + str(i)) if i < 5 else f"10.1/second{i}",
            providers=["crossref"],
        )
        for i in range(10)
    ]

    class Provider:
        def __init__(self, name: str, works: list[ScholarlyWork]) -> None:
            self.name = name
            self.works = works

        async def search(self, query: str, *, limit: int = 10, offset: int = 0, **_: Any):
            items = self.works[offset : offset + limit]
            return items, offset + len(items) < len(self.works), [], offset + len(items)

    service.providers = [Provider("openalex", first), Provider("crossref", second)]
    seen: list[str] = []
    offset = 0
    for _ in range(12):
        works, has_more, _, _, next_offset = await service.search(
            "q", limit=4, offset=offset
        )
        seen.extend(work.doi for work in works)
        if not has_more:
            break
        assert next_offset > offset
        offset = next_offset
    assert len(seen) == 15
    assert len(set(seen)) == 15
    assert "10.1/first9" in seen
    assert "10.1/second9" in seen


def test_evaluation_summary_counts_partial_and_excludes_unavailable_sources() -> None:
    summary = summarize_scores([{"status": "partial", "metrics": {}}])
    assert summary["status_counts"]["partial"] == 1
    assert summary["status_counts"]["failed"] == 0

    result = {
        "markdown": "A report.",
        "citations": [{"source_id": "src_1", "url": "https://example.com"}],
        "sources": [
            {
                "source_id": "src_1",
                "final_url": "https://example.com",
                "access_status": "blocked",
            }
        ],
    }
    scored = score_result({"id": "t", "required_facets": []}, result)
    assert scored["metrics"]["citation_validity"]["status"] == "failed"


def test_live_evaluation_preserves_explicit_errors() -> None:
    from scripts.eval_research import recorded_from_live

    recorded = recorded_from_live(
        [
            {"task_id": "ok", "result": {"markdown": "x"}},
            {"task_id": "bad", "error": "RuntimeError: boom"},
        ]
    )
    assert recorded["ok"] == {"markdown": "x"}
    assert recorded["bad"] == {"_error": "RuntimeError: boom"}


@pytest.mark.asyncio
async def test_head_probe_follows_public_redirects_and_rejects_private_hops() -> None:
    with respx.mock:
        start = respx.head("https://start.test/file").mock(
            return_value=httpx.Response(
                302, headers={"location": "https://cdn.test/file.pdf"}
            )
        )
        respx.head("https://cdn.test/file.pdf").mock(
            return_value=httpx.Response(200, headers={"content-type": "application/pdf"})
        )
        assert await head_probe_content_type("https://start.test/file") == "application/pdf"
        assert start.called

    with respx.mock:
        respx.head("https://start.test/private").mock(
            return_value=httpx.Response(
                302, headers={"location": "http://127.0.0.1/secret"}
            )
        )
        assert await head_probe_content_type("https://start.test/private") is None


@pytest.mark.asyncio
async def test_web_search_all_empty_backends_is_not_an_error() -> None:
    cfg = AgentTopConfig()
    cfg.search.primary = "searxng"
    cfg.search.fallback_chain = []
    cfg.search.searxng.url = "https://searxng.test/search"
    with respx.mock:
        respx.get("https://searxng.test/search").mock(
            return_value=httpx.Response(200, json={"results": []})
        )
        registry = await build_tool_registry(cfg)
        try:
            result = await registry.call("web_search", {"query": "no hits"})
        finally:
            await registry.close()
    assert result.error is None
    assert result.citations == []
    assert "No web search results found." in result.content


def test_restore_paused_preserves_engine_and_profile(tmp_path) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "runZ.json").write_text(
        json.dumps(
            {
                "run_id": "runZ",
                "engine": "verified",
                "profile": "academic",
                "state": {"query": "restored question", "profile": "academic"},
            }
        ),
        encoding="utf-8",
    )
    from deep_research.webui.jobs import ResearchJobManager

    manager = ResearchJobManager(str(tmp_path / "config.yaml"), checkpoint_dir=checkpoint_dir)
    restored = manager.restore_paused(owner_user_id="a" * 32)
    assert restored[0].engine == "verified"
    assert restored[0].profile == "academic"


def test_manifest_finish_records_elapsed_without_a_tracker() -> None:
    builder = RunManifestBuilder(
        run_id="r",
        engine="legacy",
        config=AgentTopConfig(),
        prompt_dir=prompt_dir(),
    )
    builder.started_monotonic -= 1.0
    manifest = builder.finish(status="done", usage=None)
    assert manifest.usage.elapsed_s >= 1.0


def test_citation_dedupe_preserves_new_provenance_fields() -> None:
    state = ResearchState(query="q")
    state.absorb_citations(
        [Citation(url="https://example.com/a", confidence_score=0.5, source_id="src_1")]
    )
    state.absorb_citations(
        [Citation(url="https://example.com/a", confidence_score=0.9, title="Richer")]
    )
    citation = state.citations["https://example.com/a"]
    assert citation.title == "Richer"
    assert citation.source_id == "src_1"


def test_replan_rejects_orphan_facet_and_keeps_previous_plan() -> None:
    state = ResearchState(
        query="q",
        plan=ResearchPlan(
            facets=[ResearchFacet(id="f1", question="cost")],
            sub_questions=[SubQuestion(id="sq1", question="cost", facet_id="f1")],
            disconfirming_queries=["counter"],
        ),
    )
    patch = PlanPatch(
        reason="new facet", add_facets=[ResearchFacet(id="f2", question="latency")]
    )
    accepted, note = apply_plan_patch(
        state, patch, max_subquestions=4, max_plan_versions=3
    )
    assert accepted is False
    assert "invalid replan" in note
    assert [f.id for f in state.plan.facets] == ["f1"]
    assert state.plan.version == 1


def test_brief_normalization_prevents_oversized_fallback_plan() -> None:
    brief = ResearchBrief(
        original_query="q", must_cover_facets=["a", "b", "c", "a"]
    )
    dropped = normalize_brief_facets(brief, 2)
    assert dropped == 2
    assert brief.must_cover_facets == ["a", "b"]
    plan = fallback_plan(
        "q", brief, "general", breadth=2, reason="test", max_facets=2
    )
    assert len(plan.facets) == 2
    assert len(plan.sub_questions) == 2
    assert (
        validate_plan(
            plan,
            brief,
            max_llm_calls=10,
            max_tool_calls=10,
            max_subquestions=2,
        )
        == []
    )


@pytest.mark.asyncio
async def test_recon_query_cap_zero_does_not_run_a_query() -> None:
    cfg = AgentTopConfig()
    cfg.research.max_recon_queries = 0
    tracker = RunBudgetTracker(
        __import__(
            "deep_research.research.runtime", fromlist=["RunBudget"]
        ).RunBudget(
            max_llm_calls=8,
            max_tool_calls=80,
            max_tokens=10000,
            wall_clock_s=30,
        )
    )
    calls: list[str] = []

    class Tools:
        def names(self) -> list[str]:
            return ["web_search"]

        async def call(self, name: str, arguments: dict[str, Any]) -> None:
            calls.append(name)
            raise AssertionError("recon must not search when max_recon_queries=0")

    class Client:
        chat = SimpleNamespace(completions=None)

        async def create(self, **_: Any) -> SimpleNamespace:
            return _resp({"terminology": [], "entities": []})

    client = Client()
    client.chat = SimpleNamespace(completions=client)
    router = SimpleNamespace(
        resolve=lambda role, **_: SimpleNamespace(client=client, model="m")
    )
    brief = ResearchBrief(original_query="q", must_cover_facets=["cost"])
    await run_recon("q", brief, "general", router, Tools(), tracker, cfg)
    assert calls == []


def test_owner_scoped_discard_also_removes_root_sidecar(tmp_path) -> None:
    state = ResearchState(query="q")
    save_checkpoint(state, "run_1", base_dir=tmp_path, owner="alice")
    (tmp_path / "run_1.user").write_text("alice", encoding="utf-8")
    discard_checkpoint("run_1", base_dir=tmp_path, owner="alice")
    assert not (tmp_path / "alice" / "run_1.json").exists()
    assert not (tmp_path / "run_1.user").exists()


def test_arxiv_only_citations_can_be_referenced_without_a_url() -> None:
    citation = Citation(
        url="https://example.org/landing", arxiv_id="2401.12345", title="Paper"
    )
    kept = filter_citations_to_referenced("See arxiv:2401.12345.", [citation])
    assert [c.title for c in kept] == ["Paper"]
    assert filter_citations_to_referenced("No references here.", [citation]) == []


def test_retracted_citation_is_excluded_with_visible_reason() -> None:
    citation = Citation(
        url="https://example.com/retracted",
        title="Retracted paper",
        source_id="src_1",
        retraction_status="retracted",
    )
    state = ResearchState(
        query="q",
        citations={citation.url: citation},
        sections={"sq1": [citation]},
        source_records={
            "src_1": SourceRecord(
                source_id="src_1",
                tool="scholarly_search",
                final_url=citation.url,
                access_status="available",
            )
        },
    )
    _drop_retracted_citations(state)
    assert state.citations == {}
    assert state.sections["sq1"] == []
    assert state.source_records["src_1"].access_status == "unsupported"
    assert any("retracted" in source.reason for source in state.blocked_sources)


@pytest.mark.asyncio
async def test_empty_query_does_not_leak_research_context() -> None:
    from deep_research.research.context import get_engine, get_profile

    before = (get_engine(), get_profile())
    await run_research(
        "",
        AgentTopConfig(),
        persist=False,
        engine="verified",
        profile="academic",
    )
    assert (get_engine(), get_profile()) == before


@pytest.mark.asyncio
async def test_policy_transport_installs_pinned_backend() -> None:
    transport = make_policy_transport()
    try:
        pool = transport._pool
        assert isinstance(pool._network_backend, PinnedDNSBackend)
    finally:
        await transport.aclose()


@pytest.mark.asyncio
async def test_verified_critic_no_work_stops_after_one_iteration(
    tmp_path, monkeypatch
) -> None:
    """A completed-coverage round whose critic proposes nothing must advance."""
    from deep_research.llm.tool_loop import ToolRegistry
    from deep_research.paths import verified as verified_module
    from deep_research.research.evidence import VerificationOutcome
    from deep_research.research.source_store import SourceTrackingRegistry

    cfg = AgentTopConfig()
    cfg.research.planning_enabled = False
    cfg.research.max_llm_calls = 20
    cfg.research.max_tool_calls = 20
    cfg.research.wall_clock_s = 60
    cfg.research.min_independent_sources["general"] = 1
    cfg.research.checkpoint_dir = str(tmp_path / "checkpoints")
    cfg.research.source_store_dir = str(tmp_path / "sources")
    cfg.agent.max_iterations = 2
    cfg.agent.max_subquestions = 2

    store = SourceStore(cfg.research.source_store_dir, "run_loop")
    await store.write_snapshot(
        source_id="src_1", text="The trial observed a 12% reduction."
    )
    tracked = SourceTrackingRegistry(ToolRegistry(), store)
    tracked.records["src_1"] = SourceRecord(
        source_id="src_1",
        tool="fetch_page",
        final_url="https://example.com/study",
        access_status="available",
    )
    tracker = RunBudgetTracker(run_budget_from_config(cfg))

    class Router:
        _budget = tracker

        def resolve(self, role: Any, **_: Any) -> SimpleNamespace:
            return SimpleNamespace(client=object(), model="fake", max_context_tokens=10000)

    async def fake_researcher(*_: Any, **__: Any) -> tuple[str, list[Citation], list]:
        return (
            "The trial observed a 12% reduction.",
            [
                Citation(
                    url="https://example.com/study",
                    title="Trial",
                    source_id="src_1",
                    confidence_score=0.9,
                )
            ],
            [],
        )

    async def fake_extract(
        state: ResearchState,
        store: SourceStore,
        records: dict,
        router: Any,
        tracker: RunBudgetTracker,
        config: AgentTopConfig,
        *,
        drain: bool = False,
    ) -> list[str]:
        state.source_records.update(records)
        if "cl_1" not in state.claims:
            state.claims["cl_1"] = Claim(
                id="cl_1",
                text="The trial observed a 12% reduction",
                facet_id="f1",
                status="supported",
            )
            state.evidence_spans["ev_1"] = EvidenceSpan(
                id="ev_1",
                source_id="src_1",
                quote="The trial observed a 12% reduction.",
                claim_id="cl_1",
                validation_status="verified",
            )
        return []

    critics = 0

    async def fake_critic(*_: Any, **__: Any) -> Critique:
        nonlocal critics
        critics += 1
        return Critique(sufficient=False, gaps=[], rationale="not convinced")

    async def fake_writer(*_: Any, **__: Any) -> str:
        return "The trial observed a 12% reduction."

    async def fake_verify(*_: Any, **__: Any) -> VerificationOutcome:
        return VerificationOutcome(status="supported")

    monkeypatch.setattr(verified_module, "_run_one_researcher_with_recall", fake_researcher)
    monkeypatch.setattr(verified_module, "_extract_new_evidence", fake_extract)
    monkeypatch.setattr(verified_module, "critic_review", fake_critic)
    monkeypatch.setattr(verified_module, "writer_write", fake_writer)
    monkeypatch.setattr(verified_module, "verify_and_repair_report", fake_verify)

    router = Router()
    router.models_used = {}
    report = await verified_module.verified_research(
        ClassifiedQuery(path=QueryPlan.deep, rationale="test"),
        "Does the trial show a reduction?",
        router,
        tracked,
        cfg,
        run_id="run_loop",
        path_name="deep",
        profile_override="general",
    )
    assert critics == 1
    assert report.iterations == 1
    assert report.coverage is not None
    assert any(
        "proposed no valid work" in gap for gap in report.coverage.open_gaps
    )


def test_token_counting_has_offline_fallback(monkeypatch) -> None:
    from deep_research.llm import tokens

    tokens.encoding_for_model.cache_clear()
    tokens._cl100k_encoding.cache_clear()

    def unavailable(*_: Any, **__: Any) -> None:
        raise OSError("network disabled")

    monkeypatch.setattr(tokens.tiktoken, "encoding_for_model", unavailable)
    monkeypatch.setattr(tokens.tiktoken, "get_encoding", unavailable)
    try:
        encoding = tokens.encoding_for_model("gpt-4")
        assert encoding.name == "cl100k_base"
        assert encoding.encode("") == []
        assert len(encoding.encode("hello world")) > 0
        assert tokens.count_message_tokens([], "gpt-4") == 2
        assert tokens.count_message_tokens(
            [{"role": "user", "content": "hello"}], "gpt-4"
        ) > 2
    finally:
        tokens.encoding_for_model.cache_clear()
        tokens._cl100k_encoding.cache_clear()
