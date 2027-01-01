"""Focused tests for the research upgrade milestones."""

from __future__ import annotations

import asyncio
import json
import re
import socket
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx

from deep_research.checkpoint import (
    _checkpoint_path,
    checkpoint_resume_allowed,
    load_checkpoint,
    save_checkpoint,
)
from deep_research.config import AgentTopConfig
from deep_research.llm.gate import GatedLLMClient, ProcessLLMGate
from deep_research.llm.router import FallbackClient
from deep_research.llm.tool_loop import ToolRegistry, ToolResult
from deep_research.research.evaluation import score_result
from deep_research.research.evidence import sanitize_report_citations, validate_quote
from deep_research.research.models import ResearchBrief
from deep_research.research.planning import apply_plan_patch, validate_plan
from deep_research.research.runtime import BudgetExceeded, RunBudget, RunBudgetTracker, SourceStore
from deep_research.research.scholarly import OpenAlexProvider, ScholarlyService
from deep_research.research.source_store import SourceTrackingRegistry
from deep_research.state import (
    Citation,
    ClassifiedQuery,
    PlanPatch,
    QueryPlan,
    ResearchFacet,
    ResearchPlan,
    ResearchState,
    SubQuestion,
)
from deep_research.tools.url_policy import URLPolicyError, validate_public_url


@pytest.mark.asyncio
async def test_url_policy_rejects_private_literals_and_mixed_dns() -> None:
    for bad in (
        "http://127.0.0.1/x",
        "http://169.254.169.254/latest",
        "http://[::1]/",
        "http://192.168.1.1/",
        "http://localhost/",
        "http://user:pass@example.com/",
        "ftp://example.com/x",
        "https://example.com:8443/x",
    ):
        with pytest.raises(URLPolicyError):
            await validate_public_url(bad)
    with pytest.raises(URLPolicyError):
        await validate_public_url(
            "https://rebind.example/x", resolver=lambda h, p: ["93.184.216.34", "127.0.0.1"]
        )
    assert await validate_public_url(
        "https://public.example/x", resolver=lambda h, p: ["93.184.216.34"]
    ) == "https://public.example/x"


@pytest.mark.asyncio
@respx.mock
async def test_fetch_page_revalidates_redirect_to_private() -> None:
    from deep_research.tools import build_tool_registry

    cfg = AgentTopConfig()
    cfg.fetch_page.cache_dir = "/tmp/unused-fetch-cache"
    respx.get("https://public.example/start").mock(
        return_value=httpx.Response(302, headers={"location": "http://127.0.0.1/admin"})
    )
    reg = await build_tool_registry(cfg)
    res = await reg.call("fetch_page", {"url": "https://public.example/start", "fresh": True})
    assert res.error and "URL_POLICY" in res.error


@pytest.mark.asyncio
async def test_pdf_containment_and_page_cap(tmp_path, monkeypatch) -> None:
    import deep_research.tools.pdf as pdf_tool
    from deep_research.tools import build_tool_registry

    root = tmp_path / "managed"
    root.mkdir()
    outside = tmp_path / "private.pdf"
    outside.write_bytes(b"%PDF-1.4\n%%EOF\n")
    link = root / "escape.pdf"
    link.symlink_to(outside)
    good = root / "good.pdf"
    good.write_bytes(b"%PDF-1.4\n%%EOF\n")
    cfg = AgentTopConfig()
    cfg.pdf_vision.allowed_pdf_roots = [str(root)]
    cfg.pdf_vision.max_render_pages = 3
    reg = await build_tool_registry(cfg)
    res = await reg.call("pdf_extract_text", {"file_path": str(outside)})
    assert res.error and "outside" in res.error
    res = await reg.call("pdf_extract_text", {"file_path": str(link)})
    assert res.error and "outside" in res.error
    seen: list[int] = []

    def fake_render(path, pages, dpi, poppler):
        seen.append(pages)
        return []

    monkeypatch.setattr(pdf_tool, "_sync_render", fake_render)
    res = await reg.call("pdf_render_pages", {"file_path": str(good), "max_pages": 999})
    assert res.error is None
    assert seen == [3]
    assert not any("private.pdf" in r for r in reg.names())


@pytest.mark.asyncio
async def test_source_store_capture_and_quote_validation(tmp_path) -> None:
    store = SourceStore(tmp_path / "sources", "run_abc")
    reg = ToolRegistry()

    async def fetch(url: str, **_: Any) -> ToolResult:
        return ToolResult(
            content="The trial found a 12% reduction in events.",
            citations=[Citation(url=url, title="Trial", snippet="abstract")],
            raw_html="<p>raw</p>",
        )

    reg.register("fetch_page", fetch, {"type": "function", "name": "fetch_page"})
    tracked = SourceTrackingRegistry(reg, store)
    result = await tracked.call("fetch_page", {"url": "https://example.com/trial"})
    assert result.source_id in tracked.records
    assert result.citations[0].source_id == result.source_id
    snap = await store.read_snapshot(result.source_id)
    assert snap and "12% reduction" in snap.text
    status, start, _end, kind = validate_quote(snap.text, "The trial found a 12% reduction in events.")
    assert status == "verified" and start == 0 and kind == "exact"
    status2, _, _, _ = validate_quote(snap.text, "The trial found a 15% reduction in events.")
    assert status2 == "not_found"
    ws_status, _, _, kind = validate_quote(snap.text, "The  trial\nfound a 12% reduction")
    assert ws_status == "verified" and kind == "whitespace_normalized"


def test_sanitize_removes_fabricated_inline_urls() -> None:
    state = ResearchState(query="q")
    state.source_records["src_1"] = __import__(
        "deep_research.research.models", fromlist=["SourceRecord"]
    ).SourceRecord(source_id="src_1", tool="fetch", final_url="https://real.example/a")
    md = "Real [ok](https://real.example/a) and fake [bad](https://fake.example/x) plus https://fake.example/y."
    clean, removed = sanitize_report_citations(md, state)
    assert "https://real.example/a" in clean
    assert "https://fake.example/x" not in clean
    assert "https://fake.example/y" not in clean
    assert "bad" in clean
    assert len(removed) == 2


@pytest.mark.asyncio
async def test_budget_reservation_and_atomic_parallel_charges() -> None:
    tracker = RunBudgetTracker(RunBudget(max_llm_calls=4, max_tool_calls=4, max_tokens=1000, wall_clock_s=30))
    await tracker.reserve("verification", llm_calls=2)
    await tracker.charge_llm()
    await tracker.charge_llm()
    with pytest.raises(BudgetExceeded):
        await tracker.charge_llm()
    await tracker.release("verification")
    await tracker.charge_llm()

    tracker2 = RunBudgetTracker(RunBudget(max_llm_calls=2, max_tool_calls=2, max_tokens=1000, wall_clock_s=30))
    results = await asyncio.gather(
        *[asyncio.shield(tracker2.charge_llm()) for _ in range(3)], return_exceptions=True
    )
    assert sum(isinstance(r, BudgetExceeded) for r in results) == 1
    assert tracker2.usage.llm_calls == 2


@pytest.mark.asyncio
async def test_process_gate_caps_concurrent_requests() -> None:
    gate = ProcessLLMGate(1)
    active = 0
    peak = 0

    class Completions:
        async def create(self, **_: Any):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))

    inner = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    client = GatedLLMClient(inner, gate)
    await asyncio.gather(*[client.chat.completions.create(model="m") for _ in range(4)])
    assert peak == 1


def test_checkpoint_run_id_validation_and_owner_scoping(tmp_path) -> None:
    state = ResearchState(query="q")
    save_checkpoint(state, "../escape", base_dir=tmp_path)
    assert not (tmp_path / "escape.json").exists()
    save_checkpoint(state, "run_ok", base_dir=tmp_path, owner="alice")
    assert _checkpoint_path("run_ok", base_dir=tmp_path, owner="alice").exists()
    assert load_checkpoint("run_ok", base_dir=tmp_path, owner="bob") is None
    loaded, meta = load_checkpoint("run_ok", base_dir=tmp_path, owner="alice")
    assert loaded is not None and meta["schema_version"] == 2


def test_checkpoint_rejects_cross_engine_and_profile_resume(tmp_path) -> None:
    state = ResearchState(query="q", profile="general")
    save_checkpoint(
        state, "run_legacy", base_dir=tmp_path, engine="legacy", profile="general"
    )
    loaded, meta = load_checkpoint("run_legacy", base_dir=tmp_path)
    assert loaded is not None
    assert checkpoint_resume_allowed(meta, loaded, engine="verified", profile="general") is False
    assert checkpoint_resume_allowed(meta, loaded, engine="legacy") is True
    save_checkpoint(
        state, "run_verified", base_dir=tmp_path, engine="verified", profile="academic"
    )
    loaded, meta = load_checkpoint("run_verified", base_dir=tmp_path)
    assert loaded is not None
    assert checkpoint_resume_allowed(meta, loaded, engine="verified", profile="academic") is True
    assert checkpoint_resume_allowed(meta, loaded, engine="verified", profile="general") is False
    assert checkpoint_resume_allowed(meta, loaded, engine="legacy") is False


def test_source_store_rejects_unsafe_owner(tmp_path) -> None:
    with pytest.raises(ValueError):
        SourceStore(tmp_path / "sources", "run_1", owner="../../escape")


def test_plan_validator_rejects_missing_facet_duplicate_and_overbudget() -> None:
    brief = ResearchBrief(original_query="q", must_cover_facets=["cost", "latency"])
    plan = ResearchPlan(
        facets=[ResearchFacet(id="f1", question="cost analysis")],
        sub_questions=[SubQuestion(id="sq1", question="q", facet_id="f1")],
        disconfirming_queries=["counter"],
        budget_allocated_llm=99,
        budget_allocated_tool=1,
    )
    errors = validate_plan(plan, brief, max_llm_calls=10, max_tool_calls=10, max_subquestions=4)
    assert any("missing required facet" in e for e in errors)
    assert any("LLM budget" in e for e in errors)
    plan2 = ResearchPlan(
        facets=[ResearchFacet(id="f1", question="cost analysis"), ResearchFacet(id="f2", question="latency analysis")],
        sub_questions=[
            SubQuestion(id="sq1", question="cost", facet_id="f1"),
            SubQuestion(id="sq2", question="cost", facet_id="f2"),
        ],
        disconfirming_queries=["counter"],
        budget_allocated_llm=2,
        budget_allocated_tool=2,
    )
    errors2 = validate_plan(plan2, brief, max_llm_calls=10, max_tool_calls=10, max_subquestions=4)
    assert any("duplicate sub-question" in e for e in errors2)


def test_replan_versions_respect_cap_and_question_limit() -> None:
    state = ResearchState(
        query="q",
        plan=ResearchPlan(
            facets=[ResearchFacet(id="f1", question="cost")],
            sub_questions=[SubQuestion(id="sq1", question="cost", facet_id="f1")],
        ),
    )
    patch = PlanPatch(
        reason="gap",
        add_questions=[SubQuestion(id="sq2", question="latency", facet_id="f1")],
    )
    accepted, _ = apply_plan_patch(state, patch, max_subquestions=1, max_plan_versions=2)
    assert accepted is False
    accepted, _ = apply_plan_patch(state, patch, max_subquestions=2, max_plan_versions=2)
    assert accepted is True and state.plan.version == 2
    assert apply_plan_patch(state, patch, max_subquestions=3, max_plan_versions=2)[0] is False


@pytest.mark.asyncio
@respx.mock
async def test_scholarly_search_date_filter_dedupe_and_retraction() -> None:
    cfg = AgentTopConfig()
    oa = OpenAlexProvider(cfg)
    respx.get("https://api.openalex.org/works").mock(
        return_value=httpx.Response(
            200,
            json={
                "meta": {"count": 2},
                "results": [
                    {
                        "id": "https://openalex.org/W1",
                        "doi": "https://doi.org/10.10/ABC",
                        "title": "Retracted study",
                        "publication_year": 2012,
                        "is_retracted": True,
                        "authorships": [{"author": {"display_name": "A. Author"}}],
                        "primary_location": {"source": {"display_name": "Journal"}},
                        "referenced_works": ["https://openalex.org/W9"],
                    }
                ],
            },
        )
    )
    works, has_more, unsupported, next_offset = await oa.search(
        "topic", limit=1, from_year=2010, to_year=2015, sort="date", venue="Journal"
    )
    request = respx.get("https://api.openalex.org/works").calls[0].request
    from urllib.parse import unquote

    decoded = unquote(str(request.url))
    assert "from_publication_date:2010-01-01" in decoded
    assert "to_publication_date:2015-12-31" in decoded
    assert works[0].retracted is True and works[0].doi == "10.10/abc"
    assert has_more is True and "venue" in unsupported
    assert works[0].references == ["openalex:W9"]
    assert next_offset == 1


@pytest.mark.asyncio
async def test_scholarly_service_merges_duplicate_doi_richer_metadata() -> None:
    cfg = AgentTopConfig()
    svc = ScholarlyService(cfg)
    from deep_research.research.scholarly import ScholarlyWork

    a = ScholarlyWork(canonical_id="openalex:W1", title="Short", doi="10.1/x", providers=["openalex"])
    b = ScholarlyWork(
        canonical_id="doi:10.1/x", title="Long richer title", authors=["Ada"], year=2020,
        abstract="full abstract", doi="10.1/x", providers=["crossref"],
    )
    merged = svc._merge([a, b])
    assert len(merged) == 1
    assert merged[0].title == "Short" or merged[0].authors == ["Ada"]
    assert merged[0].providers == ["openalex", "crossref"]


def test_evaluation_distinguishes_not_evaluated_and_failed() -> None:
    task = {"id": "t1", "required_facets": ["cost analysis"]}
    missing = score_result(task, None)
    assert missing["status"] == "not_evaluated"
    assert all(m["status"] == "not_evaluated" for m in missing["metrics"].values())
    bad = score_result(
        task,
        {
            "markdown": "A claim.",
            "citations": [{"url": "https://fabricated.example/x", "source_id": "src_fake"}],
            "sources": [{"source_id": "src_real", "final_url": "https://real.example"}],
            "verification_status": "not_applied",
        },
    )
    assert bad["metrics"]["citation_validity"]["status"] == "failed"
    assert bad["metrics"]["unsupported_claim_rate"]["status"] == "not_evaluated"


# ---------------------------------------------------------------------------
# End-to-end verified engine with deterministic fake LLM/tool doubles
# ---------------------------------------------------------------------------


class _Msg:
    def __init__(self, content: str = "", tool_calls: list | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls


class _Resp:
    def __init__(self, content: str = "", tool_calls: list | None = None) -> None:
        self.choices = [SimpleNamespace(message=_Msg(content, tool_calls))]
        self.usage = SimpleNamespace(prompt_tokens=5, completion_tokens=5)


class _ToolCall:
    def __init__(self, name: str, arguments: dict) -> None:
        self.id = "call_1"
        self.type = "function"
        self.function = SimpleNamespace(name=name, arguments=json.dumps(arguments))


class _FakeClient:
    def __init__(self) -> None:
        self.researcher_turns = 0
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs: Any):
        messages = kwargs.get("messages") or []
        prompt = "\n".join(str(m.get("content") or "") for m in messages if isinstance(m, dict))
        if "research sub-agent" in prompt:
            self.researcher_turns += 1
            if self.researcher_turns == 1:
                return _Resp(tool_calls=[_ToolCall("fetch_page", {"url": "https://example.com/study"})])
            return _Resp(
                json.dumps(
                    {
                        "answer": "Creatine improved memory in the trial <https://example.com/study>.",
                        "citations": [
                            {"url": "https://example.com/study", "title": "Trial", "confidence_score": 0.9}
                        ],
                    }
                )
            )
        if "Create a research brief" in prompt:
            return _Resp(
                json.dumps(
                    {
                        "original_query": "Does creatine improve memory?",
                        "intent": "evaluate",
                        "profile": "general",
                        "must_cover_facets": ["creatine memory effect"],
                        "evidence_standard": "source-supported",
                    }
                )
            )
        if "Create a budgeted, testable research plan" in prompt:
            return _Resp(
                json.dumps(
                    {
                        "facets": [
                            {
                                "id": "f1",
                                "question": "creatine memory effect",
                                "priority": 0.9,
                                "lane": "authoritative",
                                "acceptance_criteria": ["memory outcome supported"],
                            }
                        ],
                        "sub_questions": [
                            {
                                "id": "sq1",
                                "question": "What evidence links creatine to memory?",
                                "tool_hint": "general-web",
                                "facet_id": "f1",
                                "lane": "authoritative",
                            }
                        ],
                        "lane_allocations": {"authoritative": 5},
                        "disconfirming_queries": ["creatine memory null result"],
                        "acceptance_criteria": ["source-backed memory claim"],
                        "stop_conditions": ["facet covered"],
                        "must_not_claim": ["no unsupported dose claims"],
                        "budget_allocated_llm": 6,
                        "budget_allocated_tool": 8,
                    }
                )
            )
        if "Extract atomic factual claims" in prompt:
            sid = prompt.split("SOURCE_ID: ", 1)[1].split("\n", 1)[0].strip()
            return _Resp(
                json.dumps(
                    {
                        "claims": [
                            {
                                "claim": "Creatine improved memory in the trial",
                                "source_id": sid,
                                "quote": "Creatine improved memory in the trial.",
                                "stance": "supports",
                                "facet_id": "f1",
                            }
                        ]
                    }
                )
            )
        if "Independently verify each extracted claim" in prompt:
            return _Resp(
                json.dumps(
                    {
                        "claims": [
                            {
                                "claim_id": "cl_1",
                                "status": "supported",
                                "explanation": "quote entails claim",
                            }
                        ]
                    }
                )
            )
        if "research critic" in prompt:
            return _Resp(json.dumps({"sufficient": True, "gaps": [], "rationale": "covered"}))
        if "final research report writer" in prompt or "Revise the report" in prompt:
            return _Resp(
                "# Creatine and memory\n\n"
                "Creatine improved memory in the trial [source](https://example.com/study)."
            )
        if "You verify report sentences" in prompt:
            claim_ids = [int(x) for x in re.findall(r"CLAIM_ID: (\d+)", prompt)]
            return _Resp(
                json.dumps(
                    {
                        "claims": [
                            {
                                "claim_id": cid,
                                "status": "supported",
                                "explanation": "entailed",
                            }
                            for cid in claim_ids
                        ]
                    }
                )
            )
        return _Resp(json.dumps({"ok": True}))


class _FakeRouter:
    def __init__(self, client: _FakeClient, budget: RunBudgetTracker) -> None:
        self.client = client
        self._budget = budget
        self.models_used = {}

    def resolve(self, role: Any, *, has_images: bool = False):
        from deep_research.llm.router import ResolvedLLM

        self.models_used[getattr(role, "value", str(role))] = "fake"
        return ResolvedLLM(self.client, "fake", 131072, "primary")


@pytest.mark.asyncio
async def test_verified_engine_end_to_end_quote_backed_report(tmp_path) -> None:
    from deep_research.paths.verified import verified_research

    cfg = AgentTopConfig()
    cfg.research.engine = "verified"
    cfg.research.recon_enabled = False
    cfg.research.max_llm_calls = 20
    cfg.research.max_tool_calls = 20
    cfg.research.wall_clock_s = 60
    cfg.research.source_store_dir = str(tmp_path / "sources")
    cfg.research.checkpoint_dir = str(tmp_path / "checkpoints")
    cfg.research.min_independent_sources["general"] = 1
    cfg.agent.max_iterations = 1
    cfg.agent.max_subquestions = 2

    raw_tools = ToolRegistry()

    async def fetch(url: str, **_: Any) -> ToolResult:
        return ToolResult(
            content="Creatine improved memory in the trial. Participants took 5 g daily.",
            citations=[Citation(url=url, title="Creatine Trial", snippet="abstract")],
        )

    raw_tools.register("fetch_page", fetch, {"type": "function", "name": "fetch_page"})
    store = SourceStore(cfg.research.source_store_dir, "verify_run_1")
    tracked = SourceTrackingRegistry(raw_tools, store)
    tracker = RunBudgetTracker(
        __import__("deep_research.research.runtime", fromlist=["run_budget_from_config"]).run_budget_from_config(cfg)
    )
    client = _FakeClient()
    router = _FakeRouter(client, tracker)
    classified = ClassifiedQuery(path=QueryPlan.deep, rationale="test", search_hint="creatine memory")
    report = await verified_research(
        classified,
        "Does creatine improve memory?",
        router,
        tracked,
        cfg,
        run_id="verify_run_1",
        path_name="deep",
        profile_override="general",
    )
    assert report.engine == "verified"
    assert report.profile == "general"
    assert report.verification_status == "supported"
    assert report.verified_claim_count >= 1
    assert report.evidence and report.evidence[0].validation_status == "verified"
    assert report.evidence[0].evidence == "Creatine improved memory in the trial."
    assert report.sources and report.sources[0].source_id == report.evidence[0].source_id
    assert report.citations and report.citations[0].source_id == report.evidence[0].source_id
    assert "https://example.com/study" in report.markdown
    assert tracker.usage.llm_calls <= cfg.research.max_llm_calls
    assert tracker.usage.tool_calls <= cfg.research.max_tool_calls


@pytest.mark.asyncio
async def test_fallback_client_records_token_usage() -> None:
    class Completions:
        async def create(self, **_: Any):
            return SimpleNamespace(
                choices=[],
                usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
            )

    sec = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    prim = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    tracker = RunBudgetTracker(
        RunBudget(max_llm_calls=4, max_tool_calls=4, max_tokens=10000, wall_clock_s=30)
    )
    fb = FallbackClient(sec, prim, "prim", budget=tracker)
    await fb.chat.completions.create(model="sec", messages=[{"role": "user", "content": "hi"}])
    assert tracker.usage.llm_calls == 1
    assert tracker.usage.prompt_tokens == 11
    assert tracker.usage.completion_tokens == 7
    assert tracker._reserved_tokens == 0


@pytest.mark.asyncio
async def test_extractor_cannot_self_attest_supported_claim(tmp_path) -> None:
    from deep_research.research.evidence import extract_round_evidence
    from deep_research.research.models import ResearchFacet, SourceRecord

    store = SourceStore(tmp_path / "src", "run_ev")
    snap = await store.write_snapshot(source_id="src_1", text="A 12% reduction was observed.")
    assert snap.content_hash
    record = SourceRecord(
        source_id="src_1",
        tool="fetch_page",
        final_url="https://example.com/study",
        access_status="available",
    )
    state = ResearchState(
        query="q",
        plan=ResearchPlan(facets=[ResearchFacet(id="f1", question="effect")]),
    )

    class Client:
        chat = SimpleNamespace(completions=None)

        async def create(self, **kwargs: Any):
            prompt = "\n".join(
                str(m.get("content") or "")
                for m in kwargs.get("messages", [])
                if isinstance(m, dict)
            )
            if "Extract atomic factual claims" in prompt:
                return _Resp(
                    json.dumps(
                        {
                            "claims": [
                                {
                                    "claim": "A 15% reduction was observed",
                                    "source_id": "src_1",
                                    "quote": "A 12% reduction was observed.",
                                    "stance": "supports",
                                    "facet_id": "f1",
                                }
                            ]
                        }
                    )
                )
            return _Resp(
                json.dumps(
                    {
                        "claims": [
                            {
                                "claim_id": "cl_1",
                                "status": "unsupported",
                                "explanation": "quote says 12%, claim says 15%",
                            }
                        ]
                    }
                )
            )

    client = Client()
    client.chat = SimpleNamespace(completions=client)
    errors, verified = await extract_round_evidence(
        state, store, {"src_1": record}, ["src_1"], client, "m"
    )
    assert state.claims["cl_1"].status == "unsupported"
    assert state.evidence == [] and verified == []
    assert errors and "src_1" in state.extracted_source_ids


@pytest.mark.asyncio
async def test_long_failed_sentence_is_removed_in_full(tmp_path) -> None:
    from deep_research.research.evidence import verify_and_repair_report

    store = SourceStore(tmp_path / "src", "run_long")
    sentence = "The study found " + ("x" * 900) + " and reported a 50% effect."
    markdown = "# Report\n\n" + sentence

    class Client:
        chat = SimpleNamespace(completions=None)

        async def create(self, **_: Any):
            return _Resp(
                json.dumps(
                    {"claims": [{"claim_id": 0, "status": "unsupported", "explanation": "no"}]}
                )
            )

    client = Client()
    client.chat = SimpleNamespace(completions=client)
    outcome = await verify_and_repair_report(
        markdown, ResearchState(query="q"), store, client, "m", max_claims=24, repair_enabled=True
    )
    assert outcome.repaired_markdown is not None
    assert "reported a 50% effect" not in outcome.repaired_markdown
    assert "[claim removed" in outcome.repaired_markdown
    assert outcome.status == "insufficient"  # no supported sentence remains


def test_coverage_independence_collapses_duplicate_urls() -> None:
    from deep_research.research.evidence import build_coverage
    from deep_research.research.models import Claim, EvidenceSpan, ResearchFacet, SourceRecord

    state = ResearchState(
        query="q", plan=ResearchPlan(facets=[ResearchFacet(id="f1", question="effect")])
    )
    for i, sid in enumerate(("src_a", "src_b"), start=1):
        state.source_records[sid] = SourceRecord(
            source_id=sid, tool="fetch_page", final_url="https://Example.com/study/"
        )
        state.claims[f"cl_{i}"] = Claim(id=f"cl_{i}", text="effect", facet_id="f1", status="supported")
        state.evidence_spans[f"ev_{i}"] = EvidenceSpan(
            id=f"ev_{i}",
            source_id=sid,
            quote="q",
            claim_id=f"cl_{i}",
            validation_status="verified",
        )
    cov = build_coverage(state, min_independent_sources=1)
    assert cov.facets[0].independent_sources == 1
    assert cov.facets[0].independent_keys == ["url:https://example.com/study"]


def test_replan_lane_change_keeps_revised_facet() -> None:
    state = ResearchState(
        query="q",
        plan=ResearchPlan(
            facets=[ResearchFacet(id="f1", question="old", lane="authoritative")],
            sub_questions=[SubQuestion(id="sq1", question="old", facet_id="f1")],
        ),
    )
    patch = PlanPatch(
        reason="revise",
        revise_facets=[ResearchFacet(id="f1", question="new", lane="authoritative")],
        lane_changes={"f1": "context"},
    )
    accepted, _ = apply_plan_patch(state, patch, max_subquestions=4, max_plan_versions=3)
    assert accepted
    facet = state.plan.facets[0]
    assert facet.question == "new" and facet.lane == "context"


@pytest.mark.asyncio
async def test_recon_marks_budget_exhausted_partial() -> None:
    from deep_research.research.planning import run_recon

    cfg = AgentTopConfig()
    cfg.research.recon_enabled = True
    tracker = RunBudgetTracker(RunBudget(max_llm_calls=8, max_tool_calls=80, max_tokens=10000, wall_clock_s=30))

    class Tools:
        def names(self):
            return ["web_search"]

        async def call(self, name: str, arguments: dict):
            return ToolResult(content="", error="BUDGET_EXHAUSTED: run deadline expired")

    class Client:
        chat = SimpleNamespace(completions=None)

        async def create(self, **_: Any):
            return _Resp(
                json.dumps(
                    {
                        "terminology": [],
                        "entities": [],
                        "candidate_sources": [],
                        "competing_positions": [],
                        "feasibility_notes": [],
                        "ambiguity_notes": [],
                    }
                )
            )

    client = Client()
    client.chat = SimpleNamespace(completions=client)
    router = SimpleNamespace(
        resolve=lambda role, **_: SimpleNamespace(client=client, model="m")
    )
    brief = ResearchBrief(original_query="q", must_cover_facets=["cost", "latency"])
    recon, err = await run_recon("q", brief, "general", router, Tools(), tracker, cfg)
    assert recon.partial is True
    assert err == ""


@pytest.mark.asyncio
async def test_pinned_dns_backend_rejects_private_at_connect_time(monkeypatch) -> None:
    from httpcore import ConnectError

    from deep_research.tools.url_policy import PinnedDNSBackend

    backend = PinnedDNSBackend()
    assert await backend._resolve_public("8.8.8.8", 443) == "8.8.8.8"
    with pytest.raises(ConnectError):
        await backend._resolve_public("127.0.0.1", 443)

    def fake_getaddrinfo(host, port, *args, **kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(ConnectError):
        await backend._resolve_public("rebind.test", 443)


@pytest.mark.asyncio
async def test_browser_navigation_fail_closed_by_default() -> None:
    from deep_research.tools import build_tool_registry

    cfg = AgentTopConfig()
    reg = await build_tool_registry(cfg)
    res = await reg.call("browser_navigate", {"url": "https://example.com"})
    assert res.error and "allow_navigation" in res.error


def test_fallback_plan_never_truncates_required_facets() -> None:
    from deep_research.research.planning import fallback_plan

    brief = ResearchBrief(original_query="q", must_cover_facets=["cost", "latency"])
    plan = fallback_plan("q", brief, "general", breadth=1, reason="test")
    assert len(plan.facets) == 2
    assert len(plan.sub_questions) == 2
    assert {f.question for f in plan.facets} == {"cost", "latency"}


def test_coverage_rebuild_preserves_recorded_gaps() -> None:
    from deep_research.paths.verified import _rebuild_coverage
    from deep_research.research.models import CoverageReport

    state = ResearchState(
        query="q",
        plan=ResearchPlan(facets=[ResearchFacet(id="f1", question="cost")]),
        coverage=CoverageReport(open_gaps=["critic recorded gap"]),
    )
    _rebuild_coverage(state, 1)
    assert "critic recorded gap" in state.coverage.open_gaps
