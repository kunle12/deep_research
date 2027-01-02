"""Offline tests for the blinded independent judge."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from deep_research.config import AgentTopConfig, SecondaryLLMConfig
from deep_research.research.judge import (
    JudgeEndpoint,
    JudgeError,
    aggregate_judgments,
    build_judge_messages,
    evidence_source_ids,
    judge_endpoint_from_config,
    judge_report,
    load_source_texts,
    parse_judgment,
)
from deep_research.research.runtime import SourceStore


def _endpoint() -> JudgeEndpoint:
    return JudgeEndpoint(
        base_url="http://titan:8081/v1",
        api_key="test",
        model="deepseek-v4.1-flash",
        timeout_s=30.0,
        max_tokens=1500,
        max_report_chars=5000,
        max_evidence_chars=3000,
    )


def _judgment(**overrides: Any) -> dict[str, Any]:
    base = {
        "abstention": "answered",
        "answer_usefulness": {"score": 3, "rationale": "useful"},
        "facets": [
            {"facet": "Facet A", "status": "covered", "rationale": "present"},
            {"facet": "Facet B", "status": "partial", "rationale": "partly present"},
        ],
        "claims": [
            {
                "text": "Claim one",
                "importance": "load_bearing",
                "verdict": "supported",
                "source_ids": ["src_a"],
                "rationale": "evidence",
            },
            {
                "text": "Claim two",
                "importance": "load_bearing",
                "verdict": "unsupported",
                "source_ids": [],
                "rationale": "contradicted",
            },
        ],
        "notes": "",
    }
    base.update(overrides)
    return base


def test_evidence_source_ids_puts_cited_first_and_prefers_full_documents() -> None:
    result = {
        "citations": [{"source_id": "src_cited"}],
        "sources": [
            {"source_id": "src_snippet", "content_type": "snippet", "access_status": "available"},
            {"source_id": "src_doc", "content_type": "text", "access_status": "available"},
            {"source_id": "src_failed", "access_status": "failed"},
        ],
    }
    ids = evidence_source_ids(result, max_sources=3)
    assert ids == ["src_cited", "src_doc", "src_snippet"]


def test_evidence_source_ids_prioritizes_urls_linked_in_markdown() -> None:
    result = {
        "markdown": "Claim supported by [source](https://example.test/doc).",
        "citations": [],
        "sources": [
            {"source_id": "src_snippet", "content_type": "snippet", "access_status": "available"},
            {
                "source_id": "src_doc",
                "content_type": "text",
                "final_url": "https://example.test/doc",
                "access_status": "available",
            },
        ],
    }
    assert evidence_source_ids(result, max_sources=2) == ["src_doc", "src_snippet"]


def test_judge_prompt_is_blinded_and_contains_task_and_evidence() -> None:
    task = {
        "query": "Does X cause Y?",
        "required_facets": ["Facet A", "Facet B"],
        "known_traps": ["trap-one"],
        "must_not_claim": ["forbidden-one"],
    }
    result = {
        "engine": "secret-arm-label",
        "verification_status": "secret-verification-label",
        "markdown": "Report says X causes Y [1].",
        "citations": [
            {
                "source_id": "src_a",
                "title": "Study A",
                "url": "https://example.test/a",
                "snippet": "Study snippet.",
            }
        ],
        "sources": [
            {
                "source_id": "src_a",
                "title": "Study A",
                "final_url": "https://example.test/a",
                "access_status": "available",
            }
        ],
    }
    messages = build_judge_messages(task, result, {"src_a": "Evidence text supports X->Y."}, _endpoint())
    prompt = messages[0]["content"] + messages[1]["content"]
    assert "Does X cause Y?" in prompt
    assert "Facet A" in prompt and "Facet B" in prompt
    assert "trap-one" in prompt and "forbidden-one" in prompt
    assert "Evidence text supports X->Y." in prompt
    assert "secret-arm-label" not in prompt
    assert "secret-verification-label" not in prompt
    assert "return strict JSON only" in messages[0]["content"]


def test_long_snapshot_uses_keyword_relevant_excerpt() -> None:
    task = {
        "query": "Does sodium reduction lower hypertension risk?",
        "required_facets": ["Sodium reduction and hypertension risk"],
        "known_traps": [],
        "must_not_claim": [],
    }
    irrelevant = "The archive catalog lists unrelated historical photographs. " * 80
    relevant = (
        "In the randomized trial, sodium reduction lowered hypertension risk "
        "for adults with high baseline intake."
    )
    result = {
        "markdown": "Report: sodium reduction lowered hypertension risk.",
        "citations": [
            {"source_id": "src_a", "title": "Trial", "url": "https://example.test/a"}
        ],
        "sources": [{"source_id": "src_a", "access_status": "available"}],
    }
    endpoint = JudgeEndpoint(
        base_url="http://titan:8081/v1",
        api_key="test",
        model="judge",
        max_report_chars=2000,
        max_evidence_chars=600,
    )
    messages = build_judge_messages(
        task, result, {"src_a": irrelevant + relevant}, endpoint
    )
    prompt = messages[0]["content"] + messages[1]["content"]
    assert "sodium reduction lowered hypertension risk" in prompt.lower()
    assert "unrelated historical photographs" not in prompt


def test_parse_judgment_accepts_fenced_json_and_normalizes_fields() -> None:
    raw = "```json\n" + json.dumps(_judgment()) + "\n```"
    parsed = parse_judgment(raw)
    assert parsed["abstention"] == "answered"
    assert parsed["answer_usefulness"]["score"] == 3
    assert parsed["claims"][0]["verdict"] == "supported"
    assert parsed["facets"][0]["status"] == "covered"

    with pytest.raises(JudgeError, match="did not contain"):
        parse_judgment("not json")
    with pytest.raises(JudgeError, match="empty"):
        parse_judgment("   ")


@pytest.mark.asyncio
async def test_judge_report_aligns_facets_and_records_usage() -> None:
    content = json.dumps(
        _judgment(
            facets=[
                {"facet": "Facet B", "status": "covered", "rationale": "B"},
                {"facet": "Facet A", "status": "missing", "rationale": "A"},
            ]
        )
    )

    class Completions:
        async def create(self, **kwargs: Any) -> SimpleNamespace:
            assert kwargs["temperature"] == 0
            assert kwargs["model"] == "deepseek-v4.1-flash"
            assert kwargs["extra_body"] == {"reasoning_effort": "none"}
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=content),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=80),
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    task = {"required_facets": ["Facet A", "Facet B"]}
    judged = await judge_report(
        task,
        {"markdown": "A report", "citations": [], "sources": []},
        {},
        _endpoint(),
        client=client,
    )
    assert judged["model"] == "deepseek-v4.1-flash"
    assert judged["usage"] == {"prompt_tokens": 120, "completion_tokens": 80}
    assert judged["evidence"]["source_texts"] == 0
    assert [facet["facet"] for facet in judged["facets"]] == ["Facet A", "Facet B"]
    assert judged["facets"][0]["status"] == "missing"
    assert judged["facets"][1]["status"] == "covered"


@pytest.mark.asyncio
async def test_judge_report_rejects_empty_judge_content() -> None:
    class Completions:
        async def create(self, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=""),
                        finish_reason="length",
                    )
                ],
                usage=None,
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    with pytest.raises(JudgeError, match="empty content"):
        await judge_report(
            {"required_facets": []},
            {"markdown": "A report"},
            {},
            _endpoint(),
            client=client,
        )


def test_aggregate_judgments_computes_rates_and_abstention() -> None:
    judgments = [
        _judgment(),
        _judgment(
            abstention="abstained",
            answer_usefulness={"score": 0, "rationale": "empty"},
            facets=[
                {"facet": "Facet A", "status": "missing", "rationale": ""},
                {"facet": "Facet B", "status": "missing", "rationale": ""},
            ],
            claims=[
                {
                    "text": "Claim three",
                    "importance": "load_bearing",
                    "verdict": "unverifiable",
                    "source_ids": [],
                    "rationale": "",
                }
            ],
        ),
        {"error": "endpoint timeout"},
    ]
    summary = aggregate_judgments(judgments)
    assert summary["tasks"] == 3
    assert summary["valid"] == 2
    assert summary["errors"] == 1
    assert summary["abstention_counts"] == {"answered": 1, "partial": 0, "abstained": 1}
    assert summary["abstained_rate"] == 0.5
    assert summary["usefulness_mean"] == 1.5
    assert summary["semantic_facet_coverage_mean"] == 0.375
    assert summary["load_bearing_claims"] == 3
    assert summary["supported_claims"] == 1
    assert summary["unsupported_claims"] == 1
    assert summary["unverifiable_claims"] == 1
    assert summary["supported_rate"] == 0.3333
    assert summary["unsupported_rate"] == 0.3333
    assert summary["not_supported_rate"] == 0.6667
    assert summary["mean_task_not_supported_rate"] == 0.75


def test_judge_endpoint_uses_secondary_when_available() -> None:
    cfg = AgentTopConfig()
    cfg.llm.secondary = SecondaryLLMConfig(
        enabled=False,
        base_url="http://titan:8081/v1",
        api_key="titan-key",
        model="deepseek v4 flash",
        timeout_s=123,
    )
    endpoint = judge_endpoint_from_config(cfg, timeout_s=45.0)
    assert endpoint.base_url == "http://titan:8081/v1"
    assert endpoint.api_key == "titan-key"
    assert endpoint.model == "deepseek v4 flash"
    assert endpoint.timeout_s == 45.0

    cfg.llm.secondary = None
    with pytest.raises(JudgeError, match=r"requires llm\.secondary"):
        judge_endpoint_from_config(cfg)
    explicit = judge_endpoint_from_config(
        cfg,
        base_url="http://judge:9000/v1",
        model="judge-model",
        timeout_s=20.0,
    )
    assert explicit.base_url == "http://judge:9000/v1"
    assert explicit.model == "judge-model"


@pytest.mark.asyncio
async def test_load_source_texts_reads_selected_snapshots(tmp_path) -> None:
    run_id = "run_judge_test"
    store = SourceStore(tmp_path / "sources", run_id)
    await store.write_snapshot(source_id="src_a", text="snapshot A text")
    texts = await load_source_texts(tmp_path / "sources", run_id, ["src_a", "src_missing"])
    assert texts == {"src_a": "snapshot A text"}


@pytest.mark.asyncio
async def test_load_source_texts_finds_owner_scoped_run_dir(tmp_path) -> None:
    run_id = "run_owner_test"
    store = SourceStore(tmp_path / "sources", run_id, owner="library")
    await store.write_snapshot(source_id="src_a", text="owner scoped snapshot")
    texts = await load_source_texts(tmp_path / "sources", run_id, ["src_a"])
    assert texts == {"src_a": "owner scoped snapshot"}
