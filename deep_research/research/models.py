"""Pydantic contracts shared by retrieval, evidence, planning, and reporting.

These models deliberately contain metadata and small normalized statements only.
Source snapshots (the retrieved text) live in the run-scoped ``SourceStore`` and
are referenced by ID; they are not serialized into checkpoints or prompts.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ProfileName = Literal["general", "academic", "applied", "mixed"]
AccessStatus = Literal["available", "blocked", "empty", "unsupported", "failed"]
EvidenceStatus = Literal[
    "supported", "partially_supported", "unsupported", "contradicted", "insufficient", "unverified"
]
FacetStatus = Literal["pending", "in_progress", "covered", "gap", "budget_exhausted"]
Relation = Literal["supports", "contradicts", "unclear"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResearchBrief(_Strict):
    """The question as understood before research; never replaces the original."""

    original_query: str
    intent: str = "explain"
    profile: ProfileName = "general"
    scope: str = ""
    time_window: str = ""
    jurisdiction: str = ""
    must_cover_facets: list[str] = Field(default_factory=list)
    exclusions: list[str] = Field(default_factory=list)
    audience: str = ""
    evidence_standard: str = ""
    deliverable: str = ""
    insufficient_if: list[str] = Field(default_factory=list)


class ResearchFacet(_Strict):
    id: str
    question: str
    priority: float = Field(default=0.5, ge=0.0, le=1.0)
    lane: str = "general"
    acceptance_criteria: list[str] = Field(default_factory=list)
    expected_evidence: str = ""
    dependencies: list[str] = Field(default_factory=list)
    status: FacetStatus = "pending"
    work_ids: list[str] = Field(default_factory=list)


class ReconReport(_Strict):
    """Landscape notes only; scouts must not write conclusions."""

    terminology: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    candidate_sources: list[str] = Field(default_factory=list)
    competing_positions: list[str] = Field(default_factory=list)
    feasibility_notes: list[str] = Field(default_factory=list)
    ambiguity_notes: list[str] = Field(default_factory=list)
    queries_run: list[str] = Field(default_factory=list)
    partial: bool = False


class SourceRecord(_Strict):
    """Provenance and immutable-store reference for one retrieved source."""

    source_id: str
    tool: str
    backend: str = ""
    requested_url: str = ""
    final_url: str = ""
    title: str = ""
    canonical_id: str = ""
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    content_type: str = ""
    access_status: AccessStatus = "available"
    content_hash: str = ""
    text_path: str = ""
    raw_path: str | None = None
    page_count: int | None = None
    error: str = ""


class SourceSnapshot(_Strict):
    """A frozen text snapshot returned by the store (not kept in checkpoints)."""

    source_id: str
    text: str
    content_hash: str = ""
    content_type: str = ""
    retrieved_at: datetime | None = None
    page_map: dict[str, str] = Field(default_factory=dict)


class EvidenceSpan(_Strict):
    id: str
    source_id: str
    quote: str
    claim: str = ""
    claim_id: str = ""
    start: int | None = None
    end: int | None = None
    page_or_section: str = ""
    extraction_method: str = "llm"
    validation_status: Literal["verified", "unverified", "not_found"] = "unverified"
    match_kind: str = ""
    explanation: str = ""


class Claim(_Strict):
    id: str
    text: str
    normalized: str = ""
    scope: str = ""
    as_of: str = ""
    units: str = ""
    facet_id: str = ""
    sub_question_id: str = ""
    importance: Literal["load_bearing", "supporting"] = "supporting"
    status: EvidenceStatus = "unverified"


class ClaimEvidence(_Strict):
    id: str
    claim_id: str
    evidence_id: str
    relation: Relation = "supports"
    independent_source_count: int = Field(default=1, ge=0)


class VerificationRecord(_Strict):
    id: str
    claim_id: str
    text: str = ""
    status: EvidenceStatus
    evidence_ids: list[str] = Field(default_factory=list)
    verifier: str = ""
    prompt_version: str = ""
    explanation: str = ""
    checked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class FacetCoverage(_Strict):
    facet_id: str
    status: FacetStatus = "pending"
    verified_claims: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    independent_sources: int = 0
    independent_keys: list[str] = Field(default_factory=list)


class CoverageReport(_Strict):
    facets: list[FacetCoverage] = Field(default_factory=list)
    open_gaps: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    budget_exhausted: bool = False


class RunBudget(_Strict):
    max_llm_calls: int = Field(default=40, ge=1)
    max_tool_calls: int = Field(default=80, ge=1)
    max_tokens: int = Field(default=400_000, ge=1)
    wall_clock_s: float = Field(default=1800.0, gt=0)
    max_paid_attempts: int = Field(default=40, ge=1)
    max_papers: int = Field(default=3, ge=0)
    max_subquestions: int = Field(default=12, ge=1)


class BudgetUsage(_Strict):
    llm_calls: int = 0
    tool_calls: int = 0
    paid_attempts: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0
    papers: int = 0
    budget_exhausted: bool = False


class RunManifest(_Strict):
    run_id: str = ""
    engine: str = "legacy"
    profile: str = ""
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    status: str = "running"
    config_hash: str = ""
    models: dict[str, str] = Field(default_factory=dict)
    prompt_hashes: dict[str, str] = Field(default_factory=dict)
    providers: dict[str, bool] = Field(default_factory=dict)
    usage: BudgetUsage = Field(default_factory=BudgetUsage)
    source_count: int = 0
    redacted_config: dict = Field(default_factory=dict)


__all__ = [
    "AccessStatus",
    "BudgetUsage",
    "Claim",
    "ClaimEvidence",
    "CoverageReport",
    "EvidenceSpan",
    "EvidenceStatus",
    "FacetCoverage",
    "FacetStatus",
    "ProfileName",
    "ReconReport",
    "Relation",
    "ResearchBrief",
    "ResearchFacet",
    "RunBudget",
    "RunManifest",
    "SourceRecord",
    "SourceSnapshot",
    "VerificationRecord",
]
