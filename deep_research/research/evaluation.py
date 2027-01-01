"""Deterministic research-quality scoring for the golden-task harness.

The scorer distinguishes ``passed``, ``failed``, and ``not_evaluated``. Missing
results or legacy reports without provenance/verification produce the latter,
never a fabricated zero score.
"""

from __future__ import annotations

import re
from typing import Any, Literal
from urllib.parse import urlparse

from deep_research.citations import normalize_url

MetricStatus = Literal["passed", "failed", "not_evaluated"]

_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "into", "what", "when",
    "how", "why", "does", "should", "which", "about", "their", "there", "have",
    "must", "using", "used", "between", "under", "over", "most", "more", "less",
}


def _metric(status: MetricStatus, score: float | None = None, detail: str = "") -> dict:
    return {"status": status, "score": score, "detail": detail}


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]{2,}", (text or "").lower())
    return {w for w in words if w not in _STOP}


def _domain(url: str) -> str:
    try:
        host = (urlparse(url).hostname or "").lower().lstrip(".")
        if host.startswith("www."):
            host = host[4:]
        parts = host.split(".")
        return ".".join(parts[-2:]) if len(parts) >= 2 else host
    except Exception:
        return ""


def _sources(result: dict) -> list[dict]:
    return [s for s in (result.get("sources") or []) if isinstance(s, dict)]


def score_result(task: dict, result: dict | None) -> dict[str, Any]:
    """Score one task result. ``result=None`` means no recorded run."""
    metrics: dict[str, dict] = {}
    if result is None:
        reason = "no recorded result (live evaluation was not run)"
        for name in (
            "citation_validity",
            "facet_coverage",
            "unsupported_claim_rate",
            "source_diversity",
            "answer_usefulness",
            "latency_s",
            "token_cost",
        ):
            metrics[name] = _metric("not_evaluated", None, reason)
        return {"task_id": task.get("id", ""), "metrics": metrics, "status": "not_evaluated"}

    markdown = str(result.get("markdown") or "")
    citations = [c for c in (result.get("citations") or []) if isinstance(c, dict)]
    sources = [
        source
        for source in _sources(result)
        if str(source.get("access_status") or "available") == "available"
    ]

    # Citation validity: every citation must resolve to a captured source by ID
    # or by canonical URL. A URL string appearing in prose is not provenance.
    if not citations and not sources:
        metrics["citation_validity"] = _metric(
            "not_evaluated", None, "no citations or source provenance recorded"
        )
    else:
        by_id = {str(s.get("source_id")): s for s in sources if s.get("source_id")}
        by_url = {
            normalize_url(str(s.get("final_url") or s.get("requested_url") or ""))
            for s in sources
        }
        by_url.discard("")
        valid = 0
        for c in citations:
            sid = str(c.get("source_id") or "")
            url = normalize_url(str(c.get("url") or ""))
            if (sid and sid in by_id) or (url and url in by_url):
                valid += 1
        if citations:
            score = valid / len(citations)
            status: MetricStatus = "passed" if valid == len(citations) else "failed"
            metrics["citation_validity"] = _metric(
                status, round(score, 4), f"{valid}/{len(citations)} citations resolve to sources"
            )
        else:
            metrics["citation_validity"] = _metric(
                "not_evaluated", None, "no citations returned (abstention not scored here)"
            )

    # Facet coverage: deterministic keyword proxy against the task's required
    # facets. Semantic rubric judging is a separate optional dimension.
    required = [str(f) for f in (task.get("required_facets") or [])]
    if not markdown.strip() or not required:
        metrics["facet_coverage"] = _metric(
            "not_evaluated", None, "no markdown or no labeled facets"
        )
    else:
        body_tokens = _tokens(markdown)
        covered = 0
        for facet in required:
            ftoks = _tokens(facet)
            hits = len(ftoks & body_tokens)
            threshold = 1 if len(ftoks) <= 2 else 2
            if hits >= threshold:
                covered += 1
        score = covered / len(required)
        status = "passed" if score >= 0.75 else "failed"
        metrics["facet_coverage"] = _metric(
            status, round(score, 4),
            f"keyword proxy: {covered}/{len(required)} facets mentioned",
        )

    # Unsupported claim rate uses verification records, not prose heuristics.
    verification_status = str(result.get("verification_status") or "not_applied")
    if verification_status == "not_applied":
        metrics["unsupported_claim_rate"] = _metric(
            "not_evaluated", None, "verification was not applied to this report"
        )
    else:
        verified = int(result.get("verified_claim_count") or 0)
        unsupported = int(result.get("unsupported_claim_count") or 0)
        total = verified + unsupported
        if total == 0:
            metrics["unsupported_claim_rate"] = _metric(
                "not_evaluated", None, "no claims were evaluated"
            )
        else:
            rate = unsupported / total
            status = "passed" if rate <= 0.10 else "failed"
            metrics["unsupported_claim_rate"] = _metric(
                status, round(rate, 4), f"{unsupported}/{total} evaluated claims unsupported"
            )

    domains = {_domain(str(s.get("final_url") or s.get("requested_url") or "")) for s in sources}
    domains.discard("")
    if not domains:
        metrics["source_diversity"] = _metric(
            "not_evaluated", None, "no source domains recorded"
        )
    else:
        status = "passed" if len(domains) >= 2 else "failed"
        metrics["source_diversity"] = _metric(
            status, float(len(domains)), f"{len(domains)} distinct registrable domains"
        )

    metrics["answer_usefulness"] = _metric(
        "not_evaluated", None, "requires a calibrated LLM/human rubric judge"
    )

    raw_manifest = result.get("manifest")
    manifest: dict[str, Any] = raw_manifest if isinstance(raw_manifest, dict) else {}
    raw_usage = manifest.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    elapsed = usage.get("elapsed_s")
    if isinstance(elapsed, (int, float)):
        metrics["latency_s"] = _metric("passed", float(elapsed), "manifest wall-clock seconds")
    else:
        metrics["latency_s"] = _metric("not_evaluated", None, "no manifest timing recorded")
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    if prompt_tokens + completion_tokens > 0:
        metrics["token_cost"] = _metric(
            "passed", float(prompt_tokens + completion_tokens),
            "provider-reported or tracked prompt+completion tokens",
        )
    else:
        metrics["token_cost"] = _metric("not_evaluated", None, "no token usage recorded")

    statuses = {m["status"] for m in metrics.values()}
    if "failed" in statuses:
        overall = "failed"
    elif statuses == {"not_evaluated"}:
        overall = "not_evaluated"
    elif "passed" in statuses and "not_evaluated" in statuses:
        overall = "partial"
    else:
        overall = "passed"
    return {"task_id": task.get("id", ""), "metrics": metrics, "status": overall}


def summarize_scores(task_scores: list[dict]) -> dict[str, Any]:
    counts: dict[str, int] = {
        "passed": 0,
        "failed": 0,
        "partial": 0,
        "not_evaluated": 0,
    }
    for row in task_scores:
        status = row.get("status", "not_evaluated")
        counts[status if status in counts else "failed"] += 1
    metric_status: dict[str, dict[str, int]] = {}
    for row in task_scores:
        for name, metric in row.get("metrics", {}).items():
            bucket = metric_status.setdefault(name, {"passed": 0, "failed": 0, "not_evaluated": 0})
            bucket[metric.get("status", "not_evaluated")] += 1
    return {"tasks": len(task_scores), "status_counts": counts, "metric_status": metric_status}


__all__ = ["score_result", "summarize_scores"]
