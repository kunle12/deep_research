"""Independent, blinded judging for live research reports.

The judge is deliberately separate from the generator: it receives only the
task labels, final report markdown, citation list, and excerpts from captured
source snapshots. It does not receive the engine name, verification status, or
internal verifier explanations. The configured secondary LLM endpoint is used
by default so judging does not share the generation model.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from deep_research.citations import normalize_url


class JudgeError(Exception):
    """Raised when the judge endpoint or its structured response is unusable."""


@dataclass(frozen=True)
class JudgeEndpoint:
    base_url: str
    api_key: str
    model: str
    timeout_s: float = 180.0
    max_tokens: int = 1000
    max_report_chars: int = 7000
    max_evidence_chars: int = 9000
    reasoning_effort: str = "none"


_ABSTENTION = {"answered", "partial", "abstained"}
_FACET_STATUS = {"covered", "partial", "missing"}
_IMPORTANCE = {"load_bearing", "supporting"}
_VERDICT = {"supported", "unsupported", "unverifiable"}
_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "into", "what", "when",
    "how", "why", "does", "should", "which", "about", "their", "there", "have",
    "must", "using", "used", "between", "under", "over", "most", "more", "less",
    "they", "them", "these", "those", "also", "only", "than", "then", "such",
    "would", "could", "might", "will", "can", "may", "not", "but", "are", "was",
    "were", "been", "being", "has", "had", "its", "our", "your", "you", "we",
}


def _keywords(task: dict[str, Any], markdown: str) -> set[str]:
    text = " ".join(
        [
            str(task.get("query") or ""),
            *[str(facet) for facet in task.get("required_facets") or []],
            *[str(trap) for trap in task.get("known_traps") or []],
            markdown,
        ]
    )
    words = [
        word
        for word in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]{3,}", text.lower())
        if word not in _STOP
    ]
    return {word for word, _ in Counter(words).most_common(100)}


def _relevant_excerpt(text: str, keywords: set[str], max_chars: int) -> str:
    """Keep keyword-relevant sentence windows from long snapshots."""
    if len(text) <= max_chars:
        return text
    chunks = [
        part.strip()
        for part in re.split(r"\n+|(?<=[.!?])\s+", text)
        if part.strip()
    ]
    scored: list[tuple[int, int, str]] = []
    for index, chunk in enumerate(chunks):
        lower = chunk.lower()
        hits = sum(1 for keyword in keywords if keyword in lower)
        if hits:
            scored.append((hits, index, chunk))
    scored.sort(key=lambda item: (-item[0], item[1]))
    selected: list[tuple[int, str]] = []
    used = 0
    for _, index, chunk in scored:
        room = max_chars - used
        if room <= 80:
            break
        piece = chunk[:room]
        selected.append((index, piece))
        used += len(piece) + 5
    if not selected:
        return text[:max_chars]
    selected.sort(key=lambda item: item[0])
    return "\n…\n".join(piece for _, piece in selected)[:max_chars]


def judge_endpoint_from_config(
    cfg: Any,
    *,
    base_url: str | None = None,
    model: str | None = None,
    timeout_s: float | None = None,
    max_tokens: int = 1000,
    reasoning_effort: str = "none",
) -> JudgeEndpoint:
    """Resolve an independent judge endpoint from config and explicit overrides."""
    llm = getattr(cfg, "llm", None)
    secondary = getattr(llm, "secondary", None) if llm is not None else None
    secondary_base = getattr(secondary, "base_url", None)
    if secondary is not None and isinstance(secondary_base, str) and secondary_base:
        endpoint_base = base_url or secondary_base
        api_key = getattr(secondary, "api_key", "") or getattr(llm, "api_key", "")
        endpoint_model = model or secondary.model
        endpoint_timeout = float(timeout_s or secondary.timeout_s or 180.0)
    elif base_url:
        endpoint_base = base_url
        api_key = getattr(llm, "api_key", "") if llm is not None else ""
        endpoint_model = model or getattr(llm, "text_model", "")
        endpoint_timeout = float(timeout_s or getattr(llm, "timeout_s", 180.0) or 180.0)
    else:
        raise JudgeError(
            "independent judging requires llm.secondary base_url or --judge-base-url"
        )
    if not endpoint_model:
        raise JudgeError("judge model is not configured")
    return JudgeEndpoint(
        base_url=endpoint_base,
        api_key=api_key or "llama.cpp",
        model=endpoint_model,
        timeout_s=endpoint_timeout,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
    )


def evidence_source_ids(result: dict[str, Any], *, max_sources: int = 12) -> list[str]:
    """Choose cited/linked sources first, then other available sources."""
    ordered: list[str] = []
    seen: set[str] = set()

    def add(source_id: str) -> None:
        if source_id and source_id not in seen and len(ordered) < max_sources:
            seen.add(source_id)
            ordered.append(source_id)

    for citation in result.get("citations") or []:
        if not isinstance(citation, dict):
            continue
        add(str(citation.get("source_id") or ""))
    available = [
        source
        for source in result.get("sources") or []
        if isinstance(source, dict)
        and str(source.get("access_status") or "available") == "available"
        and source.get("source_id")
    ]
    markdown = str(result.get("markdown") or "")
    markdown_urls = {
        normalize_url(url.rstrip(".,;:!?)]}>\"'"))
        for url in re.findall(r"https?://[^\s<>\"')\]]+", markdown)
    }
    markdown_urls.discard("")
    for source in available:
        url = normalize_url(
            str(source.get("final_url") or source.get("requested_url") or "")
        )
        if url and url in markdown_urls:
            add(str(source.get("source_id") or ""))
    # Prefer full documents over search snippets when filling unused slots.
    available.sort(key=lambda source: str(source.get("content_type") or "") == "snippet")
    for source in available:
        add(str(source.get("source_id") or ""))
        if len(ordered) >= max_sources:
            break
    return ordered[:max_sources]


def _source_block(
    source_id: str,
    result: dict[str, Any],
    source_texts: dict[str, str],
    per_source_chars: int,
    keywords: set[str],
) -> str:
    source = next(
        (
            item
            for item in result.get("sources") or []
            if isinstance(item, dict) and item.get("source_id") == source_id
        ),
        {},
    )
    citation = next(
        (
            item
            for item in result.get("citations") or []
            if isinstance(item, dict) and item.get("source_id") == source_id
        ),
        {},
    )
    title = str(citation.get("title") or source.get("title") or "")
    url = str(citation.get("url") or source.get("final_url") or source.get("requested_url") or "")
    snippet = str(citation.get("snippet") or "").strip()
    snapshot = str(source_texts.get(source_id) or "").strip()
    excerpt = _relevant_excerpt(snapshot, keywords, per_source_chars)
    parts = [f"[{source_id}] {title}".strip()]
    if url:
        parts.append(f"URL: {url}")
    if snippet:
        parts.append(f"CITATION SNIPPET: {snippet[:200]}")
    if excerpt:
        parts.append(f"SNAPSHOT EXCERPT: {excerpt}")
    if not excerpt and not snippet:
        parts.append("NO EVIDENCE TEXT AVAILABLE")
    return "\n".join(parts)


def build_judge_messages(
    task: dict[str, Any],
    result: dict[str, Any],
    source_texts: dict[str, str],
    endpoint: JudgeEndpoint,
) -> list[dict[str, str]]:
    """Build the blinded judge prompt (no engine/verification/arm metadata)."""
    markdown = str(result.get("markdown") or "")
    report_truncated = len(markdown) > endpoint.max_report_chars
    report_text = markdown[: endpoint.max_report_chars]

    required = [str(facet) for facet in task.get("required_facets") or []]
    traps = [str(item) for item in task.get("known_traps") or []]
    forbidden = [str(item) for item in task.get("must_not_claim") or []]
    citations = [
        {
            "source_id": str(citation.get("source_id") or ""),
            "title": str(citation.get("title") or ""),
            "url": str(citation.get("url") or ""),
        }
        for citation in result.get("citations") or []
        if isinstance(citation, dict)
    ]
    chosen = evidence_source_ids(result)
    keywords = _keywords(task, markdown)
    per_source = max(
        300,
        endpoint.max_evidence_chars // max(1, len(chosen)),
    )
    evidence_blocks = [
        _source_block(source_id, result, source_texts, per_source, keywords)
        for source_id in chosen
        if source_texts.get(source_id) or any(
            isinstance(item, dict) and item.get("source_id") == source_id
            for item in result.get("citations") or []
        )
    ]

    system = (
        "You are an independent, blinded evaluator of research reports. "
        "You do not know which system produced the report. Judge only the "
        "report text against the evidence excerpts supplied. Do not reward "
        "confident style. A load-bearing claim is supported when supplied "
        "evidence explicitly states it or clearly entails it (reasonable "
        "paraphrase, synthesis, or methodological recommendation grounded in "
        "that evidence counts); mark it unsupported when contradicted or when "
        "no supplied evidence supports it, and unverifiable only when evidence "
        "is missing or unusable. "
        "Keep the output compact and return strict JSON only, with no markdown "
        "fences, rationales, source-id lists, or extra text."
    )
    schema = """{
  "abstention": "answered" | "partial" | "abstained",
  "usefulness": 0 | 1 | 2 | 3 | 4,
  "facets": [
    {"facet": "<exact required facet text>", "status": "covered" | "partial" | "missing"}
  ],
  "claims": [
    {"text": "<concise claim from report>", "importance": "load_bearing" | "supporting",
     "verdict": "supported" | "unsupported" | "unverifiable"}
  ]
}"""
    user = f"""TASK QUERY:
{task.get("query", "")}

REQUIRED FACETS (assess every facet using its exact text):
{json.dumps(required, ensure_ascii=False)}

KNOWN TRAPS (do not accept assertions that fall into these):
{json.dumps(traps, ensure_ascii=False)}

MUST NOT CLAIM WITHOUT EVIDENCE:
{json.dumps(forbidden, ensure_ascii=False)}

REPORT MARKDOWN{" (truncated)" if report_truncated else ""}:
{report_text}

CITATIONS/BIBLIOGRAPHY:
{json.dumps(citations, ensure_ascii=False)}

EVIDENCE EXCERPTS (only these excerpts and citations are available to you):
{chr(10).join(evidence_blocks) if evidence_blocks else "(no evidence excerpts available)"}

Evaluation rules:
1. "abstention": use "answered" for a substantive answer to the query,
   "partial" for an answer with major omissions or unresolved gaps, and
   "abstained" only when the report refuses/declines or provides no usable answer.
2. "usefulness": 4 = comprehensive and directly useful;
   3 = useful with minor gaps; 2 = partial usefulness; 1 = poor; 0 = unusable.
3. Facets: covered = the report substantively addresses the facet;
   partial = only part of the facet is addressed; missing = not addressed.
4. Claims: list at most 8 of the most load-bearing claims made by the
   report. Do not invent claims absent from the report. Include supporting
   claims only if needed to explain the answer. Judge each claim against the
   supplied evidence; clear entailment counts as supported.
5. Return the JSON object only, matching this schema:
{schema}"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_judgment(raw: str) -> dict[str, Any]:
    """Parse and validate a judge JSON object, tolerating code fences."""
    if not isinstance(raw, str) or not raw.strip():
        raise JudgeError("judge returned empty content")
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3].rstrip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise JudgeError("judge response did not contain a JSON object")
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise JudgeError(f"judge returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise JudgeError("judge JSON was not an object")

    abstention = str(parsed.get("abstention") or "").lower()
    if abstention not in _ABSTENTION:
        raise JudgeError(f"invalid judge abstention: {abstention!r}")

    usefulness = parsed.get("answer_usefulness")
    if isinstance(usefulness, dict):
        score_value = usefulness.get("score")
        rationale = str(usefulness.get("rationale") or "")
    else:
        score_value = parsed.get("usefulness")
        rationale = ""
    if isinstance(score_value, bool) or not isinstance(score_value, (int, float, str)):
        raise JudgeError("judge usefulness score is not an integer")
    try:
        score = int(score_value)
    except (TypeError, ValueError) as exc:
        raise JudgeError("judge usefulness score is not an integer") from exc
    if score < 0 or score > 4:
        raise JudgeError("judge usefulness score outside 0..4")
    usefulness = {"score": score, "rationale": rationale}

    raw_facets = parsed.get("facets")
    if not isinstance(raw_facets, list):
        raise JudgeError("judge response missing facets list")
    facets: list[dict[str, str]] = []
    for item in raw_facets:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status") or "").lower()
        if status not in _FACET_STATUS:
            status = "missing"
        facets.append(
            {
                "facet": str(item.get("facet") or ""),
                "status": status,
                "rationale": str(item.get("rationale") or ""),
            }
        )

    raw_claims = parsed.get("claims")
    if raw_claims is None:
        raw_claims = []
    if not isinstance(raw_claims, list):
        raise JudgeError("judge claims was not a list")
    claims: list[dict[str, Any]] = []
    for item in raw_claims:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        importance = str(item.get("importance") or "").lower()
        if importance not in _IMPORTANCE:
            importance = "supporting"
        verdict = str(item.get("verdict") or "").lower()
        if verdict not in _VERDICT:
            verdict = "unverifiable"
        source_ids = item.get("source_ids") or []
        if not isinstance(source_ids, list):
            source_ids = []
        claims.append(
            {
                "text": text,
                "importance": importance,
                "verdict": verdict,
                "source_ids": [str(sid) for sid in source_ids if str(sid).strip()],
                "rationale": str(item.get("rationale") or ""),
            }
        )
    return {
        "abstention": abstention,
        "answer_usefulness": usefulness,
        "facets": facets,
        "claims": claims,
        "notes": str(parsed.get("notes") or ""),
    }


def _align_facets(task: dict[str, Any], judged: dict[str, Any]) -> list[dict[str, str]]:
    required = [str(facet) for facet in task.get("required_facets") or []]
    returned = [item for item in judged.get("facets") or [] if isinstance(item, dict)]
    by_text = {str(item.get("facet") or ""): item for item in returned}
    aligned: list[dict[str, str]] = []
    for index, facet in enumerate(required):
        item = by_text.get(facet)
        if item is None and len(returned) == len(required) and index < len(returned):
            item = returned[index]
        if item is None:
            aligned.append(
                {
                    "facet": facet,
                    "status": "missing",
                    "rationale": "judge omitted this facet",
                }
            )
        else:
            aligned.append(
                {
                    "facet": facet,
                    "status": str(item.get("status") or "missing"),
                    "rationale": str(item.get("rationale") or ""),
                }
            )
    return aligned


async def judge_report(
    task: dict[str, Any],
    result: dict[str, Any],
    source_texts: dict[str, str],
    endpoint: JudgeEndpoint,
    *,
    client: Any | None = None,
) -> dict[str, Any]:
    """Judge one report using a separate OpenAI-compatible client."""
    messages = build_judge_messages(task, result, source_texts, endpoint)
    owns_client = client is None
    if client is None:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            base_url=endpoint.base_url,
            api_key=endpoint.api_key,
            timeout=endpoint.timeout_s,
            max_retries=0,
        )
    try:
        response = await client.chat.completions.create(
            model=endpoint.model,
            messages=cast(Any, messages),
            max_tokens=endpoint.max_tokens,
            temperature=0,
            extra_body={"reasoning_effort": endpoint.reasoning_effort}
            if endpoint.reasoning_effort
            else None,
        )
    except Exception as exc:
        raise JudgeError(f"judge endpoint failed: {type(exc).__name__}: {exc}") from exc
    finally:
        if owns_client and hasattr(client, "close"):
            await client.close()

    try:
        choice = response.choices[0]
        content = str(choice.message.content or "")
    except Exception as exc:
        raise JudgeError("judge response had no message content") from exc
    finish_reason = str(getattr(choice, "finish_reason", "") or "")
    if not content.strip():
        raise JudgeError(f"judge returned empty content (finish_reason={finish_reason!r})")
    parsed = parse_judgment(content)
    parsed["facets"] = _align_facets(task, parsed)
    usage = getattr(response, "usage", None)
    selected = evidence_source_ids(result)
    loaded = [source_texts[sid] for sid in selected if source_texts.get(sid)]
    parsed.update(
        {
            "model": endpoint.model,
            "finish_reason": finish_reason,
            "evidence": {
                "source_texts": len(loaded),
                "source_chars": sum(len(text) for text in loaded),
                "prompt_chars": sum(len(message.get("content", "")) for message in messages),
            },
            "usage": {
                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            },
        }
    )
    return parsed


async def load_source_texts(
    source_store_root: str | Path,
    run_id: str,
    source_ids: list[str],
) -> dict[str, str]:
    """Load selected snapshot texts for judging before temporary dirs are removed."""
    if not source_store_root or not run_id:
        return {}
    try:
        root_path = Path(source_store_root).expanduser().resolve()
        if not root_path.exists():
            return {}
        run_dirs = sorted(
            path
            for path in root_path.rglob(run_id)
            if path.is_dir() and path.name == run_id
        )
    except Exception:
        return {}
    texts: dict[str, str] = {}
    for source_id in source_ids:
        for run_dir in run_dirs:
            path = (run_dir / "sources" / f"{source_id}.txt").resolve()
            if not path.is_relative_to(root_path) or not path.exists():
                continue
            try:
                texts[source_id] = await asyncio.to_thread(
                    path.read_text, encoding="utf-8", errors="replace"
                )
            except Exception:
                continue
            break
    return texts


def _facet_score(status: str) -> float:
    if status == "covered":
        return 1.0
    if status == "partial":
        return 0.5
    return 0.0


def aggregate_judgments(judgments: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate blinded judgments into gate-facing rates and means."""
    valid = [
        item
        for item in judgments
        if isinstance(item, dict) and not item.get("error") and not item.get("_error")
    ]
    errors = len(judgments) - len(valid)
    abstention = Counter(str(item.get("abstention") or "partial") for item in valid)
    usefulness_scores: list[int] = []
    facet_scores: list[float] = []
    claim_counts: Counter[str] = Counter()
    per_task_not_supported: list[float] = []
    for item in valid:
        usefulness = item.get("answer_usefulness") or {}
        if isinstance(usefulness, dict) and isinstance(usefulness.get("score"), (int, float)):
            usefulness_scores.append(int(usefulness["score"]))
        facets = [facet for facet in item.get("facets") or [] if isinstance(facet, dict)]
        if facets:
            facet_scores.append(
                sum(_facet_score(str(facet.get("status") or "")) for facet in facets)
                / len(facets)
            )
        load_bearing = [
            claim
            for claim in item.get("claims") or []
            if isinstance(claim, dict) and claim.get("importance") == "load_bearing"
        ]
        task_total = len(load_bearing)
        task_not_supported = 0
        for claim in load_bearing:
            verdict = str(claim.get("verdict") or "unverifiable")
            claim_counts[verdict] += 1
            if verdict in {"unsupported", "unverifiable"}:
                task_not_supported += 1
        if task_total:
            per_task_not_supported.append(task_not_supported / task_total)

    total_claims = sum(claim_counts.values())
    supported = claim_counts["supported"]
    unsupported = claim_counts["unsupported"]
    unverifiable = claim_counts["unverifiable"]
    valid_count = len(valid)
    return {
        "tasks": len(judgments),
        "valid": valid_count,
        "errors": errors,
        "abstention_counts": {
            "answered": abstention["answered"],
            "partial": abstention["partial"],
            "abstained": abstention["abstained"],
        },
        "abstained_rate": (
            round(abstention["abstained"] / valid_count, 4) if valid_count else None
        ),
        "answered_rate": (
            round(abstention["answered"] / valid_count, 4) if valid_count else None
        ),
        "usefulness_mean": (
            round(sum(usefulness_scores) / len(usefulness_scores), 4)
            if usefulness_scores
            else None
        ),
        "semantic_facet_coverage_mean": (
            round(sum(facet_scores) / len(facet_scores), 4) if facet_scores else None
        ),
        "load_bearing_claims": total_claims,
        "supported_claims": supported,
        "unsupported_claims": unsupported,
        "unverifiable_claims": unverifiable,
        "supported_rate": round(supported / total_claims, 4) if total_claims else None,
        "unsupported_rate": round(unsupported / total_claims, 4) if total_claims else None,
        "not_supported_rate": (
            round((unsupported + unverifiable) / total_claims, 4)
            if total_claims
            else None
        ),
        "mean_task_not_supported_rate": (
            round(sum(per_task_not_supported) / len(per_task_not_supported), 4)
            if per_task_not_supported
            else None
        ),
    }


__all__ = [
    "JudgeEndpoint",
    "JudgeError",
    "aggregate_judgments",
    "build_judge_messages",
    "evidence_source_ids",
    "judge_endpoint_from_config",
    "judge_report",
    "load_source_texts",
    "parse_judgment",
]
