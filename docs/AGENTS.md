# Code Agent Reference

This document captures architectural decisions, patterns, and conventions for
future AI coding agents working on this codebase. Read this first before making
changes.

---

## Architecture Overview

- **Language**: Python 3.11–3.13, async-first, `uv` package manager
- **Orchestration**: raw `asyncio` — no LangGraph/LangChain/AutoGen
- **Entrypoint**: `await run_research(query, config, *, persist=None) -> Report` in `agent.py`
- **CLI**: thin typer shell in `cli/app.py`
- **Config**: strict pydantic `AgentTopConfig` loaded from `config.yaml` at startup

### Directory layout (key files)

| File | Purpose |
|------|---------|
| `config.py` | All pydantic config schemas |
| `state.py` | Core data models: `Citation`, `ResearchState`, `ToolName` |
| `tools/registry.py` | `build_tool_registry()` — wires all tools |
| `tools/web_search.py` | Tavily + SearXNG web search |
| `tools/scholar.py` | Serper + SearXNG Google Scholar search |
| `tools/blog_search.py` | Tavily + direct-domain blog search |
| `tools/browser.py` | Playwright MCP headless browser |
| `tools/arxiv.py` | arxiv.org search + PDF download |
| `tools/fetch_page.py` | httpx + trafilatura page fetch |
| `paths/deep.py` | Deep research path (planner→researcher→critic→writer) with the critic-driven deep paper-analysis pass; checkpoint resume |
| `paths/academic.py` | Academic citation-graph path (uses the shared PDF helpers in `nodes/paper_analysis.py`) |
| `nodes/researcher.py` | One sub-question researcher: tool loop + used-only citation gating + strict final-answer parsing |
| `nodes/critic.py` | Deep-path critic: sufficient/gaps + `papers_to_analyze` (deep PDF selection) |
| `nodes/paper_analysis.py` | Shared PDF pipeline (`download_pdf_once`, `extract_text`, `render_pages`, `fetch_paper_text_fallback` — factored from `academic.py`) + `analyze_paper_deep` + `run_paper_analysis_pass` + `format_deep_analysis_context` |
| `nodes/analyze_paper.py` | Vision-aware structured paper analysis (adaptive image batching) — used by academic + deep paths |
| `citations.py` | URL normalization (`normalize_url`, `extract_urls_from_markdown`), used-only bibliography filter (`filter_citations_to_referenced`), bibliography/graph/BibTeX renderers |
| `checkpoint.py` | JSON checkpoint save/load for crash recovery of deep research state |
| `util.py` | Shared tiny helpers: `coerce_float()` (tolerant float parsing for LLM/API output) + `strip_arxiv_version()`. Import these — do NOT copy the body into new modules |
| `nodes/auto_tag.py` | Post-synthesis LLM call — extracts 3-5 topic tags from query + report |
| `nodes/evidence.py` | Dedicated pre-writer claim/quote/stance extraction pass (`agent.evidence_pass`) |
| `prompts/auto_tag.txt` | Prompt template for auto-tag extraction |
| `prompts/evidence_extract.txt` | Prompt template for evidence extraction |
| `prompts/glossary_extract.txt` | Prompt template for glossary extraction |
| `llm/tool_loop.py` | LLM tool-calling loop with `run_with_tools()`; per-call timeout via `ToolRegistry.call`; `ScopedToolRegistry` for per-researcher tool isolation; context management with summarisation at 75% of max context window |
| `webui/app.py` | P12.5 web UI app factory: `create_app(config_path, *, backend, research_runner)`; lifespan-owned storage, CSP headers, static mount |
| `webui/jobs.py` | In-memory `ResearchJobManager` — runs `run_research` as an asyncio task, broadcasts phase/step events to SSE subscribers; optional fire-and-forget webhook POST (`webhook_url`) on job done/error with `job_id`, `research_id`, report markdown, artifact/reference counts |
| `webui/routers/library.py` | Library browsing API (reports, tags, artifacts, search, stats, PDF/markdown serving) |
| `webui/routers/research.py` | Research job API: start (optional `webhook_url`), status, cancel, SSE stream |
| `accounts/` | Global account layer (multi-user): `store.py` AccountStore over `registry.db` (users/sessions/email_tokens), `service.py` AuthService (register/verify/login/reset, session mint/resolve, rate limiting), `passwords.py` Argon2id, `emails.py` SMTP/console senders, `bootstrap.py` owner provisioning + legacy library migration + `resolve_user_library_config` (CLI/microservice seam) |
| `library/storage/registry.py` | `LibraryRegistry` — per-user lazy `StorageBackend` (SQLite `users/<user_id>/index.db` or Postgres schema `library_<user_id>`) + `StaticLibraryRegistry` for single-user/injected backends |
| `docs/REST_API.md` | Human-readable REST API reference for the web UI + microservice; committed OpenAPI snapshots in `deep_research/api.openapi.json` and `deep_research/microservice.openapi.json`. Regenerate them with `app.openapi()` whenever a router/model changes |
| `webui/static/` | Vanilla-JS SPA (no build step): `markdown.js` safe parser/renderer, views for list/report/research |

---

## Tool Registration Pattern

Every tool is registered via the `register(reg: ToolRegistry, config: AgentTopConfig)`
pattern. The `build_tool_registry()` in `registry.py` calls each tool's `register()`
conditionally based on config flags.

**Conventions:**
- Tool callables are `async def _call(query, max_results=10, **_) -> ToolResult`
- The schema is a dict constant (`SCHEMA` / `SEARCH_SCHEMA`) at module level
- Errors return `ToolResult(error=...)` — never raise to the LLM caller
- Citations are `Citation(...)` objects attached to `ToolResult.citations`

---

## Dynamic Refinement Pattern (deep path)

Researchers can emit refinement requests mid-loop via a `refine` tool. Three
actions: `drill_deeper` (new sub-question), `chase_reference` (follow a URL),
`revise_strategy` (best-effort self-correction hint — no enforcement).

**Key architecture decisions:**

- **`ScopedToolRegistry`** (`llm/tool_loop.py`): wraps the shared `ToolRegistry`
  so each parallel researcher gets its own `refine` tool + collector without
  mutating the shared registry (which raises on duplicate registration).
  `run_with_tools` accepts any object with `.schemas()` and `.call()`.
- **`SubQuestion.refinement_depth`**: separate from `depth` (academic-mode
  recursion). Prevents semantic overload between the two paths.
- **Three-level cap hierarchy**: `max_refinement_per_researcher` (per call),
  `max_total_refinements_per_iteration` (per iteration, in `flush_refinements`),
  `max_refinement_depth` (recursive nesting).
- **The per-iteration cap is soft**: `flush_refinements()` moves up to
  `max_total` refinements into the plan and keeps the overflow `pending` for
  the next iteration — capped-out refinements are never dropped.
- **Refinements are researched even if the critic says "sufficient"**: the
  deep loop only stops when there is no pending refinement work left.
- **Normalized dedup**: `absorb_refinements` compares `.strip().lower()` question
  text to catch case/whitespace variants.
- **`research()` returns a 4-tuple**: `(answer_md, citations, refinements, blocked_sources)`.
  `paths/deep.py` accepts 2-, 3-, and 4-tuples for backward compatibility.

---

## Citation Hygiene Pattern (researcher.py + citations.py + report/markdown.py)

Reports only cite sources that were actually used — search hits the researcher
merely saw must never reach the bibliography.

- **Researcher gating** (`nodes/researcher.py::_gate_citations`): after the tool
  loop, only tool-returned citations whose URL is referenced in the answer
  markdown OR explicitly listed in the final JSON `citations` array are returned.
  JSON entries only enrich matching tool metadata; they never create provenance.
  **Never synthesize a `Citation` from a prose URL or model-listed URL.** Tool-result
  citations are candidates; unused ones are dropped. The result is capped at
  `max_citations_per_researcher` (prose-referenced first, then by confidence).
- **Strict final-answer parsing** (`_parse_final_assistant`): only the LAST
  message counts as the answer, and only if it is an assistant message with
  content and NO `tool_calls`. If the turn budget expired mid-tool-call, the
  researcher raises `RuntimeError("researcher produced no final answer")` so the
  deep loop retries/marks the sub-question stuck instead of shipping intermediate
  chatter ("Let me search for that.") as a draft.
- **Bibliography = body-referenced** (`citations.py::filter_citations_to_referenced`):
  a citation is kept only if its URL appears in the report markdown OR it is
  referenced by arXiv id (`arxiv:ID` / `abs/ID` — academic mode cites Scholar
  hits this way). Applied when building the deep `Report.citations` and again at
  render time (`report/markdown.py`) as defense in depth for every path.
- **URL matching helpers live ONLY in `citations.py`**: `normalize_url()`
  (strips delimiters/trailing punctuation/trailing slash, lowercases) and
  `extract_urls_from_markdown()` (handles `<url>` autolinks, `[url]` text,
  `[label](url)`, bare URLs). Do NOT re-implement URL regexes in new modules.
- **Citation style is inline autolinks** `<https://…>` in prompts
  (`prompts/writer.txt`, `quick_summary.txt`, `researcher.txt`, `nodes/writer.py`)
  — `[https://…]` is not valid Markdown link syntax and must not be instructed.
- **fetch_page never attaches citations to error results** — only successful
  extractions carry a `Citation`.

---

## Deep Paper Analysis Pattern (critic-selected full PDF analysis)

The deep-path critic decides which arXiv papers deserve full PDF analysis;
analyses enrich the final report (Phase 1) and feed the research loop (Phase 2).

**Flow** (see also the "Deep Paper Analysis Pattern" section below):

```
researchers -> critic (sufficient? gaps? papers_to_analyze?)
  -> run_paper_analysis_pass (after critic, BEFORE sufficient/break checks)
  -> state.deep_analyses[arxiv_id] = PaperAnalysis
  -> writer prompt gets "Deep paper analyses" section (rendered FIRST)
  -> next critic round + later researchers receive the digest (Phase 2)
```

**Selection** (`nodes/critic.py` + `prompts/critic.txt`):
- `_render_paper_candidates(state)` builds the candidate table from arxiv
  citations in `state.citations`: title, first author + year, ~250-char abstract,
  `referenced_by_count` (distinct drafts mentioning the paper — the cheap
  "notable referencing" signal), `cited_by_count` when known. Excludes already-
  analyzed/requested papers; capped at 40. Key references of analyzed papers
  become candidates (Phase 2).
- Prompt task 4: select using abstract relevance / notable referencing /
  foundational status; `[]` when nothing qualifies. Task 5 (Phase 2): use the
  analyses digest to propose follow-up gaps and key-reference nominations.
- Validation: arXiv-ID pattern only; priority clamped to [0,1]; dedupe by id
  keeping highest priority; scholar/web-only entries rejected (v1 analyzes
  downloadable arXiv PDFs only).

**Pipeline** (`nodes/paper_analysis.py`):
- Shared PDF helpers factored from `academic.py` — `download_pdf_once`,
  `extract_text`, `render_pages`, `fetch_paper_text_fallback` — ONE implementation
  for both paths. Do not add diverging copies back to `academic.py`.
- `analyze_paper_deep`: full PDF (text + optional vision when
  `pdf_vision.enabled`) -> abstract-only via `arxiv_resolve` -> skip.
- `run_paper_analysis_pass`:
  - Filter by `deep_analysis_min_priority`, dedupe, sort by priority desc.
  - **The cap bounds the whole RUN, not a single pass invocation**: remaining
    budget = `deep_analysis_max_papers` − `len(state.deep_analysis_requested)`.
    Subtracting the already-requested set is what prevents N critic rounds from
    analyzing N×cap papers. Never make this a per-call cap.
  - Mark selected ids in `state.deep_analysis_requested` BEFORE running (no
    same-run retry, even on failure — the set persists across checkpoints).
  - Run under `asyncio.Semaphore(deep_analysis_concurrency)`, each paper wrapped
    in `asyncio.wait_for(..., timeout=deep_analysis_timeout_s)`.
  - Library cache: reuse a prior `analyze_paper` analysis via
    `_cached_analysis`/`_analysis_from_row` when
    `deep_analysis_use_library_cache` (string key-references are validated
    against the arXiv-ID pattern).
  - Success: store in `state.deep_analyses`, absorb a citation for the paper,
    archive PDF + `record_analysis` in the library. Failures are logged/skipped —
    a failed analysis must never fail the deep run.

**Writer integration** (`nodes/writer.py`):
- The "Deep paper analyses" section is rendered FIRST in
  `_render_sections_for_prompt` (before sub-question drafts). The renderer is
  now token-budgeted: analyses are individually capped, all sub-question
  headings are always preserved, and only draft bodies are clipped. Do not
  reintroduce a whole-blob character truncation that can drop questions.

**Phase 2 feedback**:
- Critic's sections blob includes `format_deep_analysis_context(state.deep_analyses)`.
- `paths/deep.py::_run_one_researcher_with_recall` receives a per-iteration
  snapshot of `state.deep_analyses` and appends the digest to `prior_context`.
  Use a `None` default + init inside the function (a `dict(...)` default is a
  mutable-default bug).

---

## Evidence Extraction Pattern (pre-writer structured claims)

`nodes/evidence.py` runs a dedicated JSON-only pass after the deep loop and
before the writer (`agent.evidence_pass`, default on). It turns drafts +
citations into `EvidenceItem` rows (claim, quote, source URL, stance,
confidence) plus a cross-source `contradictions` list.

- Input is the token-budgeted writer digest (`_render_sections_for_prompt` +
  `_render_citations_for_prompt`), so the pass sees the same evidence the writer
  does without a second giant prompt.
- The writer renders an `## Evidence table` section before drafts and uses it to
  ground numbers/claims and surface conflicts.
- Non-fatal: any LLM/parse failure returns empty lists; a finished report is
  never discarded because of this enrichment pass.
- Keep this pattern separate from the writer prompt — the glossary success shows
  dedicated structured passes work better than mixing extraction with synthesis.

**Verified engine (source-backed path):** `research/evidence.py` extracts claims
from selected run snapshots (`SourceStore`) and validates every quote in code
(exact substring, then whitespace-normalized). Only validated spans become
writer-visible `state.evidence`; rejected spans remain in the ledger as
unverified/unsupported. The legacy draft-based pass above must never be
presented as source-supported verification. See the Research Upgrade Pattern
below.

## Relevance Gating Pattern (ingest-time topic filtering)

Misclassified documents are filtered at ingest time so irrelevant material never
reaches the report, the citation graph, or the personal library. The LLM-scored
`relevance_score` is the single currency across all gates.

- **Persisted**: `analyses.relevance_score REAL` (SQLite + Postgres, added by
  idempotent migration — `sqlite_backend._migrate_analyses_relevance_score`,
  Postgres `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`). `writer.record_analysis`
  maps `relevance_score` from the analysis dict. Stored rows are rankable in
  recall / search / the web UI.
- **Academic seed pre-gate** (`nodes/seed_relevance.py::filter_relevant_seeds`):
  one batch LLM call scores seed candidates (title + abstract only) BEFORE any
  PDF download / full analysis; seeds below `academic.seed_relevance_threshold`
  (0.7) are dropped so keyword-overlap papers never consume `max_papers` slots
  or library storage. Non-fatal: LLM failure keeps all seeds. The per-paper
  `key_reference_threshold` gate in the academic loop remains the backstop.
- **Deep-path gate** (`run_paper_analysis_pass._one`): papers below
  `agent.deep_analysis_relevance_threshold` (0.5) are NOT stored in
  `state.deep_analyses`, NOT absorbed as citations, and NOT archived. Applies to
  fresh analyses AND library-cache reuse. `_analysis_from_row` restores
  `relevance_score` (guarded: `PaperAnalysis.relevance_score` is non-Optional,
  so omit the kwarg when the stored value is None).
- **Attach gate** (`library/attach.py`): `attach_source(..., force=False)`
  refuses a source whose `relevance_score` is below
  `url_source.attach_relevance_threshold` (0.4), returning
  `{"status": "skipped", "reason": ...}`. The artifact archived during fetch is
  cleaned up via `_cleanup_orphaned_artifact` ONLY when it is truly orphaned
  (no analyses, no report output) — shared artifacts (content-addressable dedup)
  are left untouched.
- **`analyze_source`** (`nodes/analyze_source.py`): tolerant `relevance_score`
  coercion; missing/malformed → None with a query (lenient), 1.0 without a
  query (an explicit URL is assumed on-topic). The url_source path persists the
  analysis row via `to_record_dict` (shared with attach — do NOT re-implement
  the mapping).
- **recall** (`nodes/recall.py`): FTS hits with a stored `relevance_score` below
  `_MIN_RELEVANCE` (0.3) are dropped so an archived off-topic document cannot
  pollute a later researcher's prior context. `full_text_search` (both backends)
  must keep returning `an.relevance_score`, `a.source_url`, and `a.source_type`.
  Retrieval uses OR + BM25/ts_rank so a natural-language sub-question matches
  prior analyses on its key concepts instead of requiring every word.

## Artifact Deletion Pattern (PDL cleanup)

The PDL keeps content-addressed artifacts separate from reports, so deleting a
report never auto-deletes its PDFs. Two deletion seams:

- **Report delete cleans up its own output artifact**: `delete_report(run_id)`
  (CLI + `DELETE /api/reports/{id}`) afterwards deletes the report's own
  artifact (`reports.artifact_id`, `source_type == "research_report"`) ONLY when
  no other report references it — otherwise the report's PDF artifact leaks
  forever. Never put this inside `storage.delete_report` (artifacts must stay
  shared-safe).
- **Single-artifact delete** (`DELETE /api/artifacts/{id}` + CLI `rm-artifact`,
  both `confirm`-gated): refuses with 409 when the artifact is a report's own
  output (`reports.artifact_id`), deletes on-disk file(s) via the shared
  `library/writer.py::remove_artifact_files` (handles PDF files AND HTML
  directories), then `storage.delete_artifact`. `delete_artifact` in both
  backends stays strict (refuses on report linkage) — the orchestration layer
  handles the UX. Do NOT re-implement `_remove_artifact_files` in CLI or the
  web router — import `remove_artifact_files` from writer.
- **Frontend**: the report References panel shows a per-citation **Delete**
  button (`DELETE /api/reports/{run_id}/references`, `confirm`-gated) that
  removes the reference from the report's `citations_json` AND regenerates the
  markdown `## Bibliography` section, so the References panel, Bibliography
  panel, `.bib` and `-bibliography.md` exports all lose the deleted source. If
  the deleted citation had a locally archived copy (`_enrich_citations` adds
  `local_artifact_id`), that artifact is also removed (files + rows) only when
  no other report still cites it. The standalone **Artifacts** page
  (`#/artifacts`, `views/artifacts.js`) and its topbar link were removed.

---

## Search Fallback Chain Pattern

Both `web_search.py` and `scholar.py` use the same fallback pattern:

1. Config specifies `primary` + `fallback_chain` (ordered backends)
2. `register()` resolves the ordered list, deduplicates, and checks API keys
3. The inner `_call` iterates backends; on failure logs a warning and tries next
4. If all backends fail, returns `ToolResult(error=...)`

**Key behaviors:**
- **Multi-query**: `web_search` accepts optional `queries` variants, runs them
  through the backend chain, dedupes by canonical URL, ranks by reciprocal-rank
  fusion (never comparing raw Tavily scores with fallback constants),
  caps near-duplicate domains, and caches results per run. The researcher
  prompt prefers one batched multi-query call over sequential search turns.
- **Filters**: optional `topic` / `days` / `include_domains` /
  `exclude_domains` are passed to Tavily when provided. Fallback backends that
  cannot honor them report `Unsupported filters` explicitly; they never silently
  pretend a filter was applied. Use `days`/`topic=news` for recency.
- **Empty result falls through**: a backend returning 0 usable hits is a soft
  failure in both web_search and scholar; the next backend is tried and empty
  results are not cached. Partial query-variant failures are reported alongside
  successful hits. Final result cap applies after merging all variants/backends.
- **Rate-limit retry**: Tavily 429/rate-limit/timeout errors get exponential backoff
  retry (`rate_limit_retries` config) before falling through to SearXNG. On the
  final retry the actual exception is re-raised (never a generic
  `RuntimeError`) so callers/logs keep the real cause. (web_search.py)
- **Proactive quota fallback**: `tools/provider_quota.py` counts actual paid HTTP
  attempts (retries consume slots), shared across web_search, blog_search, and
  Firecrawl rescue. `max_calls_per_session` caps attempts, not successful logical
  calls; quota exhaustion falls through to free backends.
- **Keyless mode handling**: `TavilyKeylessLimitError` is caught and retried using
  its `retry_after_seconds` field

---

## Bot-Detection / Blocked-Source Handling

When a site actively blocks automated retrieval, the agent's policy is to SKIP
and record the source — never to circumvent the block.

- **Machine-readable verdicts**: fetch/browser tools emit errors prefixed
  `BLOCKED:` (`state.BLOCKED_PREFIX`), e.g. `BLOCKED:bot_detection:cloudflare (403)`,
  `BLOCKED:rate_limited (429)`, `BLOCKED:not_found (404)`, `BLOCKED:http_error (500)`.
- **Detection**: `tools/fetch_page.py` classifies status codes AND body markers
  (`classify_blocked_response` / `detect_challenge_vendor`) because challenge
  pages often return HTTP 200. `tools/browser.py` runs the same marker detection
  on rendered snapshots.
- **No browser fallback for blocked pages**: a classified challenge returns the
  BLOCKED error immediately; the browser fallback is reserved for low-yield 200
  pages. If the browser itself renders a challenge, that verdict is propagated
  instead of the raw challenge HTML.
- **Negative cache**: blocked verdicts are cached per-URL for
  `fetch_page.blocked_cache_ttl_s` (default 3600s) so a blocked URL is not
  re-fetched every turn / iteration.
- **Wayback Machine auto-fallback**: when `fetch_page` classifies a response
  as blocked, it retries `https://web.archive.org/web/2/<url>` first
  (`fetch_page.archive_org_fallback`, default on). A usable snapshot is
  returned with explicit provenance and a citation pointing at the archive
  URL, cached under the original URL (kind `"archive"` in `_PageCache`), so
  repeat fetches hit the cache instead of re-fetching the blocked page or
  the archive. Archive.org URLs never trigger the fallback.
- **Firecrawl scrape rescue** (`fetch_page.firecrawl_rescue`, opt-in, default
  off): a blocked page (bot detection / HTTP error, not 404 or a PDF URL) is
  retried through Firecrawl's `POST /v2/scrape` proxy-backed scraper **before**
  the Wayback fallback (1 credit/page). Requires `FIRECRAWL_API_KEY` (shared
  with `search.firecrawl`); skipped silently when unset. Fires from BOTH
  blocked paths: the direct-HTTP verdict AND a challenge hit inside the
  browser_navigate fallback (previously that path propagated `BLOCKED:` with
  no rescue). On success the fresh markdown is cached under the original URL
  (kind `"firecrawl"` in `_PageCache`, html slot = page title) and returned
  with a provenance annotation (citation points at the original URL,
  confidence 0.6); the blocked verdict is never set.
  Attempts are capped per session via `firecrawl_rescue_max_per_session`
  (atomic counter + lock, counts attempts not successes) — when exhausted the
  page falls straight to Wayback.
  **Single-flight per URL**: `_rescue_blocked()` registers an in-flight future
  and keeps it until the result is CACHED (not just scraped) — concurrent
  `fetch_page` calls for the same blocked page share one scrape + one quota
  slot. It re-checks the cache before acquiring the in-flight lock and again
  under that lock: a prior owner can finish, cache, and pop its future between
  a late caller's first cache check and the lock. Clearing the marker right
  after the scrape (before the cache write)
  lets a second caller see no marker AND no cache entry and pay a duplicate
  scrape credit. `_firecrawl_scrape` retries once on 429 and returns None on
  any failure so the Wayback path always runs.
  **PDF guard**: `_looks_like_pdf_url()` checks the path suffix AND query
  strings (`?format=pdf`, `file=paper.pdf`, ...) — Firecrawl bills PDF parsing
  PER PAGE, so a mis-detected PDF would blow past the attempt-based credit cap.
- **PDF downloads** (`paths/url_source.py`): a blocked direct-PDF download
  (403/429/404/5xx) is retried via the same `/web/2/<url>` snapshot; when the
  capture is a real PDF (magic `%PDF-` check), it is saved to the normal PDF
  cache, the extracted text is annotated with provenance, and the citation
  points at the archive URL (confidence 0.5). Same `archive_org_fallback`
  config knob.
- **LLM policy** (`prompts/researcher.txt`): on a `BLOCKED:` error, do not retry
  the same URL and do not bypass (no CAPTCHA solving, stealth browsing, proxies,
  fingerprint evasion). A legitimate alternative (archive.org snapshot, the
  site's RSS feed, the same content elsewhere) may be fetched instead. When
  `fetch_page` auto-retrieves a blocked source via Wayback, the content says
  so and the citation points at the archive URL.
- **Transparency**: `ResearchState.blocked_sources` / `Report.blocked_sources`
  collect skipped sources; the deep and url_source paths render an
  "Unavailable Sources" section in the final markdown so skips are visible.

## Rate-Limit Handling Conventions

| Tool | Backend | Retry strategy | Backoff |
|------|---------|----------------|---------|
| web_search | Tavily | `_tavily_with_retry()` — retries on `UsageLimitExceededError`, `TavilyKeylessLimitError`, `TimeoutError` | 2^attempt (1s, 2s, 4s) |
| web_search | Firecrawl | `_firecrawl_search()` — retries on 429/408/5xx | 2^attempt (1s, 2s, 4s) |
| fetch_page rescue | Firecrawl scrape | `_firecrawl_scrape()` — retries once on 429 | 2s |
| scholar | Serper | `_backoff_retry()` — retries on 429/5xx | 2^attempt (1s, 2s) |
| scholar | SearXNG | None (local, no rate limits) | — |
| arxiv | arxiv.org | None (just spacing delay) | — |

All use `asyncio.Semaphore(concurrency)` + spacing delay between calls.

**Call-count quota state:**
Both `web_search.py` and `scholar.py` keep their per-backend call counters as
**closure locals inside `register()`** (created fresh on every registry build),
not module-level globals:
- `web_search.py`: `_tavily_call_count` — `nonlocal` in `_call`; decremented on
  failure so only executed calls count against the quota
- `scholar.py`: `_serper_call_count` — `nonlocal` in `_search`; decremented on
  failure like Tavily

Because they are closure locals, there is no cross-test/module pollution to
reset — do not reintroduce module-level counters for this. (The old
`_reset_web_search_globals` fixture was a no-op and has been removed.)

---

## Config Schema Conventions

- Every config field has a default — no required config.yaml values
- API keys read from environment vars, not config.yaml (security)
- New search backends get a dedicated pydantic model (e.g., `TavilyConfig`, `SearXNGConfig`, `FirecrawlConfig`)
- Rate-limit / quota config lives on the backend's config model:
  - `TavilyConfig.rate_limit_retries: int = 2`
  - `TavilyConfig.max_calls_per_session: int | None = None`
  - `FirecrawlConfig.rate_limit_retries: int = 2`
  - `FirecrawlConfig.max_calls_per_session: int | None = None`
  - `ScholarSerperConfig.max_calls_per_session: int | None = None`
- Fetch-page rescue knobs live on `FetchPageConfig`:
  - `firecrawl_rescue: bool = False` (opt-in; needs `search.firecrawl.api_key_env`)
  - `firecrawl_rescue_endpoint`, `firecrawl_rescue_timeout_s`, `firecrawl_rescue_max_per_session`
- Refinement knobs live on `AgentConfig`:
  - `max_refinement_depth: int = 2`
  - `max_refinement_per_researcher: int = 3`
  - `max_total_refinements_per_iteration: int = 6`
- Citation-hygiene knob on `AgentConfig`: `max_citations_per_researcher: int = 10`
- Deep paper-analysis knobs live on `AgentConfig`:
  - `deep_analysis_max_papers: int = 3` (0 disables; **per RUN**, see Deep Paper Analysis Pattern)
  - `deep_analysis_min_priority: float = 0.6`
  - `deep_analysis_concurrency: int = 2`
  - `deep_analysis_timeout_s: float = 900.0`
  - `deep_analysis_use_library_cache: bool = True`
  - `deep_analysis_relevance_threshold: float = 0.5` (deep-path relevance gate)
- Relevance-filtering knobs:
  - `AcademicConfig.seed_relevance_gate: bool = True` + `seed_relevance_threshold: float = 0.7`
  - `UrlSourceConfig.attach_relevance_threshold: float = 0.4` (`add-source` gate; `--force`/`force=true` overrides)
- Research-upgrade knobs live on `ResearchConfig` / `LLMConfig` / `PdfVisionConfig`:
  - `llm.max_concurrent_requests: int = 2` (process-wide gate), `llm.max_retries`
  - `research.profile` (`auto|general|academic|applied|mixed`), `research.engine` (`legacy|verified`; legacy is the rollout default)
  - `research.max_parallel_subagents`, budgets (`max_llm_calls`, `max_tool_calls`, `max_tokens`, `wall_clock_s`)
  - planning/recon caps, verification strictness, `source_store_dir`, `checkpoint_dir`, `scholarly`
  - `pdf_vision.allowed_pdf_roots`, `max_pdf_bytes`, `max_render_pages`

---

## Browser Tool

- Playwright MCP spawned lazily on first call (expensive ~1-3s warm-up)
- **Lazy spawn is serialized under an `asyncio.Lock`** in `_ensure_mcp()` — the
  tool loop batches tool calls, and without the lock two concurrent browser
  calls could each spawn a subprocess and orphan one of them. Keep the
  double-checked-lock pattern if you touch this
- Headless mode via `--headless` flag in `mcp_args` (default)
- Tool subset: `browser_navigate`, `browser_snapshot`, `browser_click`, `browser_evaluate`
- `browser_evaluate` is hidden from model-facing schemas and rejected by
  `ToolRegistry.call`; internal maintenance uses `call_internal`. Researcher
  scopes also reject `browser_click`/`browser_evaluate`.
- Navigation calls `tools/url_policy.py::validate_public_url`; HTML fetch, HEAD
  probing, direct PDF downloads, and manual redirect hops share the same policy.
- Graceful degradation: startup failures return `ToolResult(error=...)`, never crash
- Teardown via `reg._close_hooks` — killed when agent finishes

---

---

## Library CLI Patterns

### Auto-tagging (P10.7)
- Post-synthesis LLM call (`nodes/auto_tag.py`) extracts 3-5 topic tags from `query` + report first 2000 chars
- Prompt: `prompts/auto_tag.txt` — expects `{"tags": ["tag1", "tag2"]}` JSON response
- Called in `agent.py` after glossary extraction and archiving, using the returned `artifact_id`
- Tags persisted via `writer.tag(artifact_id, tags, run_id=run_id)` — same FK rules apply (report must exist)
- **Post-synthesis steps are non-fatal**: glossary extraction and auto-tagging
  are wrapped in `try/except` in `agent.py`. A bad LLM float or a storage error
  logs a warning and the finished `Report` is still returned — never discard a
  completed report because of an enrichment step

### Glossary extraction
- Dedicated post-synthesis JSON pass (`nodes/glossarize.py` + `prompts/glossary_extract.txt`).
- The prompt contract is `{"glossary": [...]}`; the parser also accepts a bare
  array and `{"terms": [...]}` / `{"entries": [...]}` for robustness.
- Upserts MERGE with the existing row: keep the higher-confidence definition,
  fill missing fields, union `related_terms`/`domain_tags`, preserve
  `first_seen_*` provenance. Never blindly overwrite a good earlier definition.

### Tag CLI commands
- `deep-research-library tag <artifact_id> <tag_name>` — add
- `deep-research-library tag --remove/-r <artifact_id> <tag_name>` — remove
- `deep-research-library tag --list/-l <artifact_id>` — list
- `deep-research-library tag --rename-old <old> --rename-new <new>` — rename globally
- Backend methods: `get_tags_for_artifacts()` (batch, avoids N+1), `delete_tag()`, `rename_tag()`

### Delete command
- `deep-research-library delete <run_id_prefix>` — matches by prefix, shows ambiguity if multiple
- Deletes `.md` and `.pdf` files from `{root_dir}/reports/{year}/{month}/{day}/`
- DB cascade: analyses, tags, citation_edges, search_index deleted; glossary + artifact_versions NULLed

### ls output format
```
<started_at[:19]>  <run_id[:16]>  <path_taken:8s>  <original_query[:60]>  [tag1, tag2]
```
Tags are batch-fetched via `get_tags_for_artifacts()` to avoid N+1 queries.

---

## Web UI Patterns (P12.5)

Design and implementation notes for the Web UI are captured in this section
and in `docs/REST_API.md`.

### App factory

- `create_app(config_path, *, backend=None, research_runner=None)` builds the
  FastAPI app. `backend`/`research_runner` are injectable for tests; in
  production the storage backend is resolved from YAML at startup (lifespan)
  and closed on shutdown.
- Run with `uv run deep-research-web` (binds 127.0.0.1:8080) or
  `uv run uvicorn deep_research.webui.app:app`.
- Every response gets CSP (`default-src 'self'` …), `X-Content-Type-Options:
  nosniff`, and `Referrer-Policy: no-referrer`.

### Storage layer additions

The web UI relies on additive `StorageBackend` protocol methods implemented in
both SQLite and Postgres: `list_reports(limit, offset, *, tag, path)`,
`search_reports(...)` (escaped LIKE over query + markdown, lowercased both
sides for dialect parity), `count_reports(*, q, tag, path)`, `count_artifacts()`,
`list_tags(limit)`, `get_artifacts(ids)`. Keep them additive — CLI calls use
the old defaults.

### Research jobs + SSE

- `ResearchJobManager` is in-memory only (jobs die on server restart; finished
  reports are already archived). It generates the `run_id`, passes it into
  `run_research(..., run_id=..., progress=reporter)`, and verifies archival via
  the backend before emitting the terminal `done` event. It runs **one job at a
  time** by default (`max_concurrent=1`); a second `POST /api/research` is
  rejected with 409.
- `GET /api/research/jobs` lists all jobs (most recently started first) — used
  by the frontend to restore tracked jobs after a reload.
- `GET /api/research/jobs/{id}/stream` replays the event log, sends a status
  snapshot, then live events with 15s keepalives; it ends after
  `done`/`error`/`cancelled`.
- Cancelling calls `task.cancel()` — cooperative cleanup inside the agent is
  not guaranteed. `cancel()` marks the job `cancelling` and emits a
  `cancelling` event immediately (the `CancelledError` handler only runs at the
  next await point, so without this a cancel would return while the job still
  read `running`); the terminal `cancelled` event fires when the handler runs.

### Web UI themes (original default + opt-in LCARS)

- **Theme selection**: `pdl.webui.theme` (`"original"` default, `"lcars"`
  opt-in) is loaded into `app.state.ui_theme`; the `/` handler serves
  `static/index.html` or `static/index-lcars.html`. Both shells use the same
  `static/js/` modules and API. The Kunle-workspace integration sets `lcars`
  in its deployment config.
- **Original theme** (`static/index.html` + `static/styles.css`): pre-restyle
  blue-accent layout with header search/stats/shared link. Light/dark follows
  `prefers-color-scheme` unless the user saved an explicit choice. Do not add
  LCARS fonts or tokens to this stylesheet.
- **LCARS theme** (`static/index-lcars.html` + `static/styles-lcars.css`):
  light-first (`:root` tokens, `:root[data-theme="dark"]` overrides). Fonts are
  self-hosted (`webui/static/fonts/*.woff2`, declared via `@font-face` at the
  top of `styles-lcars.css`). CSP is `default-src 'self'`; never add CDN
  font/link tags. `app.js::initTheme()` defaults LCARS to light and persists the
  toggle in `localStorage["dr-theme"]`.
- **Theme-aware JS**: `<html data-ui-theme="original|lcars">` is set by each
  shell. Shared modules must null-guard LCARS-only elements (`#shared-count`,
  `#telemetry-tags`, `#telemetry-mode`, `#top-clock`) and gate LCARS-only
  chrome (`applyAuthChrome`, `setNavActive`, `refreshSharedCount`,
  access-panel auth tabs) on
  `document.documentElement.dataset.uiTheme === "lcars"`. The original shell
  keeps its own header chrome and does not fetch the shared-count badge.
- **Frame contract (LCARS)**: `index-lcars.html` must keep the IDs `#app`,
  `#global-search`, `#theme-toggle`, `#stats`, `#new-research`, `#account`,
  `#nav-shared`, `#shared-count`, `#top-clock`, `#telemetry-tags`,
  `#telemetry-mode`. `#stats` lives in the bottom telemetry band; there is no
  left rail (navigation is the brand link plus the bottom-band Shared segment).
  Original `index.html` keeps the first seven IDs; `#stats` stays in the header
  and the clock/band readouts do not exist.
- **Class names are the API** between views and CSS. Views build DOM with raw
  class names (`.card`, `.panel`, `.chip`, `.badge-<path>`, `.modal`, …); prefer
  changing the active theme stylesheet over renaming classes in views. LCARS
  path-coloured card accent bars rely on `:has(.badge-<path>)`. Original CSS
  also styles the shared additions `.workspace-link` and `.text-input.mono`.
- **Theme bootstrap**: `static/js/theme-init.js` is a tiny classic script in
  `<head>` **before** the stylesheet in both shells; it applies the saved
  `data-theme` per theme before first paint. Keep it there.
  `app.js::initTheme()` only handles the toggle.
- **Dialogs**: use `views/dialog.js` (`confirmDialog`, `promptDialog`,
  `alertDialog`) — do not use `window.prompt`/`alert`/`confirm`. All three build
  on `modal.openModal()` and settle their promise on close/Escape/navigation.
  A job dialog must append its content to `openModal().overlay` (the attached
  overlay), never to a locally created one. `openModal()` also focuses the
  first control and traps Tab; dialog titles must carry an `aria-labelledby`
  target.
- **SVG in DOM**: `dom.el()` creates SVG tags in the SVG namespace; inline icons
  must be `svg`/`path`/… tags so they render.
- **Mobile**: ≤980 px the filter sidebar collapses, report columns stack and
  dialogs go full-width; ≤620 px the top bar hides only the account email (the
  Sign out / Workspace control stays) and the search takes a full row; ≤360 px
  the workspace link and clock tighten so brand, clock and actions stay on one
  row. Keep new components inside these breakpoints.
- **Workspace return (SSO)**: the account chip's `Workspace` action is the way
  back to the console. Do not rely on `window.opener` — the console severs it
  on purpose. `returnToWorkspace()` calls `window.close()` (honoured only for
  script-opened tabs) and, 250 ms later, falls back to navigating to
  `workspace_url` if the tab is still open. Keep the label visible: an
  icon-only control would lose the only exit in SSO mode.

### Frontend conventions

- Plain ES modules under `webui/static/js/`; no bundler, no npm deps.
  `static/package.json` exists only to mark `"type": "module"` so node can run
  the JS tests.
- `markdown.js` is split into a pure AST parser (`parse`/`parseInline` — no
  DOM, unit-tested under node:test via `tests/webui/markdown.test.mjs`) and a
  DOM renderer. Text is only ever inserted via `textContent`; link protocols
  are restricted to http/https/mailto (`safeUrl`). Never feed raw markdown to
  `innerHTML`.
- `jobs.js` is the single source of truth for research jobs: it owns one
  `EventSource` per running job, keeps a replayable event feed per job,
  restores jobs on reload from `GET /api/research/jobs` (a `404` on a tracked
  stream marks the job `lost` rather than retrying a dead URL), and dispatches
  a `dr:jobs` CustomEvent on every change. The taskbar and the progress dialog
  both render from this state.
- Views own their DOM and return a cleanup function; `app.js` disposes the
  previous view's cleanup on route change.
- Hash routing: `#/` list, `#/report/<run_id>`. `?new=1` deep-links to the
  New Research modal.
- Taskbar + dialog update rows **in place** (not rebuild-per-event) so entrance/
  state animations don't flicker on every SSE update, and action buttons keep
  focus across status bursts.

### Test conventions

- API tests use `with TestClient(create_app(...))` — without the context
  manager the portal cancels background asyncio tasks, which turns job tests
  flaky.
- Inject a `FakeRunner` (`research_runner=...`) instead of calling the real
  LLM; see `tests/test_research_api.py`.
- The vanilla-JS tests (markdown parser + theme bootstrap) run via `pytest` →
  `node --test`; skipped when node is absent.

---

## Testing Conventions

- **Framework**: pytest + respx (HTTP mocking) + pytest-asyncio
- **Test file location**: `tests/` for general, `tests/tools/` for tool-specific
- **Live tests**: skipped unless env var is set (`requires_tavily`, `requires_serper`, etc.)
- **Coverage gate**: coverage must stay above 80% — enforced by
  `[tool.coverage.report] fail_under = 80` in `pyproject.toml` (current total: 83%).
  Run `coverage run -m pytest && coverage report`; `pytest --cov` works too (pytest-cov is a dev dep).
- **Cross-test isolation**: module-level globals reset via `pytest.fixture(autouse=True)`
  (see `test_tools_web_search.py::_reset_web_search_globals`)
- **Rate-limit tests**: mock 429/502 responses, verify retry + fallback behavior

---

## Merge & Attach Patterns (library lifecycle)

Two user-facing operations keep the personal library tidy over time.

### Merge (combine related researches into one)

`library/merge.py::merge_reports(storage, writer, run_ids, llm, model, ...)`
creates a NEW report row (fresh run_id, `path_taken="merged"`) and returns its
run_id. Key behaviors:

- **LLM synthesis with deterministic fallback**: one call to
  `prompts/merge_reports.txt` produces the unified markdown (each source capped
  at `_MAX_SOURCE_CHARS`); on any failure a `_stitch_fallback` concatenates the
  sources under sub-headers so merge never hard-fails.
- **Title is regenerated, not concatenated**: when no explicit `name` is given,
  `_synthesize_title` (`prompts/merge_title.txt`) makes one LLM call to compose a
  fresh descriptive headline from the source queries; `_auto_name` (the old
  "Merged: A + B" concatenation) is only the failure fallback. `_ensure_title_heading`
  guarantees the merged markdown carries `# <title>`, keeping the markdown H1 in
  sync with the report's `original_query` (the web UI renders the title from it).
- **Citations** = union deduped by `citations.normalize_url`.
- **Tags**: the union of all source artifacts' tags is copied onto the merged
  artifact via `writer.tag`.
- **`delete_sources` order matters**: `reassign_run(old, new)` is called for
  EVERY source BEFORE `delete_report(old)`. `reassign_run` (both backends)
  repoints `analyses.run_id`, `citation_edges.discovered_in_run`,
  `glossary.first_seen_run_id`, `artifact_versions.discovered_in_run` — so the
  sources' expensive per-paper analyses survive the cascade delete. Tag rows
  with `applied_in_run = old` are killed by `delete_report`'s cascade, hence the
  tag-union copy must happen before deleting sources. The now-unreferenced
  source report artifact is best-effort deleted via `delete_artifact`.
- Default keeps sources and tags them `merged` (applied_in_run=None so they
  survive future cascade deletes).

### Attach (analyze a new URL into an existing research)

`library/attach.py::attach_source(url, run_id, storage, writer, config, llm, ...)`
reuses the url_source pipeline end to end. Entry points: CLI `add-source`, web
`POST /api/research` with `attach_to_run_id` (dispatched by an injectable
`AttachRunner` in `webui/jobs.py`).

- Fetch uses `paths/url_source.py::fetch_source` — the shared classify+fetch
  helper (returns a `FetchedSource` incl. the archived `artifact_id`). It
  dispatches to the module-global `_fetch_*` helpers so existing monkeypatch
  tests keep intercepting. `url_source()` itself was NOT refactored onto it —
  both call the same helpers; keep it that way.
- The target report's `original_query` is passed as `user_query` to
  `analyze_source` so `relevance_to_query` is meaningful.
- `record_analysis` gets a MAPPED dict (not the SourceAnalysis directly):
  `key_claims` → flattened `key_findings` strings, and `limitations`/`gaps`/
  `follow_ups` JSON-serialized (those columns are raw TEXT; passing a list
  fails the sqlite bind).
- Report update: the rendered analysis section is inserted BEFORE the
  Bibliography heading (report views strip it) and the citation merged by URL.
- **Re-archive caveats (the upsert overwrites these — carry them over):**
  `path_taken`, `iterations`, `classifier_rationale`, `config_snapshot`,
  `original_query`. `started_at` is insert-only so it survives.
- **Tags hang off `reports.artifact_id`**: re-archiving creates a NEW
  content-sha artifact, so tags must be migrated old→new and the orphaned old
  artifact deleted (`storage.delete_artifact`). Failing to migrate silently
  untags the report.
- Stale on-disk files: capture `completed_at` BEFORE re-archive, and call
  `library/writer.py::remove_report_files` BEFORE `archive_report`. Order
  matters: `archive_report` writes the new `{run_id}.md/.pdf` under TODAY's
  date dir, and when the report was completed today, `completed_at` resolves
  to that same dir — removing AFTER would delete the brand-new files (the
  artifact would point at a missing file). Removing first is always safe.
- Guards: target must exist; URL must be http(s); duplicate URL (an
  `analyze_source` analysis already exists for that artifact under the target
  run) is skipped; fetch/analyze failure leaves the research untouched.
- Attach jobs are NOT pausable (`pause()` returns False when `job.attach_to`
  is set) — they write no checkpoints, so a resume would re-run and duplicate
  the section. The UI hides the pause button for them.

---

## Common Pitfalls for AI Agents

1. **Module-level globals**: if you add genuinely module-level mutable state,
   always add an `autouse` fixture to reset it between tests. Note the
   `web_search`/`scholar` call counters are deliberately NOT module-level —
   they are closure locals inside `register()`, so each registry build starts
   at zero (see Call-count quota state)
2. **Tool error propagation**: Never raise from a tool callable — always return
   `ToolResult(error=...)`. The LLM loop catches exceptions but prefers structured errors
3. **Config env vars**: API keys are resolved in `config.py` via `_env()` — don't read
   `os.environ` directly in tool code
4. **MCP transport**: stdio by default; HTTP transport exists but is unused.
   If adding new MCP tools, keep the lazy-init pattern
5. **Shared ToolRegistry is immutable at runtime**: `ToolRegistry.register()`
   raises on duplicate names. Never register per-researcher tools on the shared
   registry — use `ScopedToolRegistry` to wrap it (see Dynamic Refinement Pattern)
6. **Per-run caps must subtract already-requested state**: the deep-analysis cap bounds the
   whole run — compute `remaining = cap - len(state.deep_analysis_requested)` or repeated
   critic rounds silently analyze N×cap papers. Also never use a mutable default
   (`dict(state.deep_analyses)`) in a function signature — ruff B006; use `None` + init inside.
7. **Writer analyses section ordering**: render "Deep paper analyses" BEFORE the drafts.
   The renderer uses a token budget with per-draft clipping and preserves every
   sub-question heading; never reintroduce a whole-blob truncation that drops questions.
8. **URL matching belongs in `citations.py`**: use `normalize_url`/`extract_urls_from_markdown`/
   `filter_citations_to_referenced`; do not copy URL regexes into new modules.
9. **Vision context limits ≠ advertised context**: VLM servers (llama.cpp, vLLM)
   have a much lower effective limit for combined text+image payloads than their
   advertised `n_ctx`. A server advertising 131k context may fail at ~8k chars
   text + 1 image. Never stuff large text alongside images — cap text in image
   batch calls (`MAX_TEXT_CHARS_WITH_IMAGES` in `llm/vision.py`) and reserve
   full text for text-only synthesis. "Failed to tokenize prompt" does NOT mean
   "no vision support" — test with minimal payloads before concluding a
   capability is missing.

---

## Concurrency Safety Patterns

### Serialize shared-connection DB ops (sqlite_backend.py)
`SqliteStorageBackend` owns ONE shared `aiosqlite` connection, so every public
method is wrapped with `@_serialized` — an `asyncio.Lock` (`self._op_lock`)
held across the whole operation (including its final `commit()`). Without it,
multi-statement writes (e.g. `delete_report`: several DELETEs + one commit)
interleave their awaited statements with other handlers' statements, merging
independent implicit transactions on the single connection.

- Decorate EVERY public method (writes **and** reads — a read interleaving into
  an open write transaction would see partial uncommitted rows). Keep
  `connect`/`close`/`ensure_schema`/private `_*` helpers undecorated (they run
  once at eager `connect()`).
- Never call a decorated method from inside another decorated method — the
  lock is non-reentrant and would deadlock. Extract a private `_` helper for
  the shared body (e.g. `upsert_glossary_entries` calls `_upsert_glossary_entry`,
  not the public `upsert_glossary_entry`).

### Call-count quota checks (web_search.py, scholar.py)
Quota read + increment must be atomic under concurrent calls. Use `asyncio.Lock`:
```python
_tavily_call_lock = asyncio.Lock()
async with _tavily_call_lock:
    if _tavily_call_count >= max_calls:
        continue  # skip backend
    _tavily_call_count += 1
```

### Atomic max-papers claim (academic.py)
`_analyze_and_recurse` claims a paper's slot under an `asyncio.Lock`, and
**re-checks membership inside the lock**. The pre-check (`if base in processed`)
runs before the lock, so two tasks for the same paper (e.g. the same reference
enqueued by two parents in one batch) can both pass it; the in-lock re-check is
what actually prevents a double-claim:
```python
base = _strip_version(node.arxiv_id)
if base in processed:
    return
async with claim_lock:
    if base in processed:            # re-check — closes the pre-check TOCTOU
        return
    if processed_count >= cfg.max_papers:
        return
    processed.add(base)
    processed_count += 1
```

### Timeout with task cancellation (deep.py, academic.py)
Wrap coroutines in `asyncio.create_task` before passing to `wait_for` so the
underlying coroutine can be cancelled on timeout. The timeout value comes from
`config.agent.researcher_timeout_s` (default 3600s) — not `config.llm.timeout_s`,
which is the per-LLM-call timeout, not the per-researcher wall-clock budget:
```python
raw = [asyncio.create_task(c) for c in coros]
timed = [asyncio.wait_for(t, timeout=config.agent.researcher_timeout_s) for t in raw]
await asyncio.gather(*timed, return_exceptions=True)
```
Both `paths/deep.py` and `paths/academic.py` classify a `TimeoutError`
distinctly from other failures in their `/researcher raised/` log lines so
triage can tell a true outer-timeout (likely a hung tool or a slow model)
from a generic tool exception:
```python
rtype = "timeout" if isinstance(r, TimeoutError) else type(r).__name__
logger.warning("researcher for %s raised (%s): %s", sq.id, rtype, msg)
```

### Per-tool-call hard timeout (ToolRegistry)
`ToolRegistry.call` wraps each tool invocation in `asyncio.wait_for(..., timeout=...)`
so the inner task is actually **cancelled** when the deadline passes (no orphaned
tool calls). The timeout value is `config.agent.tool_timeout_s` (default `300.0`)
applied by `build_tool_registry()`. This is the *inner* guarantee: a single hung
tool (e.g. `fetch_page` on a non-responding server, or `pdf_render_pages` stuck
in `pdf2image`) cannot eat the researcher's whole budget — it surfaces as a
clean `ToolResult.error` instead.

**`0` disables the guard**: `build_tool_registry()` treats `tool_timeout_s <= 0`
as "no per-call timeout" (`set_tool_timeout(float("inf"))`). Disable per-call
timeouts in tests with `reg.set_tool_timeout(float("inf"))`.

**Nested tool calls must use `call_internal`, not `call`**: `ToolRegistry.call`
acquires the registry-wide semaphore (`max_concurrent_tools`). A tool that
internally invokes another tool (e.g. `fetch_page` calling `pdf_extract_text`
or `browser_navigate`) must call `reg.call_internal(...)` instead — it runs the
tool WITHOUT the semaphore (the outer call already holds one permit, and
re-acquiring the same non-reentrant semaphore would self-deadlock a batch that
saturates concurrency). The per-call timeout still applies.

Inner timeouts are what make the outer `wait_for` cancellation actually unblock.
Heavy sync blockers (`_sync_extract` in `tools/pdf.py`, `trafilatura.extract`,
diskcache, file writes in `library/writer.py`) run via `asyncio.to_thread`, so a
blocked call never stalls the event loop.

### Vision rendering budget (academic + deep paths)
Both `paths/academic.py` (`_analyze_and_recurse`) and the deep analysis pass
(`nodes/paper_analysis.py::analyze_paper_deep`) pass PDF pages to vision
rendering (`pdf_render_pages`) inside the same per-paper wall-clock budget
as the text fetch + LLM analysis. The shared helpers now live in
`nodes/paper_analysis.py`: `download_pdf_once` and `extract_text` (180s each)
and `render_pages` (300s total) have their own inner `asyncio.timeout`
boundaries so a slow render cannot eat the overall budget. Vision failure is
non-fatal: a `TimeoutError` from the render path returns `[]` and the analysis
downgrades to text-only mode.

### Vision analysis context budget (nodes/analyze_paper.py)
The `analyze_paper` node uses a two-phase approach for papers with images:

1. **Image batch calls** (`_analyze_image_batch`): processes page images in
   adaptive batches to extract figure descriptions and visible text. Paper
   text included alongside images is capped at `MAX_TEXT_CHARS_WITH_IMAGES`
   (4000 chars, in `llm/vision.py`) — just enough context to locate figures.
   This is critical because VLM servers have a much lower effective context
   limit for combined text+image payloads than for text alone (e.g. llama.cpp
   with native vision encoding fails at ~8k chars text + 1 image, despite
   advertising 131k context).

2. **Text-only synthesis** (`_synthesize_final`): merges all per-batch figure
   descriptions with the FULL paper text for the final structured analysis. No
   images — full context budget available. (The text budget is derived from
   `max_context_tokens`; the legacy `_MAX_PAPER_CHARS` cap only lives in the
   deprecated `_build_messages` path.)

**Adaptive batching:**
- `_compute_batch_size` estimates how many images fit using `TOKENS_PER_IMAGE`
  (1500 tokens/image for native vision encoding) plus the capped text budget.
- On context overflow: halve batch size → retry same images.
- On single-image overflow: degrade the current image's resolution via
  `IMAGE_DEGRADE_LADDER` (512px/q60 → 256px/q40). The ladder is **per-image** —
  it resets when an image is skipped, so one oversized page cannot consume every
  degradation step for the remaining pages. Skip the image only after all steps
  fail.
- Non-context errors (server 500, etc.) are non-fatal: skip batch, continue.

**Key constants (all in `llm/vision.py`):**
- `TOKENS_PER_IMAGE = 1500` — per-image cost for servers with native vision
  encoding (NOT base64-as-text; most VLM servers encode images as fixed-size
  vision tokens regardless of base64 length).
- `MAX_TEXT_CHARS_WITH_IMAGES = 4000` — text cap in image batch calls.

**Model selection:** `academic.py` passes `config.llm.vision_model` when images
are present, `config.llm.text_model` otherwise. Both default to the same model
but can be configured separately for deployments with dedicated vision endpoints.

### Turn-budget math
The tool loop's wall-clock demand is roughly
`researcher_max_turns × config.llm.timeout_s` (worst case, if every turn hits
the LLM timeout) **plus** tool I/O (bounded per call by `tool_timeout_s`).
Keep the LLM-only product comfortably below `researcher_timeout_s` or
researchers will hit the outer timeout even when nothing is broken.
Defaults: 12 × 240s = 2880s, ~720s of tool-I/O headroom under 3600s.
`run_with_tools` logs per-turn LLM ms + tool ms to make budget exhaustion
diagnosable.

---

## Context Management Pattern (tool_loop.py)

`run_with_tools()` now accepts `max_context_tokens` (default 131072). When the
estimated token count of the message list exceeds 75% of this value, older
turns are summarised into a single compressed "user" message.

**Key implementation details:**

- **Token estimation**: uses `tiktoken` with a fallback to `cl100k_base` for
  custom models like `qwen3.5-122b`. Counts message framing overhead (~4
  tokens/message) plus content tokens from both top-level string fields and
  nested `tool_calls` dicts.
- **Exchange-aware truncation**: walks backwards from the end of the message
  list. An "exchange" is an assistant/user message **plus every tool message
  that follows it** (a tool response belongs to the assistant directly before
  it — keeping them together is what keeps the history valid for the OpenAI
  API). Keeps the last 3 complete exchanges; summarises everything before that.
  Do NOT revert to pairing an assistant with its *preceding* tools — that
  orphans tool responses and drops unanswered `tool_calls`.
- **Summarisation is async and non-fatal**: `_summarize_turns()` calls the LLM
  with a dedicated summarisation prompt. If it fails (timeout, API error), the
  original messages are kept unchanged — the loop continues without context
  compression.
- **75% threshold**: triggers before the model hits its absolute limit, leaving
  headroom for the summarised conversation to continue. Configurable per
  deployment via `config.llm.max_context_tokens`.

**Call chain:**
`config.llm.max_context_tokens` → `deep.py` → `researcher.py` → `tool_loop.py`

---

## Checkpoint Resume Pattern (checkpoint.py + deep.py)

The legacy deep and verified loops save versioned, owner/run-scoped JSON
checkpoints so a crash resumes without repeating completed work. `run_id` is
validated (`^[A-Za-z0-9_-]{1,80}$`) and resolved under the configured root.
Query-text auto-resume was removed for multi-user safety: resume explicitly with
the same run_id. `schema_version` is 2; old checkpoints remain readable where
possible, newer versions are rejected. Snapshots live in `SourceStore`, never in
checkpoints.

**Checkpoint save points (`deep.py`):**
```
planner → researchers → checkpoint (next_iteration stays N; critic pending)
→ critic → paper analysis → checkpoint → flush/replan → checkpoint next_iteration=N+1
→ next iteration; sufficient/final/error paths save N+1 before breaking
(the deep analysis pass runs right after the critic, BEFORE the sufficient/break checks, so
 analyses complete even on the final iteration and are available to the writer)
```
The checkpoint is saved **after** all state mutations for the iteration — i.e.
after refinements are flushed into the plan and critic gaps are enqueued, or
immediately before a `break`. Saving before the flush would strand
`pending_refinements` outside `plan.sub_questions`; on resume the top-of-loop
`if not pending: break` would silently drop them.

**Resume flow (`deep.py`, top of `deep_research()`):**
1. On startup, if `run_id` is set, calls `load_checkpoint(run_id, base_dir=..., owner=...)`
2. If a checkpoint exists and its `query` matches the current run, loads it and
   skips the planner entirely
3. The loop starts from `state.next_iteration`; a post-batch checkpoint keeps
   `next_iteration == N` so resume runs the critic without repeating covered
   researchers, then advances to N+1 after critic/replan
4. `is_covered()` prevents re-running researchers on sub-questions that already
   have drafts + citations
5. After the writer completes, the checkpoint is discarded via `discard_checkpoint()`

**What gets saved:**
- `ResearchState` serialised via pydantic `model_dump(mode="json")` — query,
  plan, sections, drafts, citations, iteration, pending_refinements,
  `deep_analyses`, `deep_analysis_requested` (new fields have pydantic defaults,
  so old checkpoints load unchanged)
- `run_id` metadata at top level for cross-reference

**Safety mechanisms:**
- Query validation: if the checkpoint's `query != original_query`, it's
  discarded and a fresh plan is created
- Non-fatal I/O: save/load/discard all catch exceptions and log warnings rather
  than crashing the agent
- Separate storage: checkpoints live in `./.cache/research_checkpoints/`,
  independent from the PDL SQLite store — no schema migration needed
- Atomic checkpoint writes: uses `tempfile` + `os.replace` so a crash mid-write
  never leaves a corrupted checkpoint
- Stuck sub-question detection: after `agent.max_subquestion_retries` (default 3)
  consecutive failures, a sub-question is forcibly marked covered with an empty
  draft, preventing infinite loops

---

## Security Patterns

### Path traversal sanitization (library/writer.py)
Always sanitize user-controllable strings before using them as file paths. The
PDF artifact slug is derived from the content `sha` (plus `arxiv_id` when
present) so distinct PDFs can never collide on the same file:
```python
# in _copy_pdf_to_store()
slug_base = (arxiv_id or sha) + "-" + (title or "untitled").replace("/", "_")[:32]
slug = re.sub(r"[^A-Za-z0-9._-]", "_", slug_base).strip() or "unknown"
```

### Config-path containment (microservice.py)
The `/research` endpoint accepts a `config_path`. Verify the *resolved* path is
contained in the allowed directory with `is_relative_to` — a `startswith` prefix
check is fooled by sibling dirs (e.g. cwd `/proj` vs `/proj_evil`):
```python
config_file = Path(request.config_path).resolve()
if not config_file.is_relative_to(_ALLOWED_CONFIG_DIR):   # _ALLOWED_CONFIG_DIR is .resolve()d
    raise HTTPException(status_code=400, detail="config_path outside allowed directory")
```

### Request timeout must not block on cancellation (microservice.py)
Do NOT use `asyncio.wait_for(run_research(...), 600)` for the HTTP deadline:
the agent runs blocking work via `asyncio.to_thread`, which cannot be
cancelled, so `wait_for` blocks until cancellation completes and the 600s cap
is defeated. Instead run the agent as a child task and use `asyncio.wait(...,
timeout=...)`; on timeout `task.cancel()` + `await asyncio.gather(task,
return_exceptions=True)` so the response returns promptly while the thread
finishes in the background.

### Citation URL validation (researcher.py)
Reject non-HTTP URLs and non-dict citation entries from LLM output:
```python
if not isinstance(c, dict):
    continue
url = c.get("url")
if not url or not url.startswith(("http://", "https://", "ftp://")):
    continue
```

---

## Multi-User Account Pattern (accounts/ + library/storage/registry.py)

Design: `docs/MULTI_USER_PLAN.md`; log: `docs/MULTI_USER_IMPLEMENTATION_LOG.md`.

- **Accounts are global; libraries are per-user.** The account registry
  (`<root>/registry.db` via `AccountStore`) never holds library data, and a
  user's library DB never holds account data. `user_id` (uuid4 hex) is the
  only on-disk identifier — never the email.
- **The resolution seam, not the storage layer, is multi-user.** One
  `StorageBackend` instance still represents exactly one personal library; the
  app middleware resolves the caller and opens their backend via
  `LibraryRegistry`. Do NOT thread `user_id` through `StorageBackend` methods.
- **`single_user` mode (default) must stay byte-compatible**: legacy layout
  (`<root>/index.db`), no registry, no login. Any change that alters
  single_user behavior needs an explicit justification in the plan doc.
- **The legacy migration only runs in `multi_user` mode**, is idempotent
  (marker in `registry_meta`), and is resumable after a partial move. Never
  adopt a stray `<root>/index.db` after the marker is set.
- **Session minting goes through `AuthService._mint_session`** — the single
  chokepoint for the future SSO `IdentityProvider`. Sessions store only the
  SHA-256 of the token, slide their expiry past half-TTL, and record
  `auth_method` for audit.
- **CSRF**: state-changing requests with a session must carry
  `X-Requested-With: XMLHttpRequest` (middleware-enforced); `/api/auth/*` is
  exempt. New state-changing routers must keep this contract.
- **Jobs ownership**: `ResearchJob.user_id` + a `<run_id>.user` sidecar in the
  checkpoint dir survive restarts; routers enforce ownership with 404 (not
  403) so job ids don't leak across accounts. The job pipeline is scoped by
  handing runners a config whose `pdl.root_dir` points at the user's library
  (`_with_library_root`) — runners never learn about users.
- `AccountStore` follows the same single-connection + `_serialized` op-lock
  discipline as `sqlite_backend.py` (see Concurrency Safety Patterns); never
  call a public serialized method from another one.

## ROS 2 Integration Pattern (`ros2_ws/src/deep_research_ros` + PyRIDE)

The ROS bridge is a **separate ament_python package**, not part of the
`deep_research` Python package. It depends on the standalone agent at runtime
and on `pyride_common_msgs` for `NodeMessage` / `NodeStatus`.

- **Entrypoint**: `await run_research(query, config, *, persist=None, ...)`.
  `persist=None` keeps the historical archive-everything behaviour when
  `pdl.enabled`; `persist=False` skips the writer/archive/glossary/tagging
  side effects, so a quick answer never enters the personal digital library;
  `persist=True` archives. The ROS job manager passes `False` for quick work
  and `True`/`False` for sophisticated modes based on membership in
  `integration.ros2.persist_paths` (default deep/academic/applied/url_source).
- **`Report.artifact_id` / `Report.persisted`** are set only after a successful
  archive. The ROS node uses `artifact_id`/`run_id` to build the library link;
  `persisted=False` means no link should be advertised.
- **Config**: the optional `integration.ros2` block in `config.example.yaml`
  (`node_id`, `public_base_url`, `report_url_template`, concurrency/caps,
  `quick_timeout_s`, `job_timeout_s`, `progress_interval_s`, `request_ttl_s`,
  `auto_mode`, `persist_paths`). The CLI/web UI ignore it; the node may override
  it with ROS params. Keep `public_base_url` without a trailing slash and point
  it at the running web UI service. `integration.ros2.enabled: false` makes node
  startup fail. When the ROS `config_path` parameter is left at `config.yaml`,
  the block's `config_path` is used as a fallback; an explicit ROS param wins.
- **Protocol**: versioned JSON envelopes inside `NodeMessage.command` and
  `NodeStatus.status_text`. `request_id` is the correlation and idempotency key
  (a duplicate request must not rerun the job). Types: `research.request`,
  `research.accepted`, `research.progress`, `research.completed`,
  `research.failed`/`research.rejected`, `research.cancelled`,
  `research.status`. Commands are capped at 64 KiB; `options`, `client`, and
  `notify` have smaller caps; request ids are stripped/bounded and priority is
  clamped to 1..127. `research.cancel`/`research.status` enforce the protocol
  version. Sophisticated terminal payloads carry a generic `notify` block plus a
  `notification` block (`service`, `id`, `status`, `title`, `summary`, `link`);
  quick terminal payloads carry `answer_markdown`. Quick failures/cancellations
  carry no generic notification block.
- **Job manager**: pre-classifies `auto` under `min(30s, quick_timeout_s)`,
  enforces `max_concurrent_jobs`, `max_jobs_per_user` (skipped when no client
  identity exists), and `max_queue`, runs jobs on a background asyncio loop, and
  keeps publishing on the ROS executor thread. Idempotency and per-user
  reservations are re-checked after the classification await and `_closed` is
  re-checked before enqueueing. A quick job's deadline starts at submit and
  includes classification/queue wait; sophisticated work uses the optional
  `job_timeout_s`. Terminal jobs/status payloads are TTL-evicted after
  `request_ttl_s`, terminal `_jobs` are hard-capped at 256, and status entries
  carry their own expiry. `status` synthesizes queued/running state for quick
  jobs (progress payloads are not cached) and is marshalled through the loop
  (`status_async`) rather than read from the executor thread. Jobs are in memory;
  a node restart drops in-flight jobs (deep checkpoints still exist on disk).
- **Notifications are channel-agnostic**: PyRIDE's `scripts/async_notify.py`
  (`NotificationRequest` + `AsyncNotificationManager`) and
  `scripts/notify_channels.py` (Discord DM/channel, speech, webhook, log) deliver
  terminal notifications after a Discord session may have been evicted. The
  manager is registered in `Mind.__init__` with `interests=None`; it survives
  session eviction. Do NOT put research-specific delivery logic in the agent or
  the node. `research_request` calls `AsyncNotificationManager.expect(
  request_id, notify)` before publishing; unsolicited `notify` blocks in a
  `NodeStatus` are ignored and the stored spec selects channel/target. This
  closes the arbitrary-channel/webhook injection path on the unauthenticated
  ROS topic. Other long-running services must call `expect` before starting
  work and keep a stable request id. The expectation registry is lock-guarded
  because `expect` runs on session threads while `_expected_for` runs on the ROS
  callback thread. Dedupe marks are removed after a failed send so a redelivered
  terminal payload can retry. `research_request` only expects for
  sophisticated/auto modes, forgets on quick completion/rejection/no-notification
  failures, has a `_done` guard against late callbacks, and arms its timeout
  before publish. Notify booleans are normalized (`"false"`/`0`/`"no"` are
  false). The guard OTP resolver resolves only explicit `DiscordUserMap`
  targets; a missing mapped member returns `None` instead of falling back to a
  raw username. `options`/`deadline_s` are reserved protocol fields, not live
  config overrides.
- **OTP consolidation**: the verified guard envelope path in
  `nodemsg_manager` still owns HMAC verification, expiry, dedupe, and trusted
  source checks; only after verification does it call
  `AsyncNotificationManager.dispatch` for `discord_dm`. The direct
  `DiscordMessenger` path remains as a fallback when no manager is injected.
  Never log `code`, `text`, summaries, links, or status bodies.
- **PyRIDE custom clients**: `research_request` publishes a `research.request`,
  registers for `NodeStatus`, stores the quick answer or the accepted
  acknowledgement, and completes. It must use the quick timeout as the initial
  wait for `auto`/quick, not the ack timeout. `research_cancel` is the optional
  cancellation client.
- **Intention routing**: `scripts/intentions.json` is a generic registry
  (`name`, `description`, `examples`, `action`, `parameters`, `bind`,
  `fallback`). `resolve_intention` is the reusable LLM resolver; it stores
  `INTENT_NAME`, `INTENT_ARGS`, `INTENT_CONFIDENCE`, `INTENT_REASON`,
  `INTENT_MATCHED`, flattened `INTENT_ARG_<UPPER>`, and the intent `bind` keys.
  `dispatch_intention` plays the resolved action through `ActivityManager`.
  Keep the producer (resolver) and consumer (compare) in **separate Actions**.
- **Verification**: run `uv run pytest` in `deep_research`; run
  `python3 -m pytest tests -q` and `python3 -m compileall -q scripts` in
  `pyride`; run the ROS package tests with the ROS env sourced and `deep_research`
  on `PYTHONPATH`; `colcon build --packages-select deep_research_ros`.

## Cache TTL Clock

## Research Upgrade Pattern (verified engine, evidence, planning, scholarly, safety)

The accepted plan is `docs/RESEARCH_UPGRADE_PLAN.md`; progress and rollout
limits are recorded in `docs/RESEARCH_UPGRADE_IMPLEMENTATION_LOG.md`.

- **Two axes, no silent mixing:** profiles (`general|academic|applied|mixed`,
  resolved from mode aliases or explicit overrides) are evidence/source policies;
  engines (`legacy|verified`) select implementation. `research.engine` defaults
  to `legacy` until full live canary gates are measured and pass. Verified covers deep/academic;
  quick lookups never pay for recon. Every report carries `profile`, `engine`,
  and (for verified) `verification_status`.
- **Evidence before prose:** `research/source_store.py::SourceTrackingRegistry`
  snapshots every successful tool result under the run-scoped `SourceStore`
  (never the checkpoint). `research/evidence.py` extracts claims only from
  snapshots actually included in the prompt, validates exact/normalized quotes
  in code (with offsets), then runs an independent semantic claim verifier. The
  prompt includes the facet catalogue; final coverage would otherwise be
  impossible for multi-facet plans. Long snapshots are processed in offset-
  tracked chunks, and a source is retired only after its final chunk and a
  terminal semantic verdict; a transient verifier failure stays retryable.
  A page/section label is checked only when a page map exists; without a map it
  is advisory metadata and does not discard an otherwise valid quote. Quote
  existence alone never marks a claim supported; unknown facet IDs are rejected;
  only semantically supported spans with an explicit supporting stance are
  writer-visible and count toward coverage. Post-write verification checks all
  non-code lines (including short sentences, headings, and blockquotes; code
  fences are skipped); the bounded repair deterministically removes the full
  failed sentence (never an LLM free-form rewrite that could add unverified
  prose). The claim cap is recorded as `insufficient`, and verifier/evidence
  failures are visible (`insufficient`/`partial`), never treated as success.
- **Citations are provenance, not prose:** never synthesize a `Citation` from a
  prose URL or model JSON. `sanitize_report_citations` removes unknown inline
  URLs (including parenthesised bare URLs); verified bibliographies require
  available captured source IDs/URLs, not blocked/failed records. Retracted
  scholarly citations are removed from evidence/citations with a visible
  `blocked_sources` reason. Citation dedupe keeps provenance (`source_id`,
  canonical IDs, retraction flags) when confidence metadata changes.
- **Planning is bounded:** `research/planning.py` derives a brief preserving the
  original query verbatim, runs search-only reconnaissance (no full PDFs), then
  validates a plan (required facets, budgets, dependency cycles, duplicates,
  disconfirming queries). Invalid plans fall back with a recorded reason.
  Critic changes are versioned `PlanPatch`es capped by plan/sub-question limits;
  a candidate patch is validated before committing (a rejected patch does not
  mutate the plan) and must give every added facet a work item; final-round
  gaps/pending refinements are marked incomplete, not dropped. Brief facets are
  deduplicated and capped to `research.max_subquestions`, so a fallback plan
  cannot exceed the work cap.
- **Budgets and concurrency:** `RunBudgetTracker` charges LLM/tool calls
  atomically, reserves writer/verification calls and estimated token admission
  up front, reconciles actual usage, and counts queue wait against the run
  deadline. `llm/gate.py::ProcessLLMGate` is a single process-wide gate using a
  thread-safe active counter (works across event loops; capacity can only be
  tightened), configured by `llm.max_concurrent_requests`;
  every `LLMRouter`/legacy `LLMClient` call path wraps the client boundary so
  one logical call holds one permit through fallback/retries, and fallback token
  usage is reconciled. Raw `.primary`/`.get()` accessors return gated proxies.
  Verified delegated
  researchers are bounded by `research.max_parallel_subagents`; stage semaphores
  remain lower caps. The process limit does not cover multiple worker processes.
  A resumed verified invocation creates a fresh tracker and clears the persisted
  `budget_exhausted` flag; budget usage is per invocation, not cumulative.
  `llm/tokens.py` caches tiktoken lookups and falls back to a deterministic
  UTF-8 byte heuristic if the tiktoken BPE data cannot be downloaded, so token
  budgeting and hermetic tests do not require network access.
  Only verified runs use `RunBudgetTracker`; legacy manifests currently report
  zero token cost and legacy ignores `research.max_llm_calls`,
  `max_tool_calls`, `max_tokens`, and `wall_clock_s`. Live cross-engine cost
  comparisons need external caps and/or legacy token accounting.
- **Retrieval safety:** all model-controlled fetch/HEAD/direct-PDF/browser
  navigation uses `tools/url_policy.py` (http/https, no credentials, public DNS
  addresses only, manual redirect revalidation, and connection-time IP pinning
  via `PinnedDNSBackend` so DNS rebinding cannot bypass validation). PDF tools accept managed
  `document_id`s or canonical paths inside `pdf_vision.allowed_pdf_roots` plus
  cache/library roots, require `%PDF-`, enforce size/render caps, and reject
  symlink escapes. `browser_evaluate` is not model-callable. Browser navigation
  is fail-closed by default (`browser.allow_navigation=false`); operators can
  opt in only for trusted networks. The external Playwright MCP server cannot
  enforce the request-level policy for page-initiated subresources/redirects;
  `browser.blocked_origins` is defense-in-depth, not a security boundary.
- **Retrieval honesty:** empty backends are soft failures in web_search too;
  filters unsupported by fallback backends are reported; final caps apply after
  merging; ranking uses reciprocal-rank fusion; canonical URL normalization
  strips fragments/tracking parameters; paid quotas count HTTP attempts and are
  shared through `ProviderQuota`. PDF extraction empties are not cached; PDF
  downloads validate header/trailer and write atomically; arXiv cache keys keep
  explicit versions separate from the latest slot; `fetch_page fresh=true`
  bypasses stale cache. HEAD probing follows and revalidates redirects through
  the same shared `policy_request` helper as GET/direct-PDF fetches.
- **Scholarly layer:** `research/scholarly.py` merges OpenAlex + Crossref by
  DOI→arXiv→OpenAlex/S2→URL without losing richer metadata; supports aligned
  pagination by building a fair interleaved prefix from every provider before
  dedupe/limit (so a full first-provider page cannot starve Crossref, and a
  dedupe never skips merged results),
  date windows, explicit unsupported filters, references, forward citations
  (OpenAlex), retraction/correction flags. Academic graph edges carry
  `edge_provenance`/`edge_confidence`; unresolved/failed nodes are excluded from
  final graph/bibliography; retracted seeds are excluded with a visible warning.
  Paper analysis records study design/population/sample/outcomes/effect
  sizes/limitations/funding/conflicts/page evidence.
- **Evaluation:** `scripts/eval_research.py` scores the 32-task golden set
  (`tests/eval/golden_tasks.json`); absent results/legacy verification are
  `not_evaluated`, never zero. Overall `partial` is its own summary bucket (not
  failed), live run exceptions are recorded as failed rather than lost, and
  blocked/failed source records cannot satisfy citation validity.
  Live mode supports explicit `--task-id` selection, `--engine`, pinned
  `--route deep|academic`, `--planning`/`--no-planning`,
  `--recon`/`--no-recon`, budget caps, `--run-timeout-s` hard per-run cap,
  arm labels, and `--save-results` raw-row capture; outputs record `run_spec`.
  `--judge` evaluates each live report with the separate secondary endpoint
  (`research/judge.py`) while temporary source snapshots still exist. The judge
  is blinded to engine/arm/verification metadata and records abstention,
  usefulness, semantic facet status, and load-bearing claim verdicts; judge
  errors are explicit, and `not_supported_rate` counts unsupported +
  unverifiable. It is an independent LLM judge, not yet a human-calibrated gold
  standard. A capped live smoke on `jetpack2`
  (2027-01-02) is recorded in the local evaluation artifact archive outside the
  repository (`live-smoke-2027-01-02/`).
  It is not gate sign-off: verified smoke runs exhausted tight budgets before
  verification, legacy lacks token/budget accounting, and no independent claim
  or abstention judge has run.
  A full bounded 32-task × 3-arm matrix with blinded judging is recorded in the
  local evaluation artifact archive outside the repository
  (`live-canary-2027-01-02/`; 96 rows, 0 orchestrator
  failures). Its gates were NOT met: judge `not_supported_rate` was ~52% for
  all arms (required ≤ half of legacy 52.60%), planning cost ~3.93× tokens
  with worse coverage per token, verified reports returned almost no
  top-level citations, and planning had 9 budget-exhausted runs / 2 timeouts.
  Only explicit abstention improved. Phase A paid-provider exhaustion forced
  phase B to SearXNG-only; bounded evaluation budgets were used after
  production budgets timed out. Production-budget consistent-provider
  confirmation and human judge calibration remain pending;
  `research.engine` stays `legacy` by default.
  `scripts/check_quality.sh` runs full coverage
  (>=80%), ruff, and scoped mypy; CI uses `.github/workflows/quality.yml`.
  Hermetic tests block external sockets/DNS and use tmp checkpoints.
- **Resume/ownership:** checkpoints persist `engine` and resolved `profile`
  metadata; resume rejects cross-engine/profile mixing, and restored web jobs
  reuse those saved choices. In multi-user mode the
  per-user root basename (`<user_id>`) namespaces checkpoint/source stores, and
  web jobs use owner directories plus the existing `<run_id>.user` sidecar;
  `SourceStore` validates owner as a safe path component.

---

## Cache TTL Clock

`fetch_page`'s `_PageCache` uses wall-clock `time.time()` timestamps (persisted
in the diskcache value) rather than `time.monotonic()`, because the cache must
survive process restarts — `monotonic()` resets on reboot and would make every
entry look infinitely old. The known tradeoff: NTP/system-time jumps can cause
spurious expiry or indefinite retention. Only switch to `monotonic()` for
in-process caches that don't need to persist.
