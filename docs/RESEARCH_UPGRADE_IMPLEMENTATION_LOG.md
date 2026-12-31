# Research Upgrade — Implementation Log

Status: implementation complete for the accepted plan, offline verification
complete; live canary measurements and rollout-gate sign-off remain pending.
Adversarial review is recorded at the end after it runs.

## M0 — Evaluation harness, hermetic tests, manifest

Implemented:
- `tests/conftest.py` autouse hermetic fixture: temporary checkpoint root,
  ambient credential removal, external socket/DNS blocking, synthetic public
  resolution for mocked test domains, live-test skip guard.
- Agent/checkpoint/progress tests use temp library/cache/checkpoint/source paths;
  checkpoint tests no longer write fixed files into the real workspace.
- `scripts/eval_research.py` + `deep_research/research/evaluation.py`: 32-task
  golden set (`tests/eval/golden_tasks.json`, 8 each profile), deterministic
  scoring, explicit `not_evaluated` status, offline/live modes, temporary run
  roots in live mode. `docs/RESEARCH_EVALUATION.md`; baseline at
  `docs/eval_results/baseline-2026-12-31.json` (all live metrics not evaluated
  because no live network/LLM run was performed here).
- Run manifest: `RunManifestBuilder` records run_id, engine, resolved profile,
  models per role, prompt hashes, provider availability, redacted config hash,
  token/tool/time usage, source count, status. Redaction strips credential keys;
  manifests are attached to `Report` and passed as archive config snapshots.
- Quality gates: `scripts/check_quality.sh` runs full coverage (`--cov`, fail
  under 80), ruff, and scoped mypy; `.github/workflows/quality.yml` installs dev
  plus optional test extras. Pytest live/eval markers registered.

Self-review:
- Caught field placement error (`max_concurrent_requests`/`max_retries` initially
  landed on `SecondaryLLMConfig`; moved to `LLMConfig`).
- Corrected source-record collection (records live on the tracking wrapper, not
  the store) and manifest model attachment (call builder before finish, not on
  the immutable manifest model).
- Baseline deliberately does not fabricate zero scores for absent live runs.

## M1 — Trust boundaries and retrieval correctness

Implemented:
- `tools/url_policy.py`: http/https only, no credentials, standard ports only,
  literal and DNS-resolved address rejection (private/loopback/link-local/
  multicast/reserved/IPv4-mapped), mixed-resolution rejection. Used by
  `fetch_page` (manual redirect revalidation), HEAD probing, direct/archived URL
  PDF downloads, and browser navigation.
- Managed PDF access: `ToolRegistry` document roots/document IDs; PDF tools
  accept `document_id` or a canonical path contained in configured/cache/library
  roots, verify `%PDF-`, enforce byte/page caps, reject symlink escapes; arxiv
  download returns a document ID; PDF extraction is never cached empty.
- URL policy and browser changes: `browser_evaluate` hidden/rejected for model
  callers, researcher scopes reject click/evaluate.
- Cache/retrieval: atomic PDF writes with header/trailer validation; `fresh=true`
  bypass; default page TTL lowered to 24h; arXiv cache keys explicit versions
  separately and validates header/trailer; web-search empty backends fall through,
  unsupported fallback filters reported, partial variant failures reported,
  non-empty cache only, final cap after merge, RRF ranking, canonical domain
  diversity; blog search reports backend errors/actual backend/cap; shared
  `ProviderQuota` counts paid HTTP attempts across search/blog/rescue; Firecrawl
  rescue single-flight re-checks cache and cancellation cleanup initializes result.
- Tool guard: one absolute timeout covers semaphore queue + call; scoped extra
  tools use the same guard; malformed JSON/non-object args return a tool error
  instead of invoking with `{}`.

Self-review:
- Fixed redirect error wrapping (`URL_POLICY:`), PDF fixture/trailer contracts,
  and a Firecrawl single-flight race where a caller that began before rescue
  completed could miss the cache and pay twice.
- Added tests for private/rebinding URLs, redirect-to-private, symlink escape,
  page clamp, and source snapshots/quote validation.

## M2 — Source snapshots, evidence ledger, verification, loop/concurrency

Implemented:
- `SourceStore` (owner/run-scoped immutable snapshot text/raw, content hash,
  atomic writes) and `SourceTrackingRegistry` capturing every successful tool
  result; source IDs attached to citations. Large content stays out of
  checkpoints.
- Contract models: brief/facet/recon/source/evidence/claim/claim-evidence/
  verification/coverage/budget/usage/manifest; additive report fields.
- Source-backed evidence extraction from selected snapshots only; deterministic
  quote validation (exact then whitespace-normalized; altered values rejected);
  only validated spans writer-visible; rejected spans remain ledger/unverified.
- Evidence-aware critic receives coverage matrix/budget; strict failure returns
  unknown/retryable rather than sufficient; structured `PlanPatch`; coverage
  completeness is required before a sufficient stop.
- Post-write verification segments sentences, sanitizes unknown inline URLs,
  checks cited and uncited factual sentences against evidence/snapshots, makes
  verifier failure visible, runs at most one bounded repair, deterministically
  removes failed original sentences still present, and reports
  supported/partially_verified/unsupported/insufficient.
- Verified engine (`paths/verified.py`) wires brief/recon/plan/evidence/critic/
  replan/writer/verify/repair with budgets, reserved writer+verification calls,
  bounded subagent semaphore, versioned replanning, checkpoint after batches/
  evidence/paper analysis/replans, and partial retention.
- Legacy loop: bounded concurrent researchers, post-batch + post-critic
  checkpoints, persisted next_iteration/attempt counters, final-round gaps/pending
  marked incomplete, checkpoint schema 2, run_id validation, owner scoping,
  query auto-resume removed. Researcher citation gating never synthesizes prose
  citations.
- Concurrency: application-owned per-loop `ProcessLLMGate`; `GatedLLMClient` and
  `FallbackClient` hold one permit per logical call through retry/fallback;
  `LLMClient` and every `LLMRouter` call path gated; `RunBudgetTracker` atomic
  charge/reservation/deadline/token accounting; `BudgetedToolRegistry` charges
  tools and enforces deadline; `research.max_parallel_subagents` caps delegated
  researchers.

Self-review:
- Fixed prompt template missing `{sources}` placeholder discovered by the
  verified end-to-end test; corrected verified/legacy checkpoint stage semantics
  so post-batch resume runs the critic without repeating researchers and advances
  next_iteration only after critic/replan.
- Tightened strict mypy findings instead of weakening the gate; no silent
  fallback to legacy evidence inside verified reports.

## M3 — Profiles and bounded Planning & Recon

Implemented:
- `research/planning.py`: profile policies with lane/evidence/method standards;
  mode aliases resolve profile independently of engine; explicit CLI `--profile`,
  REST `profile`, `run_research(profile=...)`.
- Brief preserves original query verbatim; bounded search-only recon (query/fetch
  caps, no full PDF analysis, partial/budget stop); planner output includes
  facets, priorities, lanes, acceptance criteria, dependencies, disconfirming
  queries, stop conditions, must-not-claim, and budgets.
- Deterministic plan validator rejects missing required facets, dependency
  cycles/missing deps, duplicates/restating query, invalid hints, over-budget
  allocations, missing work items, and no disconfirming queries; fallback plan
  records reason.
- Versioned `PlanPatch` replanning bounded by plan version and sub-question caps;
  pending refinements/counter-evidence become bounded work rather than dropped;
  planner/recon can be disabled independently; quick lookups never invoke it.

Self-review:
- Recon uses only search/metadata and optional landing fetches, never PDF/full
  analysis; quota denominator defined in plan as planned evidence effort; fallback
  plan is constructed valid rather than bypassing validation.

## M4 — Scholarly discovery and academic profile

Implemented:
- `research/scholarly.py`: OpenAlex + Crossref provider abstraction, normalized
  `ScholarlyWork`, canonical dedupe/merge DOI→arXiv→OpenAlex→URL, in-memory TTL
  cache, search pagination/offset, date windows, sort, explicit unsupported
  filters, get by identifier, backward references, OpenAlex forward citations,
  retraction/correction flags. Semantic Scholar remains optional/future (not
  implemented as a provider in this pass).
- Tools `scholarly_search`, `scholarly_get`, `scholarly_related` registered under
  `research.scholarly.enabled`; used by academic recon and academic seeds.
- Academic graph: `PaperNode` verification status/publication/retraction fields;
  `CitationGraph` edge provenance/confidence; LLM reference edges labeled
  `pdf_reference` only when the ID occurs in actual paper text, otherwise
  `llm_candidate`; unresolved/failed nodes excluded from final graph and
  bibliography; retracted metadata seeds excluded with visible warning and
  blocked-source records; `scholarly:` synthetic nodes use abstract-only path.
- `PaperAnalysis` + prompt capture study design, population, sample size,
  intervention/exposure, outcomes, effect sizes, funding, conflicts, venue/type,
  retraction status, page evidence, paper-reported vs secondary claims.
- Academic route uses the shared verified engine when `engine=verified`;
  legacy academic remains available and hardened.

Self-review:
- Graph pruning preserves analyzed nodes/edges and removes only unresolved/failed
  nodes; existing recursion/cap tests pass. Retraction exclusion is explicit, not
  silent. Provider fields unsupported by a backend are disclosed.

## M5 — Controls, rollout, documentation

Implemented:
- `research.engine` (`legacy|verified`, legacy default) + CLI/REST overrides;
  verified initially deep/academic; other routes keep legacy behavior with source
  tracking/safety and report `engine=legacy` (no mixed verified presentation).
- Report/API expose verification status/counts/records, coverage, brief, sources,
  manifest, profile, engine, budget/repair flags. CLI JSON and markdown renderer
  carry additive fields.
- Updated `README.md`, `config.example.yaml`, `docs/REST_API.md` + OpenAPI
  snapshots, `docs/AGENTS.md`, `docs/RESEARCH_EVALUATION.md`, accepted plan
  status; this implementation log.
- Full suite passed with 82.93% coverage before the final review fixes; ruff
  clean; scoped mypy clean. Final post-adversarial gate after removing dead
  duplicate code: **1,058 passed, 4 skipped, 83.04% coverage**, ruff clean,
  scoped mypy clean.

Rollout note: live baseline/canary arms (legacy vs verified without planning vs
verified with planning/recon; academic legacy vs shared profile) were NOT run
because this environment has no live LLM/network evaluation. `research.engine`
therefore remains `legacy` by default. The gates and harness are in place; the
default switch must wait for measured results.

## Adversarial review

An adversarial read-only subagent reviewed the implementation against the plan
and reported 15 prioritized findings. Each was checked against code and tests;
the valid findings were fixed or explicitly constrained. The review also
confirmed the PDF containment/signature/cap checks, source snapshot atomicity,
quote number/word rejection, citation sanitization, reserved post-write calls,
shared paid-attempt quota, scholarly date filters/dedupe/retraction flags,
academic graph pruning, `not_evaluated` baseline semantics, and manifest
redaction as sound.

Resolved in post-review hardening:

1. **DNS rebinding TOCTOU:** added `PinnedDNSBackend` + `make_policy_transport`;
   fetch/HEAD/direct-PDF clients now validate and connect to the resolved public
   IP at the TCP layer while preserving URL/Host/SNI. Tests cover private literal
   and mixed-resolution rejection at connect time.
2. **Browser page-initiated requests/redirects:** browser navigation is now
   fail-closed by default (`browser.allow_navigation=false`). Operators can opt
   in only for trusted networks. The external Playwright MCP server cannot
   enforce the shared request-level policy for page subresources/redirects;
   `browser.blocked_origins` is explicitly documented as defense-in-depth, not a
   security boundary. This residual is a deliberate trusted-network opt-in.
3. **Fallback token usage / token admission race:** `FallbackClient` reconciles
   response usage; `RunBudgetTracker` atomically reserves an estimated token
   allowance before dispatch and reconciles actual prompt/completion tokens.
   LLM calls are wrapped by the run deadline, including fallback chains.
4. **Gate scope / raw client bypass:** replaced per-event-loop semaphores with
   one process-wide, thread-safe gate shared across loops (capacity only
   tightens); `LLMClient.get()` and `LLMRouter.primary` return gated proxies.
5. **Extractor self-attestation:** quote validation is no longer sufficient.
   An independent semantic claim verifier (`verify_claims.txt`) runs after quote
   checks; unknown facet IDs are rejected; only semantically supported spans
   become writer-visible and count toward coverage/sufficiency.
6. **Cross-engine/profile checkpoint mixing:** checkpoints persist `engine` and
   resolved `profile`; `checkpoint_resume_allowed` rejects cross-engine/profile
   resume. Regression tests cover both directions.
7. **Independent-source counting:** independence keys collapse duplicate source
   records by canonical DOI/arXiv ID or canonical URL, and facet source counts
   use unique keys rather than summed source IDs. Syndication/shared-publisher
   detection beyond canonical work/URL identity remains a documented limitation.
8. **Extraction consuming omitted sources:** only snapshots actually included in
   the prompt are marked extracted; truncated extraction output leaves sources
   eligible for retry.
9. **Page/offset validation:** whitespace-normalized quotes now retain original
   offsets; asserted pages are checked when a page map exists and are marked
   unverified when a page claim cannot be validated.
10. **Long-sentence repair truncation:** deterministic repair removes the full
    original failed sentence, not the 800-char display prefix; regression test
    covers a >800-char sentence.
11. **Planning/replan edge cases:** fallback plans include every required facet
    (never truncated by breadth) and are validated with errors recorded; facet
    matching requires normalized substring/all significant tokens (including
    short tokens such as AI/EU); plan patches rebuild facet maps after revisions,
    enforce facet/question caps, and log only actually accepted questions;
    recon reports `BUDGET_EXHAUSTED` and note-cap stops as partial.
12. **Coverage gap loss:** `_rebuild_coverage` merges previously recorded
    critic/replan/final-cap gaps into recomputed coverage instead of replacing
    them; regression test covers preservation.
13. **Owner/path scoping:** `SourceStore` validates owner and containment;
    multi-user roots derive owner from the user-id directory; web jobs use
    owner checkpoint directories while retaining the `<run_id>.user` sidecar for
    restore/ownership. Tests cover unsafe owner rejection and job pause/restore.
14. **Firecrawl waiter cancellation:** waiters use `asyncio.shield(fut)` so a
    waiter timeout cannot cancel the shared owner future for other waiters.
15. **OpenAlex offset pagination:** provider returns actual returned-end
    `next_offset`; unaligned offsets slice the aligned page and service/tools
    advance by the actual boundary instead of repeating or skipping records.

Remaining explicit limitations (not silently claimed as solved):
- Browser opt-in still relies on an external MCP server; page-initiated network
  requests are not request-intercepted. Default is disabled.
- Source independence beyond canonical work/URL identity (e.g. syndicated copies
  across unrelated domains, shared authors/publisher) is not fully modeled.
- Live canary/rollout-gate measurements remain pending; default engine stays
  legacy.
