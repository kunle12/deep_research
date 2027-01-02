# Research Upgrade — Implementation Log

Status: implementation complete for the accepted plan, offline verification
complete; capped smoke and a full bounded 32-task × 3-arm live canary matrix
with blinded judging are recorded, but the rollout gates were not met.
Two adversarial reviews are recorded at the end.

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
  the local evaluation artifact archive's `baseline-2026-12-31.json` (kept outside
  the repository; all live metrics not evaluated because no live network/LLM run
  was performed here).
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
   the prompt are marked extracted; long snapshots advance by offset-tracked
   chunks only after a terminal verdict, and truncated extraction output leaves
   sources eligible for retry. A transient semantic-verifier failure keeps the
   source retryable instead of consuming it for the rest of the run.
9. **Page/offset validation:** whitespace-normalized quotes now retain original
   offsets. Asserted pages are checked when a page map exists (a mismatch is
   unverified); with no page map the label is advisory metadata and does not
   invalidate an otherwise exact, semantically supported quote.
10. **Long-sentence repair truncation:** deterministic repair removes the full
    original failed sentence, not the 800-char display prefix; regression test
    covers a >800-char sentence.
11. **Planning/replan edge cases:** fallback plans include every required
    (deduplicated, brief-capped) facet and are validated with errors recorded;
    brief facets are capped to `research.max_subquestions`; facet
    matching requires normalized substring/all significant tokens (including
    short tokens such as AI/EU); plan patches rebuild facet maps after revisions,
    enforce facet/question caps, and log only actually accepted questions;
    recon reports `BUDGET_EXHAUSTED` and note-cap stops as partial.
12. **Coverage gap loss:** `_rebuild_coverage` preserves externally recorded
    critic/replan/final-cap/evidence gaps while rebuilding per-facet gap text
    from the current claims (so resolved facets do not keep stale auto-gaps).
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
- A bounded full 32-task × 3-arm canary matrix has been run (see the
  2027-01-02/03 full-matrix follow-up), but its rollout gates were not met and
  the measurement was confounded by a mid-matrix provider switch and bounded
  evaluation budgets. Production-budget consistent-provider confirmation and
  human judge calibration remain pending; the default engine stays legacy.

## Second adversarial review (2027-01-01)

A second read-only adversarial subagent reviewed `7401eb4` against its parent
and reported 15 prioritized findings plus additional confirmed lower-priority
issues. Each was checked against the code, reproduced where feasible, and fixed
with regression coverage in `tests/test_research_review2.py`.

Resolved:

1. **Multi-facet coverage was impossible:** the extraction prompt requested a
   `facet_id` but never supplied the facet catalogue. The prompt now includes
   every facet ID/question/acceptance criterion, invalid IDs get a deterministic
   fallback from the sub-question that cited the source when unambiguous, and a
   two-facet prompt-driven test proves both facets can become covered.
2. **Page assertions could never validate:** no production path populated
   `page_map`. A missing map no longer rejects a quote (the page label is
   advisory metadata); a supplied map is still checked and a mismatch rejects.
   Long snapshots now use persisted character offsets and are advanced only
   after a terminal verdict, so the tail is not lost or marked extracted early.
3. **Transient verifier failure consumed sources:** semantic-verifier
   exceptions/incomplete responses now leave affected sources retryable, and
   only completed terminal verdicts retire a source or advance a chunk.
4. **Post-write verification bypass:** short sentences (previously <35 chars),
   headings, and blockquotes are now verified; code fences, link definitions,
   table separators, and horizontal rules are the only skipped markup. The
   verifier prompt marks purely structural text as a non-claim. The claim-cap
   overflow remains an `insufficient` record. Per-sentence evidence digests are
   now bounded by `max_context_tokens` rather than always consuming 12k chars.
5. **Legacy first-iteration resume skipped the critic:** `next_iteration == 0`
   is now a valid v2 boundary (`_resume_start_iteration`), with the old
   iteration+1 fallback limited to older checkpoints.
6. **Scholarly provider starvation/pagination gaps:** search builds a fair
   interleaved prefix from every provider, merges it, then applies offset/limit
   (so OpenAlex can no longer fill every page before Crossref). Canonical IDs
   are DOI/arXiv-first and source independence recognizes OpenAlex/S2 keys.
7. **Stale coverage gaps:** `_rebuild_coverage` preserves external critic/replan/
   final-cap gaps but rebuilds the generated per-facet gap strings from current
   claims; a facet that becomes covered no longer keeps "no verified claim".
8. **Sanitizer missed parenthesized bare URLs:** the bare-URL lookbehind no
   longer exempts `(`, while allowed markdown links remain untouched.
9. **Plan patches bypassed validation:** patches now operate on a candidate copy
   and reject newly introduced validation errors (dependency cycles, dangling
   facet references, orphan added facets). The critic parser now actually parses
   `revise_facets`/dependencies rather than leaving that API dead. Required brief
   facets are deduplicated and capped to `max_subquestions`, and fallback plans
   accept that cap, so oversized briefs cannot run an over-limit plan.
10. **Resume stuck as budget-exhausted:** a valid resume creates a fresh tracker
    and clears the persisted `budget_exhausted`/coverage flag explicitly (the
    budget is per invocation, not cumulative).
11. **Evaluation accounting:** `partial` is a separate summary bucket (was
    counted as failed), `--live` exceptions remain failed recorded results, and
    blocked/failed source records cannot satisfy citation validity or source
    diversity.
12. **Lower-priority regressions/fixes:** HEAD probes follow and revalidate
    redirects via the shared `policy_request`; legacy manifests get elapsed
    time and include POST-role models; owner-scoped checkpoint discard removes
    the root `.user` sidecar; the hermetic getaddrinfo fixture reads `family`
    from the correct argument; `max_recon_queries=0` runs no query; failed
    source records are excluded from sanitizer/bibliography provenance;
    all-empty web-search backends return success-with-no-results instead of an
    error; the pinned DNS backend is verified after installation; extracting a
    long source drains candidates without starving later citations; empty-query
    early returns no longer leak ContextVar state; citation dedupe preserves
    `source_id`/retraction metadata; a completed-coverage critic that proposes no
    work now advances iteration and stops deterministically; and arxiv-ID-only
    citations survive the prose filter without requiring a URL.
13. **Retraction enforcement in verified runs:** `scholarly_search` citations
    now carry `retraction_status`; retracted citations are removed from
    evidence/citation input, their source records are marked unsupported, and a
    visible blocked-source reason is recorded. Corrected work remains visible.

Final gate after these fixes: **1,086 passed, 4 skipped, 83.54% coverage**,
ruff clean, scoped mypy clean.

Residual limitations after this review:
- Optional page-map validation is fail-closed only when a page map exists; no
  production extractor currently emits a page map, so page numbers are advisory
  metadata rather than independently checked coordinates.
- Verified budgets are per invocation: a resume starts with fresh call/token/
  time allowances (the old exhaustion flag is cleared) rather than carrying
  cumulative usage across checkpoint invocations.
- Fetch/PDF response-size caps are checked after httpx has buffered a response
  (pre-existing). They still bound downstream processing but do not prevent the
  initial allocation; streaming byte caps remain future work.

## CI follow-up (2027-01-01)

The GitHub `quality` workflow failed on a fresh runner although the local gate
passed. `tiktoken` had no cached `cl100k_base` BPE file there, so
`tiktoken.encoding_for_model()` tried to download it; the autouse hermetic
socket guard correctly blocked that download and many token-counting tests
raised `ConnectionError`/`KeyError`. Local runs had the cached encoding, which
masked the dependency.

`llm/tokens.py` now caches tiktoken lookups and the `cl100k_base` fallback, and
degrades to a deterministic UTF-8 byte estimate (~4 bytes/token) when the BPE
data is unavailable. A regression test simulates the unavailable-download
case. Verified with a fresh empty `TIKTOKEN_CACHE_DIR` as well as the normal
suite.

That rerun then surfaced a second CI-only issue: mypy was configured for target
Python 3.11 while the workflow runs Python 3.12; the Linux `rpds` wheel's stub
uses PEP 695 type-parameter syntax that mypy rejects while emulating 3.11. The
mypy target now matches the CI runtime (3.12); `requires-python` remains
`>=3.11,<3.14`.

## Deployment follow-up (2027-01-01)

While redeploying `7250757` to `jetpack2`, two latent issues were found and
fixed:

- `deploy/install-system-service.sh` rewrote `/home/researcher` paths for a
  non-researcher installing user but left `User=researcher` / `Group=researcher`,
  so systemd exited with `217/USER` on hosts without that account. The installer
  now retargets paths and both user fields, validates that the service user
  exists before writing the unit, and supports a rootless `--render-only`
  preview. Regression tests cover rendering and the invalid-user refusal.
- Firecrawl rescue single-flight still had a cache/lock race: a caller whose
  first cache check returned empty could pause while the owner cached its result
  and popped the in-flight future, then acquire the lock, miss both, and start a
  second paid scrape. `_rescue_blocked()` now re-checks the cache under the
  lock. A deterministic regression test pauses the late caller at that point;
  it records two scrapes on the old code and one with the fix.

## Live smoke follow-up (2027-01-02)

The live evaluation runner now supports explicit `--task-id` selection,
`--engine`, pinned `--route`, `--planning`/`--no-planning`,
`--recon`/`--no-recon`, research budget caps, arm labels, and raw row capture
(`--save-results`). Tests cover arm overrides and CLI task selection.

A capped smoke was run on `jetpack2` at `8cc1a64` against the live endpoint,
SearXNG, Tavily, Firecrawl, OpenAlex, and Crossref; results are in
the local evaluation artifact archive's `live-smoke-2027-01-02/`. Six runs were scored: verified
general planning (default+caps), verified general planning (smoke-config),
verified general planning minimal,
legacy general minimal, legacy academic minimal, and verified academic shared
profile minimal. Valid citations were measured (legacy academic 15/15,
verified academic 10/10, verified planned leap second 10/10); facet proxy and
source diversity were recorded. Every verified scored run exhausted its budget
before verification and ended `insufficient` with zero evaluated claims, so
the unsupported-claim gate remains unmeasured. Legacy token cost remains
untracked, and legacy ignores verified research budgets. Full 32-task
production-budget arms, independent claim/abstention judges, and rollout-gate
sign-off remain pending; `research.engine` stays `legacy` by default.

## Full canary matrix and independent judge (2027-01-02/03)

Implemented the blinded independent judge (`research/judge.py`) and wired it
into live runs. The judge uses the separate secondary endpoint (Titan
`deepseek-v4.1-flash`, reasoning disabled by default), is blinded to
engine/arm/verification metadata, and records abstention, usefulness,
semantic facet coverage, and load-bearing claim verdicts. Judge evidence is
loaded from owner-scoped run snapshots (multi-user mode) and uses
keyword-relevant sentence windows from long sources. Judge failures and run
timeouts are explicit; `not_supported_rate` counts unsupported + unverifiable
claims. `--run-timeout-s` bounds legacy runs that ignore the verified tracker.

The full bounded matrix ran all 32 golden tasks × `legacy`,
`verified-no-planning`, and `verified-planning` on `jetpack2` (96 scored rows,
0 orchestrator failures) with 4 workers and the bounded canary config. Results
are in the local evaluation artifact archive's `live-canary-2027-01-02/`. Production budgets were
piloted first and timed out at 30 minutes on the local endpoint, so the matrix
used 1 iteration / 2 subquestions / 3 researcher turns, 32 LLM / 48 tool calls,
300k tokens, 1200s, sequential per-run LLM requests, and academic 2-paper /
depth-1 caps.

Gate outcome: **NOT met.** Judge `not_supported_rate` was 52.60% legacy,
52.66% verified-no-planning, and 52.28% verified-planning (required ≤ 26.30%);
planning mean tokens rose from 27,603 to 108,548 (~3.93×) while coverage per
1k tokens fell from 0.0170 to 0.0048; verified reports had almost no top-level
citations (0/32 no-planning, 1/30 planning scored rows); planning had 9
budget-exhausted runs and 2 timeouts. Explicit abstention improved (16.67%
legacy → 10% planning / 12.90% no-planning). Academic verified shared profile
improved semantic facet coverage but worsened judge not-supported rate
(33.33% legacy → 53.66% verified). `research.engine` remains `legacy`.

Tavily returned plan-usage-limit errors and Firecrawl returned 429s mid-run;
phase A (40 rows) used the configured chain with fallback, and phase B (56
rows) resumed SearXNG-only with Firecrawl rescue disabled. This provider
regime change and the bounded evaluation budgets are recorded limitations;
production-budget consistent-provider confirmation and human judge
calibration remain pending.
