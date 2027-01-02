# Research Quality & Planning Upgrade — Implementation Plan

Status: **Implemented; offline verification complete; capped smoke and full
bounded 32-task canary matrix recorded (2027-01-02/03); rollout gates NOT met,
production-budget confirmation pending**
Progress/self-review: `docs/RESEARCH_UPGRADE_IMPLEMENTATION_LOG.md`. The rollout
default remains `research.engine: legacy` until live canary measurements satisfy
section M5 gates; verified mode is explicit opt-in for deep/academic.
Scope: research engine, retrieval, evidence, planning, evaluation
Non-goal for this plan: UI redesign, fine-tuning a model, or replacing the existing
asyncio/Pydantic architecture.

This plan is derived from the code review of the current implementation. The
ordering is intentional: **make the system's evidence trustworthy and its tools
safe before giving it more autonomy**. A planning stage is valuable, but it will
amplify both good and bad evidence if it is added first.

## 1. Desired outcome

After this work, a report should be able to answer these questions from its own
run record:

- Which research brief and scope produced this report?
- Why was each facet of the question chosen, and what was searched?
- Which source snapshot and exact quote supports this sentence?
- Which claims are supported, disputed, or still unverified?
- What did the run cost, and what was skipped because of budget or access?
- Was the report generated under the general, academic, applied, or mixed
  evidence policy? What does that policy require?

The system must also be able to say **"there is not enough evidence"** without
turning a fluent draft into a confident report.

## 2. Principles and constraints

1. **Preserve the existing architecture.** Keep raw `asyncio`, Pydantic state
   models, injected `LLMRouter`, the tool registry, and the existing CLI/REST
   entry points. Do not add a workflow framework.
2. **Evidence before prose.** Claims and evidence spans are produced before and
   independently of the final writer.
3. **Deterministic checks before LLM judgment.** URLs, source IDs, quote spans,
   arithmetic, and budgets are validated in code. An LLM verifier is used only
   where semantic judgment is unavoidable.
4. **Every new stage is bounded.** Planner, scouts, verifier, repair, and replan
   each have a model-call, tool-call, token, and wall-clock allowance.
5. **One pipeline, policy-driven profiles.** General, academic, applied, and
   mixed are evidence/source policies, not permanently separate engines. Keep
   the current mode names as compatibility entry points while migrating.
6. **Fail visibly.** A degraded/verification-failed run is a state, not an
   ordinary successful report. Legacy behavior can be selected only explicitly
   during rollout.
7. **Additive rollout.** New report fields are optional until the v2 engine is
   enabled. Checkpoints are versioned. Existing CLI flags and public result
   fields continue to work during migration.

**Terminology:** "verified" in this plan is an operational claim, not
ground truth. It means the statement was traced to a retrieved source snapshot,
the quoted span exists, and an independent semantic check judged that the
source supports the statement. It does not establish that the source itself is
correct, current, or trustworthy. User-facing labels should prefer
**source-supported** (or "machine-verified against cited source") and expose
the method and remaining uncertainty.

## 3. Target flow

```text
route / explicit mode
        |
        v
research profile policy
        |
        v
research brief  ->  bounded reconnaissance  ->  research plan
                                                    |
                                                    v
                                      parallel research workers
                                                    |
                                                    v
                                  claim + evidence ledger + quote validation
                                                    |
                                    critic reads coverage / contradictions
                                                    |
                                sufficient? ---- no ----> replan / more work
                                      |
                                     yes
                                      v
                                  final writer
                                      |
                                      v
                         post-write verification + limited repair
                                      |
                                      v
                         report + verification/coverage status
```

`quick` remains a one-search synthesis path and does not run reconnaissance. A
URL input can seed any profile. The deep and academic paths use the verified
loop first; the other paths inherit safety and source tracking at their own
level.

## 4. Work plan

### M0 — Evaluation harness and hermetic test baseline

**Goal:** establish a measurement system before changing research behavior.

Size: M

Tasks:

1. Make the test suite hermetic.
   - Add an autouse fixture that uses a temporary PDL root, temporary checkpoint
     directory, disabled network, and deterministic LLM/tool doubles.
   - Stop checkpoint tests from writing fixed run IDs into the real
     `./.cache/research_checkpoints` directory.
   - Fix tests that currently instantiate the default config and open the
     developer's real library or localhost endpoints.
2. Make quality checks real.
   - Run pytest with coverage enabled; remove the currently inert coverage gate
     from being merely a config value by ensuring CI/dev commands actually
     invoke `--cov` and enforce its threshold.
   - Enable ruff and a scoped mypy check for new research modules first. Do not
     block the entire migration on making the legacy codebase fully typed.
3. Add a golden research suite.
   - Start with 32 tasks: 8 general, 8 academic, 8 applied, 8 mixed.
   - Each task records the original query, intended profile, required facets,
     acceptable source classes, recency constraints, and known traps/red flags.
   - Store benchmark inputs and labels as versioned data, separate from the
     reports being judged.
4. Add a run-and-score harness.
   - Execute a task set against a temporary library/checkpoint directory.
   - Capture result, path, source list, cost, latency, and verification status.
   - Score deterministic checks in code; use an LLM judge only for rubric
     dimensions that need it.
   - Keep a small live smoke suite separate from the offline CI suite.
5. Record the baseline for the existing five routes.
   - At minimum: answer usefulness, facet coverage, citation validity, source
     diversity, latency, and cost.
   - Save the baseline summary and raw result identifiers so later changes can
     be compared honestly.
6. Add a run manifest before adding more phases. Record model per role, prompt
   template hashes, config hash, provider availability, source counts, token
   usage, tool calls, and wall-clock time. Never include raw secrets.

Deliverables:

- `tests/eval/` task definitions and fixtures.
- `scripts/eval_research.py` (or equivalent) for running/scoring a set.
- `docs/RESEARCH_EVALUATION.md` describing metrics and interpretation.
- A baseline report committed under a results directory with a timestamp.

Exit criteria:

- Unit tests do not require network access and do not mutate the workspace
  outside `tmp_path`.
- The golden suite runs end to end in a controlled environment.
- A baseline exists for every current research path.
- New scoring code can distinguish "not evaluated" from "passed"; missing
  evidence is not recorded as a zero.

---

### M1 — Trust boundaries and retrieval correctness

**Goal:** make the retrieval layer safe, explicit, and capable enough for a
planner to rely on it.

Size: L

#### 1. URL and browser policy

Add one shared URL policy and route every model-controlled fetch through it:

- `fetch_page`, URL classification/HEAD probing, direct PDF download, PDF
  archive fallback, and browser navigation.
- Allow only `http` and `https`.
- Reject credentials in URLs and non-standard ports unless explicitly
  configured as trusted endpoints.
- Resolve the destination and reject loopback, private, link-local, multicast,
  reserved, and IPv4-mapped/internal addresses. Revalidate every redirect hop.
- Allow configured internal services (for example SearXNG) only through a
  trusted configuration path, never because the model supplied their URL.
- Install an equivalent request interceptor for Playwright.
- Remove `browser_evaluate` from model-visible tools. If it is needed for an
  internal maintenance flow, expose it only to trusted code, not to the
  research loop.

Acceptance checks:

- Loopback, RFC1918, link-local, IPv6 loopback/ULA, DNS rebinding-style, and
  redirect-to-private cases are rejected in tests.
- A legitimate redirect chain to a public URL still works.
- Browser navigation cannot bypass the policy via a page-initiated request.

#### 2. Managed document access

The PDF tools must not accept arbitrary host paths from a model.

- Introduce a document reference (`document_id`) backed by the run source store
  or an allowed library/cache root.
- Sequence this in two steps: M1 may issue document references for the existing
  PDF cache/library roots; after M2's source store exists, source-store-issued
  IDs become the model-facing form. Do not make M1 depend on the full M2
  implementation.
- Keep `file_path` only for trusted internal callers, with canonical path
  resolution and an allowed-root check.
- Verify the `%PDF-` signature, enforce size/page limits, and cap
  `max_pages`.
- Ensure a download path is generated by the system, not trusted when returned
  in text to the model.

Acceptance checks:

- A random local PDF path is rejected before parsing.
- A symlink/path-traversal attempt cannot escape an allowed root.
- A model cannot set an unbounded `max_pages`.
- Direct URL PDF fetch still works when routed through the document store.

#### 3. Cache and retrieval semantics

Fix the current correctness traps:

- Never cache a zero-text PDF extraction as a successful result. Cache it
  separately with a short retryable failure TTL.
- Write downloaded PDFs to a temporary file, validate them, then atomically
  rename them.
- Key arXiv downloads by the actual resolved version. A versionless request
  should resolve to "latest" and record that resolved version.
- Add a cache bypass / refresh option and a sensible freshness policy for
  volatile news pages. Default TTL must not silently turn very recent events
  into week-old evidence.
- Treat zero usable results as a soft failure in the web-search fallback chain.
- Pass supported filters through each backend; when a backend cannot honor a
  requested filter, report that fact in the tool result instead of dropping it.
- Expose partial failures across query variants rather than reporting only
  "no results".
- Apply a final result cap after merging all backends and query variants.
- Use reciprocal-rank fusion or a calibrated per-backend score. Do not compare
  a raw Tavily score directly with a hard-coded SearXNG confidence.
- Make source diversity counts aware of `www`, subdomains, ports, tracking
  parameters, and canonical URLs.

Acceptance checks:

- A transient PDF extraction failure is retried on the next call.
- `latest` and a specific arXiv version cannot alias to the wrong cached file.
- An empty Tavily result still reaches the next backend when appropriate.
- Requested date/domain filters are either honored or explicitly reported as
  unsupported.
- One domain cannot exceed the configured diversity cap through trivial URL
  variants.

#### 4. Attempt-safe budgets and cancellation

- Count paid-provider attempts, not just successful logical queries. Retries
  consume quota. `blog_search` and rescue paths share the same provider quota.
- Give each tool call one deadline covering semaphore wait, retries, and nested
  calls. Cancellation must not leave a worker, subprocess, or browser startup
  running after the caller has returned.
- Apply the same guard to scoped tools (`refine` and any newly added planner
  tools).
- Malformed tool arguments must return a tool error; never call a tool with
  `{}` as a fallback.

Exit criteria:

- Safety tests above pass.
- Retrieval results state success, empty, partially failed, or unsupported
  filters explicitly.
- No configured paid-call or per-call time allowance can be exceeded by retry
  or queueing behavior in tests.
- A fresh baseline run shows no regression in answer success after the policy
  changes.

---

### M2 — Run state, source snapshots, evidence ledger, and verification

**Goal:** make every accepted claim inspectable and give the critic something
real to critique.

Size: L (the core investment)

#### 1. Add run-scoped source snapshots

Extend `ToolResult` and the retrieval pipeline so every successful retrieval
creates a durable source record:

- `source_id`, tool name/backend, requested URL, final URL, retrieval time.
- Content type, status, raw bytes or raw HTML artifact, normalized/extracted
  text, page/section mapping where available.
- Content hash and a reference to the immutable snapshot.
- Access status: available, blocked, empty, unsupported, or failed.

Keep large content in a run-scoped store, not in the checkpoint or prompt. The
checkpoint holds the metadata and identifiers. This store must work even when
the personal library is disabled, and it must be owner/run scoped.

Add an optional `source_id` to `Citation`; merge duplicate citations by
canonical identifier (DOI, arXiv ID, canonical URL) without discarding richer
metadata. Never infer a citation solely because a URL appears in prose.

Apply the same source-ID allowlist to every synthesis path, not only the new
verified loop: `quick`, `applied`, and URL analysis citations should also be
resolved from retrieved source records. Legacy behavior can remain behind the
rollout flag during migration, but it must not be presented as v2-verified.

#### 2. Model the evidence contract

Add Pydantic models (names are proposals; fields are the important part):

- `ResearchBrief`: original query, intent, profile, scope, time window,
  jurisdiction, must-cover facets, exclusions, audience, evidence standard, and
  deliverable.
- `ResearchFacet`: id, question, priority, lane, acceptance criteria, expected
  evidence, dependencies, status.
- `ReconReport`: terminology, entities, candidate sources, competing positions,
  feasibility/ambiguity notes. It must not contain conclusions.
- `SourceRecord` / `SourceSnapshot`: provenance and immutable content
  references.
- `EvidenceSpan`: source ID, exact quote, offsets/page/section, extraction
  method, and validation result.
- `Claim`: normalized assertion, scope/date/units, facet ID, importance, and
  status.
- `ClaimEvidence`: claim ID, evidence ID, support/contradict/unclear relation,
  and independent-source count.
- `VerificationRecord`: supported / partially supported / unsupported /
  contradicted / insufficient, evidence IDs, verifier model/prompt version, and
  an explanation.
- `CoverageReport`: facet → verified claims → open gaps → contradictions.
- `RunBudget` and `RunManifest`.

Keep `ResearchPlan.sub_questions` as the execution work list for compatibility;
facets are the question coverage model. Each work item references a facet and
a profile lane instead of only a `tool_hint`.

#### 3. Extract evidence from selected sources before synthesis

Replace the current post-loop extraction-from-drafts with a source-backed
evidence path. Freeze every retrieved source snapshot at retrieval time, but do
not run an LLM extraction on every search hit or fetched page: extraction is
for candidate sources a worker actually proposes to use, or for sources selected
by the researcher. This prevents evidence extraction from multiplying cost over
pages that were never going to matter.

1. Freeze a retrieved source's content in the source store.
2. A structured extraction call returns claims and **exact quotes** plus
   source ID and page/section.
3. Code verifies that each accepted quote exists in the source snapshot and
   that the source ID belongs to this run. A mismatch is recorded as
   unverified, not silently accepted.
4. Merge/deduplicate claims across workers. Keep the source-of-record and all
   supporting/disputing evidence IDs.
5. Only verified evidence spans are visible to the writer as factual support.

LLM-extracted claims remain fallible. The difference is that they now have a
deterministic validation boundary and a stable link to the original material.

#### 4. Make criticism evidence-aware

- Run evidence extraction and a preliminary claim-support check **before** the
  critic reviews the round.
- Give the critic the coverage matrix: facet, claims, verification verdicts,
  independent source count, unresolved contradictions, recency, and remaining
  budget.
- Critic output becomes structured plan changes: accept/reject claims, request
  evidence for a claim, add a facet, change a source lane, or declare coverage
  complete. Do not accept arbitrary unprioritized gap text.
- On a critic failure, return `unknown` plus a retryable error, not
  `sufficient=True`.
- A "sufficient" result requires coverage evidence, not merely that a draft
  exists.

#### 5. Add post-write verification and a bounded repair pass

After the writer produces a draft:

1. Segment or annotate the report into claim-bearing statements.
2. Resolve each citation marker/link to a source ID from the ledger. The writer
   should reference claim/evidence IDs; the renderer should produce the final
   URLs. A writer must not be able to invent a bibliography URL.
3. Verify the final statement against its cited evidence, including numbers,
   units, dates, and scope. Uncited factual statements also get checked.
4. If a load-bearing claim fails, run at most one evidence-seeking/repair round.
   If it still fails, remove/downgrade it or label it explicitly. Record the
   result; do not leave a fluent unsupported sentence looking verified.
5. Preserve contradictions as claim-level evidence on both sides. The writer
   must present both positions or disclose the conflict under limitations.

Reserve the post-write verification and repair allowance when the run budget is
created. It must not consume the last unspent research round by accident, and
the repair round has the same concurrency and attempt limits as any other
delegated work.

Add report-level fields such as `verification_status`, verified/unsupported
counts, unresolved contradictions, and coverage gaps. Existing callers that do
not inspect these fields keep working.

#### 6. Repair the existing loop and checkpoint invariants

This is part of the same milestone because the ledger's durability depends on
it:

- Save a checkpoint after each completed researcher batch and after paper
  analysis, not only after the critic.
- Persist the *next* iteration index and retry counters. A resumed run must not
  exceed `max_iterations` or give failed sub-questions unlimited retries.
- Resolve pending refinements before stopping. If the budget is exhausted, mark
  them uncompleted and return partial coverage instead of discarding them and
  reporting a complete run.
- Do not ask the critic for new gaps on the final allowed iteration unless
  there is a defined final-round reserve.
- Bound total sub-questions (including critic additions) and cap concurrent
  researchers through the configurable gate described below.
- Make checkpoint storage owner/run scoped; validate `run_id`; do not
  query-text auto-resume across users or across unrelated routes.
- Do not gate checkpointing on whether the personal library is available.
- `iterations` should count completed rounds, not be inferred from an index that
  happens to remain set.

#### 7. Configurable subagent and LLM-request concurrency

The system must not assume it can use unbounded model capacity. Add two explicit
limits with different jobs:

- **`research.max_parallel_subagents`** (per run, recommended default `2`):
  the maximum number of concurrently executing delegated research roles such as
  scouts, researchers, and verifier/extractor workers. Replace the current
  unbounded `gather` fan-out with a bounded worker pool or shared semaphore. A
  value of `1` means fully sequential delegated research.
- **`llm.max_concurrent_requests`** (process-wide, recommended default `2`):
  the maximum number of in-flight LLM requests across all roles and runs in the
  process. This includes planner, critic, writer, classifier, relevance scoring,
  context summaries, paper analysis, verifiers, and post-processing. Enforce it
  at the common LLM client boundary so no stage, retry path, or fallback can
  bypass it.

Existing `academic.concurrency` and `agent.deep_analysis_concurrency` remain
useful stage caps but cannot exceed the global LLM gate.
`agent.max_concurrent_tools` is I/O concurrency, not an LLM model budget, and
must not be presented as one. Effective concurrency is always the minimum of
the applicable stage cap, the subagent cap, and the global request cap.

Queueing time counts against the run budget. A request waiting for a permit
must not receive a fresh per-call timeout after the wait. Cancellation removes
queued work and cancels in-flight requests. A logical LLM call holds one permit
through its retry/fallback sequence, so the cap describes actual simultaneous
work, not merely successful first attempts.

The process-wide limit is per process. If several worker processes or service
instances share one LLM endpoint, their combined capacity is instances times the
configured value unless a shared gateway or queue enforces a lower limit. The
deployment documentation must state this.

Implementation boundary: this must be an application-owned gate, not a bare
module-global `asyncio.Semaphore` that is accidentally shared across event
loops. Construct it for the application/runtime and inject it into every client
path. Audit and route all LLM construction through it, including `LLMRouter`,
legacy `LLMClient`, library merge/attach flows, and background jobs; a second
client type that bypasses the gate invalidates the limit.

Budget accounting must be atomic. Parallel stages reserve their allowance
before dispatch and cannot spend against the same remaining budget without a
locked reservation. Token counts should use provider-reported usage where
available and a clearly labelled estimate otherwise. Queueing and retry time
count toward the run deadline. This prevents two workers from independently
"checking the remaining budget" and both consuming it.

Exit criteria:

- A fabricated URL cannot become a bibliography entry in v2 mode.
- An unretrieved or non-matching quote is marked unverified and never becomes
  writer-visible factual support.
- A report can surface a supported, contradicted, and insufficient claim with
  different statuses.
- A verifier/evidence-call failure is visible and does not look like a
  successful verification.
- A checkpoint resume after a completed researcher batch does not repeat that
  batch and cannot exceed the iteration cap.
- No run exceeds its configured call or time budget in the test suite.
- Neither the configured subagent limit nor the process-wide LLM-request limit
  is exceeded, including while summary, paper-analysis, classifier, and
  post-processing calls are running.
- The concurrency gate covers every LLM client path, and parallel work cannot
  oversubscribe the shared budget through race-prone remaining-budget checks.

---

### M3 — Research profiles and the bounded Planning & Recon stage

**Goal:** improve coverage and source selection without turning the system into
an unbounded autonomous planner.

Size: L

#### 1. Introduce explicit research profiles

Make profile policy a first-class object consumed by planner, researchers,
critic, verifier, and writer.

- `general`: general web/news, authoritative and primary sources, expert
  analysis, community sources as leads rather than core evidence.
- `academic`: peer-reviewed papers and reviews, independent replication, and
  authoritative non-scholarly context. Requires scholarly metadata and a
  methods/limitations standard.
- `applied`: official documentation, repositories, release notes, benchmarks,
  and practitioner implementation reports.
- `mixed`: weighted allocation across multiple lanes.
- `auto` is resolved by the classifier, but the resolved profile and reason are
  recorded.

Initial source-lane weights are defaults, not immutable rules. A starting point
for review is:

| Profile | Core evidence | Independent/secondary | Context/leads |
|---|---:|---:|---:|
| General | 45% authoritative/primary | 25% independent analysis | 30% reporting/data/community |
| Academic | 60% scholarly/reviews | 25% independent replication/review | 15% authoritative context |
| Applied | 55% official docs/repos/releases | 25% practitioner evidence | 20% papers/benchmarks |

Reserve roughly 10–20% of the budget for explicitly disconfirming or
alternative-viewpoint searches. The planner may deviate from a default only
with a recorded rationale. Count **independent sources**, not URLs; a
well-sourced academic conclusion is not one supported by ten copies of the same
press release.

Define the quota denominator explicitly before implementation. These
percentages apply to **planned evidence effort**—retrieval and analysis budget
allocated across lanes—not to the number of final bibliography entries. They
must not create an incentive to pad citations or to spend equal time on weak
and strong sources. If the planner cannot meet a lane quota for a justified
reason, record the shortfall rather than fabricating coverage.

Keep the current mode names as aliases for now:

- `deep` → deep effort + general profile
- `academic` → deep effort + academic profile
- `applied` → applied profile
- `quick` and `url_source` keep their current entry behavior
- add an explicit profile override (`--profile`, API field) and a `mixed`
  option

Migrate `academic` to the shared verified loop after M4 proves parity. Until
then the old academic implementation remains available behind the rollout flag.
The alias resolves the **evidence profile**; the rollout flag selects the
**engine**. Thus `academic` can resolve to the academic profile while still
running the legacy engine during the migration period. Do not let those two
choices silently disagree in the same report.

#### 2. Produce a research brief

Add a low-cost `brief` call before planning for deep/academic runs. It should
derive:

- research question and intent (explain, compare, evaluate, decide, review,
  implement);
- audience and deliverable;
- time/geographic/jurisdictional scope;
- must-cover facets and explicit exclusions;
- required evidence standard and source lanes;
- what would make the answer insufficient.

The original query must remain verbatim in the brief; the planner may not
silently replace the user's question with a more convenient one.

#### 3. Add bounded reconnaissance

Add a `scout` node (or a planner mode with read-only search tools) that does
preliminary work before the full investigation:

- find terminology/synonyms, key entities, standards, and canonical sources;
- for academic work, query bibliographic metadata for recent reviews, seminal
  papers, and the right terminology;
- for applied work, identify official docs/repos and version constraints;
- identify competing positions and likely availability/access constraints.

Do not let scouts write final findings or analyze full PDFs. Start with a cap
like: 4–8 search queries per run, 2–4 metadata/landing-page retrievals, and no
more than ~10% of the run budget. Recon must stop on budget exhaustion and
return partial results. It should run only when the planning gate is enabled
(deep/academic; not simple quick lookups).

#### 4. Upgrade the planner output

Replace the flat "sub-questions + tool hint" plan with:

- facets and their priorities/dependencies;
- one or more lanes per facet and source-type quotas;
- 2–4 candidate research questions per facet, if useful;
- hypotheses to confirm or falsify;
- explicit disconfirming queries;
- acceptance criteria and minimum independent-source counts;
- expected cost per facet and a total budget allocation;
- stop conditions and replan triggers;
- a "must not claim" list for known ambiguity or missing data.

A deterministic plan validator rejects plans with missing must-cover facets,
over-budget allocations, impossible source mixes, duplicate/untestable work, or
questions that merely restate the query. Planner failure falls back to the
original user query, but the fallback and missing strategy are recorded.

#### 5. Replace gap-appending with versioned replanning

- The critic evaluates the coverage matrix against the brief and plan.
- It emits a structured `PlanPatch` or requests a `replan`: add a facet, revise
  a research question, change a source lane, or request counter-evidence.
- Each plan version records what changed and why.
- Replanning consumes the same global budget as initial research. No new
  sub-question bypasses the caps.
- Stop when all required facets are covered with sufficient verified support,
  or when the budget/stop rule is reached. A budget stop is a partial result,
  not an unqualified success.

Exit criteria:

- At least two planning strategies can be compared: current planner vs
  brief/recon/plan/replan.
- The planner/scout stage can be turned off independently.
- No quick lookup pays for reconnaissance by default.
- A plan that exceeds its budget or misses required facets is rejected before
  research fan-out.
- On the golden set, the v2 planner improves verified facet coverage per dollar;
  it does not merely produce longer plans or more sources.

---

### M4 — Academic discovery and scholarly evidence profile

**Goal:** make "academic" a defensible literature-research mode, not just a
recursive crawl over arXiv PDFs.

Size: L

#### 1. Add a scholarly metadata provider layer

Add a provider abstraction with a common normalized record. Recommended first
implementations:

- OpenAlex for broad scholarly metadata, citation links, and topics.
- Crossref for DOI metadata and retraction/correction-related metadata.
- Semantic Scholar as an optional enrichment/ranking source where available.
- Existing arXiv and Scholar tools remain discovery backends; do not remove
  them.

Each provider should support what it can actually do:

- search with limit/offset/cursor;
- date range and sort (relevance, date, citations where available);
- fetch by DOI/arXiv ID/OpenAlex/Semantic Scholar ID;
- return authors, year, venue, abstract, references, cited-by, publication
  type, retraction/correction flags, and canonical IDs;
- report unsupported filters instead of silently approximating them.

Use a `ScholarlyWork` model and canonical deduplication order:
DOI → arXiv ID → OpenAlex/Semantic Scholar ID → canonical URL. Merge metadata,
do not let a short record replace a rich one.

#### 2. Add real discovery controls

- Pagination/cursors with `has_more` and a per-query cap.
- Explicit date windows; do not strip "recent"/"latest" and then use
  relevance-only arXiv search.
- Venue/publication-type filters where supported.
- Seed selection that mixes relevance, recency, citation impact, and reviews.
- A small, recorded set of search queries and inclusion/exclusion criteria.
- For systematic-review-style work, record counts by stage and exclusions; do
  not claim PRISMA compliance unless the full protocol is actually followed.

#### 3. Replace unverified reference mining

- Treat LLM-extracted reference candidates as suggestions only.
- Resolve candidates against a metadata provider or a parser operating on the
  actual PDF reference section.
- Add nodes/edges only after successful resolution; unresolved/failed nodes get
  an explicit status and are excluded from the final citation graph/bibliography.
- Add forward citation chasing as well as backward reference chasing.
- Preserve edge provenance (`metadata`, `pdf_reference`, `llm_candidate`) and a
  confidence; never collapse them into an unqualified edge.
- Flag retracted/corrected work and record the flag in the analysis and report.

#### 4. Strengthen paper analysis

Extend `PaperAnalysis` and its prompts to capture what the academic profile
needs:

- study design / population / sample size / intervention or exposure;
- outcome measures, effect sizes, uncertainty, and statistical significance
  where reported;
- limitations, conflicts of interest, funding, and retraction/correction status;
- venue and publication type;
- both cited findings and the paper's own claims, with page/section evidence;
- explicit distinction between what the paper reports and what a secondary
  source says about it.

The current PDF/vision pipeline remains the full-text engine. The structured
metadata and reference graph should be independently verifiable even if an LLM
analysis is imperfect.

#### 5. Migrate academic route to the shared profile engine

After provider and verifier parity:

- Run the academic profile through the same brief/recon/plan/verify loop, with
  academic source policy and output features (citation graph, BibTeX, methods
  table).
- Retain the current academic path behind a flag during a canary period.
- Remove the duplicate crawler only after year-filter, pagination, reference
  verification, and citation-graph regression tests pass.

Exit criteria:

- A broad query can retrieve beyond the first 10–15 results.
- A 2010–2015 year filter cannot return last-year-only results.
- Every final graph edge is either verified against metadata/reference text or
  explicitly labeled unverified.
- A retracted paper cannot silently appear as normal supporting evidence.
- The academic profile produces a reproducible search protocol and coverage
  report, not merely a longer paper list.

---

### M5 — Rollout, controls, and documentation

**Goal:** land the migration safely and leave one understandable system.

Size: M

Tasks:

1. Add feature flags:
   - `legacy` (current behavior, with safety fixes where possible);
   - `verified` (M1–M4 pipeline, initially deep then academic).
2. Run staged comparisons:
   - baseline vs verified loop without planning;
   - verified loop without planning vs with planning/recon;
   - academic legacy vs academic shared profile.
3. Enforce provisional gates (tune after baseline):
   - citation targets resolve to retrieved sources, not merely to a URL string;
   - no fabricated bibliography entries in v2;
   - unsupported load-bearing claim rate reduced by at least half relative to
     baseline, with no increase in abstention on covered queries;
   - planning improves verified facet coverage per dollar and stays within the
     configured overhead;
   - security and budget tests pass.
4. Document the new config, CLI/API fields, report fields, and verification
   semantics.
5. Update `docs/AGENTS.md` so future contributors know:
   - never synthesize a `Citation` from prose;
   - evidence quotes must come from snapshots and be validated;
   - all URL/file access goes through the policy layer;
   - planner/observer stages must be budgeted;
   - profile policy is not just a label.
6. Remove legacy paths and flags only after the canary results meet the gates.

## 5. Proposed data/config changes

Names may change during implementation; these are the reviewable shapes.

### State/report additions

- `ResearchBrief`, `ResearchFacet`, `ResearchPlan` (versioned), `PlanPatch`.
- `SourceRecord`, `EvidenceSpan`, `Claim`, `ClaimEvidence`, `VerificationRecord`,
  `CoverageReport`.
- `RunBudget`, `BudgetUsage`, `RunManifest`.
- optional `source_id` and canonical identifiers on `Citation`.
- `Report.verification_status`, verification counts, coverage gaps, and run
  manifest reference. Existing fields remain populated for compatibility.

### Research config

Add a `research:` section with explicit defaults:

- profile (`auto|general|academic|applied|mixed`);
- concurrency (`max_parallel_subagents`);
- planning enabled and reconnaissance caps;
- evidence verification enabled and strictness per profile;
- run budget (LLM calls, tool calls, paid attempts, tokens, wall-clock, papers);
- per-profile source-lane weights and minimum independent-source counts;
- scholarly provider settings and timeouts.

Also add `llm.max_concurrent_requests`. The proposed shape is:

```yaml
llm:
  max_concurrent_requests: 2       # process-wide, all roles

research:
  max_parallel_subagents: 2        # per run, delegated research roles
```

These are conservative defaults for a single constrained endpoint. Set both to
`1` for strictly sequential operation, or raise them to the measured capacity
of the serving deployment.

No API key belongs in a report, checkpoint, prompt, or manifest. A config
snapshot stored with a run must be redacted.

### Checkpoints

- Bump schema version.
- Persist source IDs, claim/evidence metadata, budgets, next-iteration index,
  retry counters, and plan version.
- Validate `run_id` and path containment; scope by user/principal when
  multi-user.
- Keep old checkpoints readable where possible; otherwise reject them with a
  clear message and do not silently reinterpret them as v2 state.

## 6. Test and evaluation matrix

| Area | Required evidence |
|---|---|
| URL/file safety | private/link-local/redirect/traversal tests; browser request interception |
| Quote integrity | exact match, whitespace-normalized match, wrong page, missing source, altered number |
| Citation integrity | fabricated URL rejected; unknown inline link removed/flagged; canonical duplicate merged |
| Verification | supported, contradicted, unsupported, insufficient, contradictory sources |
| Planning | missing facets/over-budget/duplicate plan rejected; replan respects budget |
| Academic | pagination past 15 results; exact date window; old-style arXiv IDs; retracted work |
| Budgets | retries and concurrency cannot exceed attempts/time; cancellation cleanup |
| Concurrency | subagent and process-wide request caps hold across all roles, including summaries and post-processing |
| Durability | resume after researcher batch; no repeated round; owner-scoped checkpoint |
| Quality metrics | baseline and v2 scored on the same labeled tasks; cost/latency included |

The evaluation should report both **precision** (how much cited material is
supported) and **coverage** (how much of the brief is answered), plus
abstention and cost. A more conservative report that refuses unsupported claims
can be an improvement, not a regression.

## 7. Suggested PR sequence

Keep changes reviewable and independently testable:

1. `test: make research tests hermetic; add eval harness and baseline`
2. `fix: URL policy and download/browser safety`
3. `fix: managed document access and PDF limits`
4. `fix: cache semantics, search fallback, filters, ranking, attempt quotas`
5. `feat: run source store and source IDs`
6. `feat: evidence ledger models and quote validation`
7. `feat: evidence-aware critic and post-writer verifier`
8. `fix: checkpoint/loop budget invariants`
9. `feat: research profiles and research brief`
10. `feat: bounded reconnaissance and plan validation`
11. `feat: versioned replan and coverage matrix`
12. `feat: scholarly provider layer and metadata-backed citation graph`
13. `feat: academic profile migration and analysis schema`
14. `chore: rollout gates, docs, remove legacy flags`

Each PR should state which milestone and exit criterion it advances. Avoid
combining the profile refactor with a provider change unless the PR is still
small enough to evaluate independently.

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Planner adds cost without quality gain | Compare against current planner; budget reconnaissance; measure coverage per dollar |
| Planning anchors on early sources | Brief keeps original query; scouts do not write findings; planner may request counter-evidence |
| More LLM judgments create false confidence | Deterministic quote/source checks first; independent verifier; report verification status and failures |
| Strict verification drops useful claims | Partial/insufficient statuses, one bounded repair round, profile-specific thresholds |
| Academic providers have keys, rate limits, and inconsistent fields | Provider abstraction, cache, explicit unsupported fields, fallback to existing tools |
| Migration breaks CLI/REST users | Additive fields, compatibility routes, feature flags, no v2-only fields required by existing clients |
| Checkpoint schema/data growth | Store source blobs outside checkpoints; metadata only in state; version and prune by run |
| Tests remain mock-only | Golden/recorded suite plus deterministic quote checks and a small live smoke suite |

## 9. Accepted decisions

The product owner accepted the plan's recommendations on 2026-12-31. No
blocking choices remain before implementation starts.

1. **Profile scope:** General, academic, applied, and mixed are evidence
   policies on one shared pipeline. Existing mode names remain compatibility
   aliases.
2. **Planning scope and budget:** A bounded Planning & Recon stage runs for
   deep and academic research by default, with a ~10% reconnaissance budget and
   an off switch. Quick lookups do not pay for it. It is a bounded planner/scout
   stage, not an open-ended autonomous agent.
3. **Academic providers:** Start with OpenAlex + Crossref metadata while
   keeping arXiv and the existing Scholar tools as discovery backends.
4. **Strictness:** After one repair attempt, remove or downgrade an unsupported
   load-bearing claim and mark the report `partially_verified`, unless the
   caller explicitly asks for an unverified draft.
5. **Verification visibility:** Expose verification status, unsupported
   claims, contradictions, and coverage gaps through report fields and the
   CLI/API. A dedicated UI is outside this plan.
6. **Rollout:** Feature-flag the verified engine. Keep legacy available for
   comparison but never silently mix legacy and v2 behavior within a report.

## 10. External references used in the design

- Deep research stages and planning: [Deep Research: A Survey of Autonomous
  Research Agents](https://arxiv.org/abs/2508.12752)
- Perspective-guided pre-writing: [STORM](https://arxiv.org/abs/2402.14207)
- Statement-level citation/evidence auditing: [DeepTRACE](https://arxiv.org/abs/2509.04499)
- Report-wide claim verification: [DEER](https://arxiv.org/abs/2512.17776)
- Scholarly metadata/citation-link retrieval: [Crossref REST API](https://www.crossref.org/documentation/retrieve-metadata/rest-api/)
