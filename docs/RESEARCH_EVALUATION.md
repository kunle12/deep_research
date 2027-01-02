# Research Evaluation Harness

Status: implemented; a capped live smoke on `jetpack2` is recorded (2027-01-02),
while the full production-budget canary gate matrix remains pending.

## Task set

`tests/eval/golden_tasks.json` is a versioned set of 32 labeled tasks (8 each
for `general`, `academic`, `applied`, and `mixed`). Labels describe the query,
required facets, acceptable source classes, recency constraints, traps, and
claims that should not be asserted without evidence. They are benchmark inputs,
not expected reports.

## Running

Offline scoring (default, no network):

```bash
.venv/bin/python scripts/eval_research.py \
  --tasks tests/eval/golden_tasks.json \
  --results path/to/recorded_results.json \
  --output path/to/scores.json
```

With no recorded results, every dimension is `not_evaluated`; missing evidence
is never encoded as zero.

Live smoke/evaluation (network and an LLM endpoint required):

```bash
.venv/bin/python scripts/eval_research.py --live --config config.yaml --limit 5 \
  --output docs/eval_results/live-smoke.json
```

Live mode runs `run_research(..., persist=False, profile=<task profile>,
engine="verified")` against temporary library, checkpoint, page-cache, and
source-store directories. It records the result or an explicit run error; a
recorded live exception is scored as `failed`, never silently `not_evaluated`.

For canary arms, select tasks explicitly and override only the arm knobs:

```bash
# legacy baseline on one academic task, pinned to the legacy academic route
.venv/bin/python scripts/eval_research.py --live --config config.yaml \
  --engine legacy --route academic --arm legacy-academic \
  --task-id academic-short-sleep-exam-design \
  --max-llm-calls 24 --max-tool-calls 40 --max-tokens 160000 --wall-clock-s 900 \
  --save-results path/to/raw.json --output path/to/scores.json

# verified shared profile, planning/recon enabled (the config default)
.venv/bin/python scripts/eval_research.py --live --config config.yaml \
  --engine verified --route academic --arm verified-academic-planning \
  --task-id academic-short-sleep-exam-design \
  --max-llm-calls 24 --max-tool-calls 40 --max-tokens 160000 --wall-clock-s 900 \
  --save-results path/to/raw.json --output path/to/scores.json
```

`--planning` / `--no-planning` and `--recon` / `--no-recon` override those
config switches for the run. `--route deep|academic` pins the route to avoid
classifier drift between arms. `--task-id` is repeatable and preserves task-file
order; `--limit` then caps the selection. `--save-results` stores raw rows
reusable with `--results`. Live outputs record the arm label and run spec.

## Metrics and interpretation

- **citation_validity**: every report citation must resolve to a captured
  available `SourceRecord` by source ID or canonical URL. Blocked/failed records
  and a URL merely present in prose are not provenance. Missing provenance is
  `not_evaluated`, not a pass.
- **facet_coverage**: deterministic keyword proxy against labeled facets. This
  is a coarse regression signal; semantic coverage still needs a calibrated
  judge. A missing result is `not_evaluated`.
- **unsupported_claim_rate**: unsupported / evaluated claims from the
  verification records. Legacy reports (`verification_status="not_applied"`) are
  `not_evaluated`. Threshold 10% is provisional.
- **source_diversity**: distinct registrable domains among available captured sources.
- **answer_usefulness**: `not_evaluated` until a calibrated LLM/human rubric
  judge is supplied; the offline harness does not pretend to measure it.
- **latency_s / token_cost**: from the run manifest's usage counters.

Task status is `failed` if any metric failed, `not_evaluated` if every metric is
not evaluated, `partial` when evaluated metrics passed but some dimensions were
not evaluated, and `passed` only when every dimension passed. `partial` is
counted separately in `summary.status_counts`; it is not a failure. Because
`answer_usefulness` is deliberately not measured offline, a successful
deterministic score is normally `partial`.

Citation validity, facet keyword coverage, verifier unsupported rate (verified
runs only), source diversity, latency, and token usage are reported separately.
Independent claim precision, abstention, semantic facet coverage, and answer
usefulness require an additional calibrated judge or human audit. A conservative
report that removes unsupported claims can be an improvement even if its
keyword coverage is slightly lower.

## Baseline and canary policy

The committed baseline in `docs/eval_results/` records `not_evaluated` for live
dimensions because it was created before any live run. It is a measurement
fixture, not a claim that the legacy routes scored zero or passed. Before
changing the default engine, record the same task set against
legacy and verified routes, including the planning-off and planning-on arms, and
apply the rollout gates in the plan. The current config default remains
`research.engine: legacy`; verified mode is explicit opt-in until those numbers
exist.

A capped live smoke run on `jetpack2` (2027-01-02) is recorded in
`docs/eval_results/live-smoke-2027-01-02/SUMMARY.md` with raw rows and scores.
It validates the live harness and records real legacy/verified outcomes on two
quick tasks, but it is **not** the full canary gate matrix: the verified arms
exhausted tight smoke budgets before verification, legacy lacks token tracking
and research-budget enforcement, and no independent judge was run. The default
engine remains `legacy`.
