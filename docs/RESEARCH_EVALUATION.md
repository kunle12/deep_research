# Research Evaluation Harness

Status: implemented; a capped live smoke and a full bounded 32-task × 3-arm
canary matrix with blinded judging are recorded (2027-01-02/03). The bounded
matrix did not meet the rollout gates; production-budget confirmation and
human judge calibration remain pending.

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
  --output path/to/live-smoke.json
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
reusable with `--results`. Live outputs record the arm label, run spec, judge
spec, per-task judgment, and judge summary. `--run-timeout-s` wraps each live
run in a hard wall-clock cap and records an explicit `TimeoutError` row when it
fires; this bounds legacy runs that do not use the verified research-budget
tracker.

## Independent judge

`--judge` runs a blinded judge immediately after each live report, while the
run's temporary source snapshots still exist. The judge uses the configured
`llm.secondary` endpoint by default (`--judge-base-url`/`--judge-model` override
it), so judging is independent from the primary generation endpoint. The judge
prompt receives only the task query/labels, final report markdown, citations,
and excerpts from cited (then other available) source snapshots. It does not
receive engine name, arm label, verification status, or internal verifier
explanations.

The compact structured judgment records:

- `abstention`: `answered`, `partial`, or `abstained` (explicit refusal/no
  usable answer);
- `answer_usefulness.score`: 0–4 rubric score;
- semantic facet status (`covered`=1, `partial`=0.5, `missing`=0) aligned to
  the task's required facets;
- up to 8 load-bearing claims with `supported` / `unsupported` /
  `unverifiable` verdicts.

`judge_summary` aggregates valid judgments and explicit judge errors:
`abstained_rate`, `answered_rate`, `usefulness_mean`,
`semantic_facet_coverage_mean`, `supported_rate`, `unsupported_rate`,
`not_supported_rate` (unsupported + unverifiable), and
`mean_task_not_supported_rate`. Judge failures are recorded as errors and are
never silently treated as passes.

The judge is an independent **LLM** evaluator, not a human-calibrated gold
standard. Gate sign-off still requires human spot-checking/adjudication of a
sample and reporting agreement; `unverifiable` claims are counted in
`not_supported_rate` rather than hidden.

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
- **answer_usefulness**: deterministic offline scoring leaves it `not_evaluated`;
  live `--judge` adds a separate blinded `usefulness_mean` (0–4 rubric).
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

The local baseline fixture (`baseline-2026-12-31.json`, kept outside the
repository) records `not_evaluated` for live dimensions because it was created
before any live run. It is a measurement
fixture, not a claim that the legacy routes scored zero or passed. Before
changing the default engine, record the same task set against
legacy and verified routes, including the planning-off and planning-on arms, and
apply the rollout gates in the plan. The current config default remains
`research.engine: legacy`; verified mode is explicit opt-in until those numbers
exist.

A capped live smoke run on `jetpack2` (2027-01-02) is recorded in the local
evaluation artifact archive (`live-smoke-2027-01-02/`, outside the repository)
with raw rows and scores.
It validates the live harness and records real legacy/verified outcomes on two
quick tasks, but it is **not** the full canary gate matrix: the verified arms
exhausted tight smoke budgets before verification, legacy lacks token tracking
and research-budget enforcement, and no independent judge was run. The default
engine remains `legacy`.

A full bounded canary matrix is recorded in the local evaluation artifact
archive (`live-canary-2027-01-02/`, outside the repository; raw results, scores,
logs, `gate_report.json`, and provider-regime metadata). It ran all 32 tasks ×
legacy / verified-no-planning / verified-planning arms with the blinded judge.
**The rollout gates were not met:** judge `not_supported_rate` was 52.60% legacy,
52.66% verified-no-planning, and 52.28% verified-planning (required ≤ 26.30%);
planning raised mean tokens from 27,603 to 108,548 (~3.9×) while coverage per
1k tokens fell from 0.0170 to 0.0048; verified reports had almost no top-level
citations; planning had 9 budget-exhausted runs and 2 timeouts. Only explicit
abstention improved. The matrix used a documented bounded config after
production budgets timed out on the local model, and phase A paid-provider
exhaustion forced phase B to SearXNG-only. The default engine remains `legacy`.
