#!/usr/bin/env python3
"""Run/score the golden research suite.

Offline mode (default) scores recorded results and marks absent runs as
``not_evaluated``. ``--live`` actually executes tasks through run_research with
a temporary library/checkpoint/source-store configuration; that mode is a small
smoke/evaluation path, not part of the offline unit suite.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deep_research.config import AgentTopConfig  # noqa: E402
from deep_research.research.evaluation import score_result, summarize_scores  # noqa: E402
from deep_research.research.judge import (  # noqa: E402
    JudgeEndpoint,
    JudgeError,
    aggregate_judgments,
    evidence_source_ids,
    judge_endpoint_from_config,
    judge_report,
    load_source_texts,
)

_BUDGET_FIELDS = ("max_llm_calls", "max_tool_calls", "max_tokens", "wall_clock_s")
_ROUTES = ("deep", "academic")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def select_tasks(
    tasks: list[dict],
    *,
    task_ids: list[str] | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Select explicit task IDs (preserving file order) and/or a prefix limit."""
    selected = tasks
    if task_ids:
        wanted = set(task_ids)
        known = {str(task.get("id")) for task in tasks}
        missing = sorted(wanted - known)
        if missing:
            raise ValueError(f"unknown task id(s): {', '.join(missing)}")
        selected = [task for task in tasks if str(task.get("id")) in wanted]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        selected = selected[:limit]
    return selected


def build_run_config(
    cfg: AgentTopConfig,
    *,
    planning: bool | None = None,
    recon: bool | None = None,
    budget_overrides: dict[str, Any] | None = None,
) -> AgentTopConfig:
    """Copy a base config and apply canary arm overrides without mutating it."""
    run_cfg = cfg.model_copy(deep=True)
    if planning is not None:
        run_cfg.research.planning_enabled = planning
    if recon is not None:
        run_cfg.research.recon_enabled = recon
    for key, value in (budget_overrides or {}).items():
        if key not in _BUDGET_FIELDS:
            raise ValueError(f"unsupported budget override: {key}")
        if value <= 0:
            raise ValueError(f"budget override {key} must be positive")
        setattr(run_cfg.research, key, value)
    return run_cfg


async def run_live(
    tasks: list[dict],
    config_path: str,
    limit: int | None,
    *,
    engine: str = "verified",
    route: Literal["deep", "academic"] | None = None,
    planning: bool | None = None,
    recon: bool | None = None,
    budget_overrides: dict[str, Any] | None = None,
    arm: str = "",
    judge_endpoint: JudgeEndpoint | None = None,
    run_timeout_s: float | None = None,
) -> list[dict]:
    from deep_research import run_research

    cfg = AgentTopConfig.load_yaml(config_path)
    results: list[dict] = []
    for task in tasks[:limit] if limit else tasks:
        with tempfile.TemporaryDirectory(prefix="deep-research-eval-") as td:
            tmp = Path(td)
            run_cfg = build_run_config(
                cfg,
                planning=planning,
                recon=recon,
                budget_overrides=budget_overrides,
            )
            run_cfg.pdl.root_dir = str(tmp / "library")
            run_cfg.fetch_page.cache_dir = str(tmp / "pages")
            run_cfg.arxiv.pdf_cache_dir = str(tmp / "arxiv")
            run_cfg.cache.diskcache_dir = str(tmp / "cache")
            run_cfg.research.checkpoint_dir = str(tmp / "checkpoints")
            run_cfg.research.source_store_dir = str(tmp / "sources")
            try:
                research_coro = run_research(
                    task["query"],
                    run_cfg,
                    persist=False,
                    profile=task.get("intended_profile"),
                    engine=engine,
                    path_override=route,
                )
                report = (
                    await asyncio.wait_for(research_coro, timeout=run_timeout_s)
                    if run_timeout_s is not None
                    else await research_coro
                )
                report_dict = report.model_dump(mode="json")
                row: dict[str, Any] = {
                    "task_id": task["id"],
                    "arm": arm,
                    "result": report_dict,
                }
                if judge_endpoint is not None:
                    try:
                        source_ids = evidence_source_ids(report_dict)
                        run_id = str((report_dict.get("manifest") or {}).get("run_id") or "")
                        source_texts = await load_source_texts(
                            run_cfg.research.source_store_dir,
                            run_id,
                            source_ids,
                        )
                        row["judge"] = await judge_report(
                            task,
                            report_dict,
                            source_texts,
                            judge_endpoint,
                        )
                    except Exception as exc:
                        row["judge"] = {"error": f"{type(exc).__name__}: {exc}"}
                results.append(row)
            except TimeoutError:
                row = {
                    "task_id": task["id"],
                    "arm": arm,
                    "error": f"TimeoutError: run exceeded {run_timeout_s}s",
                }
                if judge_endpoint is not None:
                    row["judge"] = {"error": "run timeout; no report to judge"}
                results.append(row)
            except Exception as exc:  # recorded failure, not silently skipped
                row = {
                    "task_id": task["id"],
                    "arm": arm,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                if judge_endpoint is not None:
                    row["judge"] = {"error": "run failed; no report to judge"}
                results.append(row)
    return results


def recorded_from_live(rows: list[dict]) -> dict[str, dict]:
    """Convert live-run rows to scorer inputs, preserving explicit errors."""
    recorded: dict[str, dict] = {}
    for row in rows:
        task_id = str(row.get("task_id") or "")
        if not task_id:
            continue
        if row.get("error"):
            recorded[task_id] = {"_error": row["error"]}
        elif row.get("result") is not None:
            recorded[task_id] = row["result"]
    return recorded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="tests/eval/golden_tasks.json")
    parser.add_argument("--results", default="", help="JSON file: {task_id: result} or list")
    parser.add_argument("--output", default="")
    parser.add_argument("--live", action="store_true", help="execute tasks (network/LLM required)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help="run/score only this golden task id (repeatable)",
    )
    parser.add_argument(
        "--engine",
        choices=("legacy", "verified"),
        default="verified",
        help="engine for --live runs (default: verified)",
    )
    parser.add_argument(
        "--route",
        choices=_ROUTES,
        default=None,
        help="pin the research route for --live runs (deep|academic)",
    )
    parser.add_argument(
        "--planning",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override research.planning_enabled for --live runs",
    )
    parser.add_argument(
        "--recon",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override research.recon_enabled for --live runs",
    )
    parser.add_argument("--max-llm-calls", type=int, default=None)
    parser.add_argument("--max-tool-calls", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--wall-clock-s", type=float, default=None)
    parser.add_argument("--arm", default="", help="label recorded in live outputs")
    parser.add_argument(
        "--save-results",
        default="",
        help="write raw --live rows as JSON (reusable with --results)",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="run the blinded independent judge on each --live report",
    )
    parser.add_argument(
        "--judge-base-url",
        default="",
        help="override the judge endpoint base URL",
    )
    parser.add_argument(
        "--judge-model",
        default="",
        help="override the judge model name",
    )
    parser.add_argument("--judge-timeout-s", type=float, default=None)
    parser.add_argument("--judge-max-tokens", type=int, default=1500)
    parser.add_argument(
        "--judge-reasoning-effort",
        default="none",
        help="reasoning_effort sent to the judge endpoint (empty to omit)",
    )
    parser.add_argument(
        "--run-timeout-s",
        type=float,
        default=None,
        help="hard wall-clock cap for each live run (also records a timeout row)",
    )
    args = parser.parse_args()

    tasks_doc = load_json(Path(args.tasks))
    tasks = list(tasks_doc.get("tasks") or [])
    try:
        tasks = select_tasks(tasks, task_ids=args.task_id or None, limit=args.limit or None)
    except ValueError as exc:
        parser.error(str(exc))
    budget_overrides: dict[str, Any] = {}
    for flag, key in (
        (args.max_llm_calls, "max_llm_calls"),
        (args.max_tool_calls, "max_tool_calls"),
        (args.max_tokens, "max_tokens"),
        (args.wall_clock_s, "wall_clock_s"),
    ):
        if flag is not None:
            if flag <= 0:
                parser.error(f"--{key.replace('_', '-')} must be positive")
            budget_overrides[key] = flag
    recorded: dict[str, dict] = {}
    if args.results and Path(args.results).exists():
        raw = load_json(Path(args.results))
        if isinstance(raw, list):
            for row in raw:
                if isinstance(row, dict) and row.get("task_id"):
                    recorded[str(row["task_id"])] = row.get("result") or {"_error": row.get("error")}
        elif isinstance(raw, dict):
            recorded = {k: v for k, v in raw.items() if isinstance(v, dict)}
    judge_endpoint: JudgeEndpoint | None = None
    if args.run_timeout_s is not None and args.run_timeout_s <= 0:
        parser.error("--run-timeout-s must be positive")
    if args.live:
        if args.judge:
            if args.judge_max_tokens <= 0:
                parser.error("--judge-max-tokens must be positive")
            if args.judge_timeout_s is not None and args.judge_timeout_s <= 0:
                parser.error("--judge-timeout-s must be positive")
            try:
                judge_endpoint = judge_endpoint_from_config(
                    AgentTopConfig.load_yaml(args.config),
                    base_url=args.judge_base_url or None,
                    model=args.judge_model or None,
                    timeout_s=args.judge_timeout_s,
                    max_tokens=args.judge_max_tokens,
                    reasoning_effort=args.judge_reasoning_effort,
                )
            except JudgeError as exc:
                parser.error(str(exc))
        live_rows = asyncio.run(
            run_live(
                tasks,
                args.config,
                None,
                engine=args.engine,
                route=args.route,
                planning=args.planning,
                recon=args.recon,
                budget_overrides=budget_overrides,
                arm=args.arm,
                judge_endpoint=judge_endpoint,
                run_timeout_s=args.run_timeout_s,
            )
        )
        if args.save_results:
            raw_out = Path(args.save_results)
            raw_out.parent.mkdir(parents=True, exist_ok=True)
            raw_out.write_text(
                json.dumps(live_rows, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        recorded = recorded_from_live(live_rows)
    elif args.judge:
        parser.error("--judge requires --live")

    task_scores = []
    for task in tasks:
        result = recorded.get(task.get("id"))
        # A recorded run that explicitly errored is failed, not silently absent.
        if isinstance(result, dict) and result.get("_error"):
            task_scores.append(
                {
                    "task_id": task.get("id"),
                    "status": "failed",
                    "metrics": {
                        "run": {
                            "status": "failed",
                            "score": None,
                            "detail": str(result["_error"])[:300],
                        }
                    },
                }
            )
        else:
            task_scores.append(score_result(task, result))

    doc = {
        "version": tasks_doc.get("version", 1),
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "live" if args.live else "offline",
        "task_set": args.tasks,
        "tasks": task_scores,
        "summary": summarize_scores(task_scores),
    }
    if args.live:
        doc["arm"] = args.arm
        doc["run_spec"] = {
            "engine": args.engine,
            "route": args.route,
            "planning": args.planning,
            "recon": args.recon,
            "budgets": budget_overrides,
            "run_timeout_s": args.run_timeout_s,
        }
        if judge_endpoint is not None:
            judged_rows = [
                row["judge"]
                if isinstance(row.get("judge"), dict)
                else {"error": "no judge result"}
                for row in live_rows
            ]
            doc["judge_summary"] = aggregate_judgments(judged_rows)
            doc["judge_spec"] = {
                "model": judge_endpoint.model,
                "base_url": judge_endpoint.base_url,
                "timeout_s": judge_endpoint.timeout_s,
                "max_tokens": judge_endpoint.max_tokens,
                "reasoning_effort": judge_endpoint.reasoning_effort,
            }
            judge_by_task = {
                str(row.get("task_id")): row.get("judge")
                for row in live_rows
                if isinstance(row.get("judge"), dict)
            }
            for task_score in task_scores:
                judge_payload = judge_by_task.get(str(task_score.get("task_id")))
                if judge_payload is not None:
                    task_score["judge"] = judge_payload
    text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
