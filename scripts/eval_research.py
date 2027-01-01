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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deep_research.research.evaluation import score_result, summarize_scores  # noqa: E402


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


async def run_live(tasks: list[dict], config_path: str, limit: int | None) -> list[dict]:
    from deep_research import run_research
    from deep_research.config import AgentTopConfig

    cfg = AgentTopConfig.load_yaml(config_path)
    results: list[dict] = []
    for task in tasks[:limit] if limit else tasks:
        with tempfile.TemporaryDirectory(prefix="deep-research-eval-") as td:
            tmp = Path(td)
            run_cfg = cfg.model_copy(deep=True)
            run_cfg.pdl.root_dir = str(tmp / "library")
            run_cfg.fetch_page.cache_dir = str(tmp / "pages")
            run_cfg.arxiv.pdf_cache_dir = str(tmp / "arxiv")
            run_cfg.cache.diskcache_dir = str(tmp / "cache")
            run_cfg.research.checkpoint_dir = str(tmp / "checkpoints")
            run_cfg.research.source_store_dir = str(tmp / "sources")
            try:
                report = await run_research(
                    task["query"],
                    run_cfg,
                    persist=False,
                    profile=task.get("intended_profile"),
                    engine="verified",
                )
                results.append({"task_id": task["id"], "result": report.model_dump(mode="json")})
            except Exception as exc:  # recorded failure, not silently skipped
                results.append(
                    {"task_id": task["id"], "error": f"{type(exc).__name__}: {exc}"}
                )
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
    args = parser.parse_args()

    tasks_doc = load_json(Path(args.tasks))
    tasks = list(tasks_doc.get("tasks") or [])
    recorded: dict[str, dict] = {}
    if args.results and Path(args.results).exists():
        raw = load_json(Path(args.results))
        if isinstance(raw, list):
            for row in raw:
                if isinstance(row, dict) and row.get("task_id"):
                    recorded[str(row["task_id"])] = row.get("result") or {"_error": row.get("error")}
        elif isinstance(raw, dict):
            recorded = {k: v for k, v in raw.items() if isinstance(v, dict)}
    if args.live:
        live_rows = asyncio.run(run_live(tasks, args.config, args.limit or None))
        recorded = recorded_from_live(live_rows)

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
