"""Tests for canary arm selection and live-evaluation overrides."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

import pytest

from deep_research.config import AgentTopConfig
from scripts import eval_research


def test_select_tasks_by_explicit_ids_preserves_file_order() -> None:
    tasks = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    selected = eval_research.select_tasks(tasks, task_ids=["c", "a"])
    assert [task["id"] for task in selected] == ["a", "c"]
    assert [task["id"] for task in eval_research.select_tasks(tasks, limit=2)] == ["a", "b"]
    with pytest.raises(ValueError, match="unknown task id"):
        eval_research.select_tasks(tasks, task_ids=["missing"])
    with pytest.raises(ValueError, match="positive"):
        eval_research.select_tasks(tasks, limit=0)


def test_build_run_config_applies_arm_overrides_without_mutating_base() -> None:
    cfg = AgentTopConfig()
    run_cfg = eval_research.build_run_config(
        cfg,
        planning=False,
        recon=False,
        budget_overrides={"max_llm_calls": 12, "wall_clock_s": 120.0},
    )
    assert run_cfg.research.planning_enabled is False
    assert run_cfg.research.recon_enabled is False
    assert run_cfg.research.max_llm_calls == 12
    assert run_cfg.research.wall_clock_s == 120.0
    assert cfg.research.planning_enabled is True
    assert cfg.research.max_llm_calls == 40

    with pytest.raises(ValueError, match="unsupported budget"):
        eval_research.build_run_config(cfg, budget_overrides={"not_a_field": 1})
    with pytest.raises(ValueError, match="positive"):
        eval_research.build_run_config(cfg, budget_overrides={"max_tokens": 0})


def test_cli_selects_task_ids_and_records_live_spec(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "scores.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_research.py",
            "--tasks",
            "tests/eval/golden_tasks.json",
            "--task-id",
            "general-ev-charging-standards",
            "--output",
            str(output),
        ],
    )
    assert eval_research.main() == 0
    doc: Any = json.loads(output.read_text(encoding="utf-8"))
    assert [row["task_id"] for row in doc["tasks"]] == ["general-ev-charging-standards"]
    assert doc["summary"]["tasks"] == 1


@pytest.mark.asyncio
async def test_run_live_records_explicit_timeout_row(monkeypatch) -> None:
    import deep_research

    async def slow_research(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(1)
        return None

    monkeypatch.setattr(deep_research, "run_research", slow_research)
    rows = await eval_research.run_live(
        [{"id": "t1", "query": "q"}],
        "config.yaml",
        None,
        arm="legacy-test",
        run_timeout_s=0.01,
    )
    assert rows[0]["task_id"] == "t1"
    assert rows[0]["arm"] == "legacy-test"
    assert rows[0]["error"].startswith("TimeoutError: run exceeded")
