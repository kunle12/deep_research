"""Checkpoint save/load for the deep-research loop.

Saves `ResearchState` as JSON after each iteration so a crashed run can
resume from where it left off — skipping the planner and re-using all
previously completed researcher work.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from deep_research.research.runtime import safe_run_id
from deep_research.state import ResearchState

logger = logging.getLogger(__name__)

_CHECKPOINT_DIR = Path("./.cache/research_checkpoints")
CHECKPOINT_SCHEMA_VERSION = 2


def checkpoint_resume_allowed(
    meta: dict[str, Any],
    state: ResearchState,
    *,
    engine: str,
    profile: str = "",
) -> bool:
    """Reject cross-engine/profile resume so verified/legacy state is never mixed."""
    saved_engine = str(meta.get("engine") or "legacy")
    if engine == "verified":
        if int(meta.get("schema_version", 1)) < 2 or saved_engine != "verified":
            return False
        saved_profile = str(meta.get("profile") or state.profile or "")
        return not saved_profile or saved_profile == profile
    return saved_engine != "verified"


def _checkpoint_path(
    run_id: str,
    *,
    base_dir: str | Path | None = None,
    owner: str | None = None,
) -> Path:
    safe_run_id(run_id)
    root = Path(base_dir).expanduser().resolve() if base_dir else _CHECKPOINT_DIR.resolve()
    if owner:
        safe_run_id(owner)
        root = root / owner
    root.mkdir(parents=True, exist_ok=True)
    path = (root / f"{run_id}.json").resolve()
    if not path.is_relative_to(root):
        raise ValueError("checkpoint path escaped checkpoint root")
    return path


def save_checkpoint(
    state: ResearchState,
    run_id: str,
    *,
    base_dir: str | Path | None = None,
    owner: str | None = None,
    **extra: Any,
) -> None:
    """Write a JSON checkpoint of *state* to disk atomically.

    Uses a tempfile + os.replace so a crash mid-write never leaves a
    partially-written checkpoint that would fail to load on resume.
    *extra* — additional metadata (e.g. config snapshot) merged at top level.
    """
    try:
        path = _checkpoint_path(run_id, base_dir=base_dir, owner=owner)
    except ValueError as e:
        logger.warning("checkpoint save rejected invalid run_id/owner: %s", e)
        return
    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "state": state.model_dump(mode="json"),
        "run_id": run_id,
    }
    payload.update(extra)
    try:
        data = json.dumps(payload, ensure_ascii=False, indent=2)
        # Atomic write: write to temp file, then rename over target
        fd, tmp_path = tempfile.mkstemp(suffix=".json", dir=str(path.parent))
        try:
            os.write(fd, data.encode("utf-8"))
        finally:
            os.close(fd)
        os.replace(tmp_path, str(path))
        logger.info("checkpoint saved: %s (iteration %d)", path, state.iteration)
    except Exception as e:
        logger.warning("checkpoint save failed: %s: %s", type(e).__name__, e)


def load_checkpoint(
    run_id: str,
    *,
    base_dir: str | Path | None = None,
    owner: str | None = None,
) -> tuple[ResearchState, dict[str, Any]] | None:
    """Load a checkpoint for *run_id*.

    Returns ``(state, metadata)`` or ``None`` if no checkpoint exists or
    loading fails.
    """
    try:
        path = _checkpoint_path(run_id, base_dir=base_dir, owner=owner)
    except ValueError as e:
        logger.warning("checkpoint load rejected invalid run_id/owner: %s", e)
        return None
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text())
        version = int(raw.get("schema_version", 1))
        if version > CHECKPOINT_SCHEMA_VERSION:
            logger.warning("checkpoint schema_version=%d is newer than supported", version)
            return None
        state = ResearchState.model_validate(raw["state"])
        extra = {k: v for k, v in raw.items() if k != "state"}
        logger.info("checkpoint loaded: %s (iteration %d)", path, state.iteration)
        return state, extra
    except Exception as e:
        logger.warning("checkpoint load failed: %s: %s — starting fresh", type(e).__name__, e)
        return None


def discard_checkpoint(
    run_id: str,
    *,
    base_dir: str | Path | None = None,
    owner: str | None = None,
) -> None:
    """Remove the checkpoint file for *run_id* (e.g. after successful finish).

    Also removes the web UI's ``<run_id>.user`` ownership sidecar if present,
    so completed runs leave no orphan files in the checkpoint directory.
    """
    try:
        path = _checkpoint_path(run_id, base_dir=base_dir, owner=owner)
    except ValueError as e:
        logger.warning("checkpoint discard rejected invalid run_id/owner: %s", e)
        return
    try:
        path.unlink(missing_ok=True)
        path.with_suffix(".user").unlink(missing_ok=True)
        if owner:
            # Web jobs write the ownership sidecar at the checkpoint root;
            # checkpoints now live under <root>/<owner>/.
            path.parent.parent.joinpath(f"{run_id}.user").unlink(missing_ok=True)
        logger.debug("checkpoint discarded: %s", path)
    except Exception as e:
        logger.warning("checkpoint discard failed: %s: %s", type(e).__name__, e)


def find_checkpoint_for_query(
    query: str,
    *,
    base_dir: str | Path | None = None,
    owner: str | None = None,
) -> tuple[ResearchState, dict[str, Any]] | None:
    """Scan checkpoint directory for the latest checkpoint matching *query*.

    Returns ``(state, metadata)`` or ``None`` if no matching checkpoint found.
    The latest checkpoint is determined by file modification time (mtime).
    """
    root = Path(base_dir).expanduser().resolve() if base_dir else _CHECKPOINT_DIR.resolve()
    if owner:
        try:
            safe_run_id(owner)
        except ValueError:
            return None
        root = root / owner
    if not root.exists():
        return None

    candidates: list[tuple[Path, float, dict[str, Any]]] = []
    for f in root.iterdir():
        if not f.is_file() or not f.name.endswith(".json"):
            continue
        try:
            raw = json.loads(f.read_text())
            if int(raw.get("schema_version", 1)) > CHECKPOINT_SCHEMA_VERSION:
                continue
            state_raw = raw.get("state")
            if state_raw is None:
                continue
            if state_raw.get("query") != query:
                continue
            run_id = raw.get("run_id")
            if not run_id:
                logger.debug("skipping checkpoint %s: missing run_id", f)
                continue
            candidates.append((f, f.stat().st_mtime, raw))
        except Exception as e:
            logger.warning("skipping unparseable checkpoint %s: %s", f, e)
            continue

    if not candidates:
        return None

    # Sort by mtime descending, pick the most recent
    candidates.sort(key=lambda t: t[1], reverse=True)
    _path, _mtime, raw = candidates[0]
    logger.info("auto-detected checkpoint: %s", _path)

    try:
        state = ResearchState.model_validate(raw["state"])
        extra = {k: v for k, v in raw.items() if k != "state"}
        return state, extra
    except Exception as e:
        logger.warning("checkpoint load failed: %s: %s — starting fresh", type(e).__name__, e)
        return None
