"""In-process background research job manager.

Each job runs `run_research` as an asyncio task and broadcasts phase/step
events to SSE subscribers. Jobs live only in memory: a server restart drops
in-flight jobs (acceptable for a single-user local app — see docs/AGENTS.md).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from deep_research.checkpoint import _CHECKPOINT_DIR
from deep_research.config import AgentTopConfig
from deep_research.progress import ProgressReporter
from deep_research.state import Report
from deep_research.util import strip_arxiv_version
from deep_research.webui.progress import JobProgressReporter

logger = logging.getLogger(__name__)

# \Z (not $) so a trailing newline can never slip into a user_id.
_USER_ID_RE = re.compile(r"[0-9a-f]{32}\Z")

_MAX_JOBS = 50
_QUEUE_MAX = 500
_TERMINAL_EVENTS = {"done", "error", "cancelled"}
_WEBHOOK_TIMEOUT_S = 10.0
_WEBHOOK_REPORT_MAX = 200_000
_CHECKPOINT_MAX_BYTES = 4 * 1024 * 1024

# Fire-and-forget webhook tasks: keep a strong ref (the event loop only keeps
# running tasks alive while they're awaited) so a delivery can't be GC'd
# mid-flight. Each task removes itself on completion.
_WEBHOOK_TASKS: set[asyncio.Task] = set()


def _track_webhook_task(task: asyncio.Task) -> None:
    _WEBHOOK_TASKS.add(task)
    task.add_done_callback(_WEBHOOK_TASKS.discard)


ResearchRunner = Callable[
    [AgentTopConfig, str, str | None, ProgressReporter, str], Awaitable[Report]
]

# Attach runner: (config, url, target_run_id, progress) -> dict. Runs the
# attach-source flow (fetch + analyze + append to an existing report).
AttachRunner = Callable[[AgentTopConfig, str, str, ProgressReporter], Awaitable[dict]]


@dataclass
class ResearchJob:
    job_id: str
    query: str
    path_override: str | None = None
    profile: str | None = None
    engine: str | None = None
    attach_to: str | None = None
    webhook_url: str | None = None
    user_id: str | None = None  # owning account (None = pre-multi-user/legacy)
    status: str = "running"  # running | cancelling | done | failed | cancelled | paused
    phase: str = ""
    step: str = ""
    detail: str = ""
    started_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    paused_at: float | None = None
    run_id: str | None = None
    archived: bool = False
    error: str | None = None
    event_log: list[dict[str, Any]] = field(default_factory=list)
    task: asyncio.Task | None = field(default=None, repr=False, compare=False)
    _subscribers: set[asyncio.Queue] = field(default_factory=set, repr=False, compare=False)


def _with_library_root(
    config: AgentTopConfig, root: str, schema: str | None = None
) -> AgentTopConfig:
    """A per-user config: everything identical except the library location.

    The runners (and `_is_archived`/`_webhook_artifact_count`) open backends
    and writers from `config.pdl.root_dir` / `config.pdl.storage.pg_schema`, so
    swapping both is what scopes a job's entire pipeline — runners never learn
    about users. `schema` scopes Postgres backends (ignored by SQLite).
    """
    scoped = config.model_copy(deep=True)
    scoped.pdl.root_dir = root
    if schema:
        scoped.pdl.storage.pg_schema = schema
    return scoped


def _put(queue: asyncio.Queue, event: dict[str, Any]) -> None:
    """Best-effort enqueue; drop the oldest event when the queue is full."""
    if queue.full():
        with suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    with suppress(asyncio.QueueFull):
        queue.put_nowait(event)


async def _default_runner(
    config: AgentTopConfig,
    query: str,
    path_override: str | None,
    progress: ProgressReporter,
    run_id: str,
) -> Report:
    from deep_research import run_research

    return await run_research(
        query,
        config,
        path_override=path_override,
        progress=progress,
        run_id=run_id,
    )


async def _default_attach_runner(
    config: AgentTopConfig,
    url: str,
    run_id: str,
    progress: ProgressReporter,
) -> dict:
    """Fetch + analyze + attach *url* to the research *run_id*."""
    from deep_research.library.attach import attach_source
    from deep_research.library.storage import get_backend
    from deep_research.library.writer import LibraryWriter
    from deep_research.llm.router import LLMRouter

    backend = await get_backend(config)
    try:
        writer = LibraryWriter(backend, config.pdl.root_dir)
        async with LLMRouter(config.llm) as router:
            return await attach_source(
                url,
                run_id,
                backend,
                writer,
                config,
                router,
                progress=progress,
            )
    finally:
        await backend.close()


class ResearchJobManager:
    """Owns research jobs and their SSE subscriber queues."""

    def __init__(
        self,
        config_path: str,
        *,
        runner: ResearchRunner | None = None,
        attach_runner: AttachRunner | None = None,
        max_concurrent: int = 1,
        checkpoint_dir: Path | None = None,
        library_for_user: Callable[[str | None], tuple[str, str | None] | None] | None = None,
    ) -> None:
        self._config_path = config_path
        self._runner = runner or _default_runner
        self._attach_runner = attach_runner or _default_attach_runner
        # Concurrency cap is PER USER (multi_user); single-user deployments
        # have exactly one account, so behavior is unchanged there.
        self._max_concurrent = max_concurrent
        self._library_for_user = library_for_user
        self._checkpoint_dir = checkpoint_dir or _CHECKPOINT_DIR
        self._jobs: dict[str, ResearchJob] = {}
        self._running_by_user: dict[str, int] = {}

    def _running_for(self, user_id: str | None) -> int:
        return self._running_by_user.get(user_id or "", 0)

    def _claim_slot(self, user_id: str | None) -> bool:
        if self._running_for(user_id) >= self._max_concurrent:
            return False
        self._running_by_user[user_id or ""] = self._running_for(user_id) + 1
        return True

    def _release_slot(self, user_id: str | None) -> None:
        key = user_id or ""
        count = self._running_by_user.get(key, 0) - 1
        if count <= 0:
            self._running_by_user.pop(key, None)
        else:
            self._running_by_user[key] = count

    def start(
        self,
        query: str,
        path_override: str | None = None,
        *,
        attach_to: str | None = None,
        webhook_url: str | None = None,
        user_id: str | None = None,
        profile: str | None = None,
        engine: str | None = None,
    ) -> ResearchJob | None:
        """Start a research job, or return None when *user_id* is at the cap."""
        if not self._claim_slot(user_id):
            return None
        job = ResearchJob(
            job_id=uuid.uuid4().hex[:16],
            query=query,
            path_override=path_override,
            attach_to=attach_to,
            webhook_url=webhook_url,
            user_id=user_id,
            profile=profile,
            engine=engine,
        )
        if attach_to:
            # Attach jobs mutate an existing report; use its run_id so the
            # `done` event points at the updated research and archival check
            # resolves against the existing report.
            job.run_id = attach_to
        self._jobs[job.job_id] = job
        job.task = asyncio.create_task(self._run(job))
        self._prune()
        return job

    def get(self, job_id: str) -> ResearchJob | None:
        return self._jobs.get(job_id)

    def _checkpoint_file(self, run_id: str, user_id: str | None = None) -> Path:
        root = self._checkpoint_dir
        if user_id and _USER_ID_RE.fullmatch(user_id):
            root = root / user_id
        return root / f"{run_id}.json"

    def _discard_checkpoint(self, run_id: str, user_id: str | None = None) -> None:
        """Remove the on-disk checkpoint (and its owner marker) for *run_id*."""
        with suppress(Exception):
            self._checkpoint_file(run_id, None).unlink(missing_ok=True)
            self._checkpoint_file(run_id, user_id).unlink(missing_ok=True)
        with suppress(Exception):
            (self._checkpoint_dir / f"{run_id}.user").unlink(missing_ok=True)

    def list_jobs(self, *, user_id: str | None = None) -> list[ResearchJob]:
        """Known jobs, most recently started first; optionally one user's."""
        jobs = sorted(self._jobs.values(), key=lambda j: j.started_at, reverse=True)
        if user_id is None:
            return jobs
        return [j for j in jobs if j.user_id == user_id]

    async def cancel(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None or job.status != "running" or job.task is None:
            return False
        # Surface the transition immediately: the CancelledError handler only
        # runs later (on the next await point), so without this a cancel
        # returns while the job still reads "running".
        job.status = "cancelling"
        self.emit(job, {"type": "cancelling"})
        # An explicit cancel abandons the research — drop its checkpoint so it
        # never resurfaces as a resumable "paused" job after a restart.
        if job.run_id:
            self._discard_checkpoint(job.run_id, job.user_id)
        job.task.cancel()
        task = job.task
        job.task = None
        # Wait for the task to actually unwind so the concurrency slot
        # (`_running`) is released before a caller starts another job, and so
        # the job reaches the terminal `cancelled` state before we report it.
        with suppress(asyncio.CancelledError):
            await task
        return True

    async def pause(self, job_id: str) -> bool:
        """Stop a running job at its last checkpoint, keeping it resumable.

        The engine writes a checkpoint after each iteration, so a paused job
        resumes from the last completed iteration (per-iteration granularity).
        Attach jobs have no checkpoints and cannot be paused (resume would
        re-run and duplicate the analysis section).
        """
        job = self._jobs.get(job_id)
        if job is None or job.status != "running" or job.task is None:
            return False
        if job.attach_to:
            return False
        job.status = "paused"
        job.paused_at = time.time()
        self.emit(
            job,
            {
                "type": "status",
                "status": "paused",
                "phase": job.phase,
                "step": job.step,
                "detail": job.detail,
            },
        )
        task = job.task
        job.task = None
        task.cancel()
        # Wait for the task to actually unwind so the concurrency slot
        # (`_running`) is released before a resume is attempted.
        with suppress(asyncio.CancelledError):
            await task
        return True

    def resume(self, job_id: str) -> bool:
        """Restart a paused job from its checkpoint (reuses the run_id)."""
        job = self._jobs.get(job_id)
        if job is None or job.status != "paused":
            return False
        if not job.run_id:
            return False
        if not self._claim_slot(job.user_id):
            return False
        job.status = "running"
        job.completed_at = None
        job.paused_at = None
        job.error = None
        job.task = asyncio.create_task(self._run(job))
        self.emit(
            job,
            {
                "type": "status",
                "status": "running",
                "phase": "deep.resume",
                "step": job.step,
                "detail": "resuming from checkpoint",
            },
        )
        return True

    def abandon(self, job_id: str) -> bool:
        """Permanently discard a non-running job and its checkpoint."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        if job.status in ("running", "cancelling"):
            return False
        if job.run_id:
            self._discard_checkpoint(job.run_id, job.user_id)
        if job.task is not None:
            job.task.cancel()
        del self._jobs[job_id]
        return True

    def restore_paused(self, *, owner_user_id: str | None = None) -> list[ResearchJob]:
        """After a restart, register orphaned checkpoint files as paused jobs.

        Every running web job writes a checkpoint per iteration keyed by its
        run_id. A restart drops the in-memory job, but its checkpoint survives
        on disk — so we surface it as a resumable paused job here. Ownership is
        restored from the ``<run_id>.user`` sidecar written at start; jobs
        without one (e.g. checkpoints from before the multi-user upgrade) are
        attributed to the owner account.
        """
        restored: list[ResearchJob] = []
        if not self._checkpoint_dir.exists():
            return restored
        candidates = [
            f
            for f in self._checkpoint_dir.iterdir()
            if f.is_file() and f.name.endswith(".json")
        ]
        for d in self._checkpoint_dir.iterdir():
            if d.is_dir() and _USER_ID_RE.fullmatch(d.name):
                candidates.extend(p for p in d.iterdir() if p.is_file() and p.name.endswith(".json"))
        for f in candidates:
            if not f.is_file() or not f.name.endswith(".json"):
                continue
            # Guard against huge/corrupt checkpoints before loading them whole.
            if f.stat().st_size > _CHECKPOINT_MAX_BYTES:
                continue
            try:
                raw = json.loads(f.read_text())
            except Exception:
                continue
            run_id = raw.get("run_id")
            state = raw.get("state")
            if not run_id or not isinstance(state, dict):
                continue
            query = state.get("query") or ""
            # Skip checkpoints that belong to jobs we already track (e.g. a
            # running job whose checkpoint exists mid-run).
            if any(
                j.run_id == run_id or (j.query and j.query == query) for j in self._jobs.values()
            ):
                continue
            marker = self._checkpoint_dir / f"{run_id}.user"
            user_id = owner_user_id
            if marker.exists():
                try:
                    marked = marker.read_text(encoding="utf-8").strip()
                    # Only trust a well-formed uuid hex: anything else (corrupt
                    # file, pre-multi-user content) falls back to the owner
                    # instead of un-scoping the job to the global root.
                    if marked and _USER_ID_RE.fullmatch(marked):
                        user_id = marked
                except Exception:
                    pass
            elif f.parent != self._checkpoint_dir and _USER_ID_RE.fullmatch(f.parent.name):
                user_id = f.parent.name
            saved_engine = raw.get("engine")
            saved_profile = raw.get("profile") or state.get("profile")
            job = ResearchJob(
                job_id=uuid.uuid4().hex[:16],
                query=query,
                status="paused",
                run_id=run_id,
                user_id=user_id,
                started_at=f.stat().st_mtime,
                engine=saved_engine if saved_engine in {"legacy", "verified"} else None,
                profile=(
                    saved_profile
                    if saved_profile in {"auto", "general", "academic", "applied", "mixed"}
                    else None
                ),
            )
            self._jobs[job.job_id] = job
            restored.append(job)
        return restored

    def subscribe(self, job_id: str) -> asyncio.Queue | None:
        """Return an event queue for a job, replaying its event log first."""
        job = self._jobs.get(job_id)
        if job is None:
            return None
        queue: asyncio.Queue = asyncio.Queue(maxsize=_QUEUE_MAX)
        job._subscribers.add(queue)
        for event in job.event_log:
            _put(queue, event)
        return queue

    def unsubscribe(self, job_id: str, queue: asyncio.Queue) -> None:
        job = self._jobs.get(job_id)
        if job is not None:
            job._subscribers.discard(queue)

    def emit(self, job: ResearchJob, event: dict[str, Any]) -> None:
        event = {"ts": time.time(), **event}
        job.event_log.append(event)
        if len(job.event_log) > _QUEUE_MAX:
            job.event_log = job.event_log[-_QUEUE_MAX:]
        for queue in list(job._subscribers):
            _put(queue, event)

    def _prune(self) -> None:
        if len(self._jobs) <= _MAX_JOBS:
            return
        # Only drop TERMINAL jobs (paused jobs are resumable and must survive;
        # cancelling jobs are mid-unwind). All pruned jobs have completed_at.
        finished = sorted(
            (j for j in self._jobs.values() if j.status in ("done", "failed", "cancelled")),
            key=lambda j: j.completed_at or 0,
        )
        overflow = len(self._jobs) - _MAX_JOBS
        for job in finished[:overflow]:
            del self._jobs[job.job_id]

    async def _run(self, job: ResearchJob) -> None:
        reporter = JobProgressReporter(self, job)
        run_id = job.run_id or uuid.uuid4().hex[:16]
        # Store the run_id up front (not just on success): pause/resume and
        # cancel need it to find the on-disk checkpoint while the job lives.
        job.run_id = run_id
        config: AgentTopConfig | None = None
        try:
            config = AgentTopConfig.load_yaml(self._config_path)
            # Scope the whole pipeline (runner, attach, archival check,
            # webhook counts) to the owning user's library. An unresolvable
            # user must FAIL the job, never fall back to the global root
            # (that would write a stray library outside every account).
            if job.user_id and self._library_for_user is not None:
                scoped = self._library_for_user(job.user_id)
                if scoped is None:
                    raise RuntimeError(
                        f"cannot resolve library for user {job.user_id!r}; refusing to run"
                    )
                root, schema = scoped
                config = _with_library_root(config, root, schema)
            if job.profile is not None:
                config.research.profile = job.profile
            if job.engine is not None:
                config.research.engine = job.engine
            # Record ownership next to the checkpoint so a restart can
            # restore the job to the right user's library.
            if job.user_id:
                with suppress(Exception):
                    (self._checkpoint_dir / f"{run_id}.user").write_text(
                        job.user_id, encoding="utf-8"
                    )
            if job.attach_to:
                result = await self._attach_runner(config, job.query, job.attach_to, reporter)
                if job.status != "running":
                    # Cancelled while the attach runner was finishing.
                    job.status = "cancelled"
                    self.emit(job, {"type": "cancelled"})
                    return
                # The target report already exists in the library.
                job.archived = True
                job.status = "done"
                attach_status = result.get("status", "attached")
                done: dict[str, Any] = {
                    "type": "done",
                    "run_id": job.attach_to,
                    "archived": True,
                    "path": "attach",
                    "query": job.query,
                    "attach_status": attach_status,
                }
                if attach_status == "skipped" and result.get("reason"):
                    done["reason"] = result["reason"]
                self.emit(job, done)
                # Attach jobs have no generated report of their own (they mutate
                # an existing report), so the webhook carries no report text.
                self._fire_webhook(job, "done", config)
                return
            report = await self._runner(config, job.query, job.path_override, reporter, run_id)
            if job.status != "running":
                # Cancelled while the runner was finishing (or already marked
                # cancelling/paused). The CancelledError handler won't run on
                # this path, so emit the terminal event here.
                if job.status == "paused":
                    job.paused_at = job.paused_at or time.time()
                    self.emit(
                        job,
                        {
                            "type": "status",
                            "status": "paused",
                            "phase": job.phase,
                            "step": job.step,
                            "detail": job.detail,
                        },
                    )
                else:
                    job.status = "cancelled"
                    self.emit(job, {"type": "cancelled"})
                return
            if report.path == "unclear" and report.markdown.strip().startswith("# Error"):
                raise RuntimeError(report.markdown.strip().splitlines()[0])
            job.run_id = run_id
            job.archived = await self._is_archived(config, run_id)
            job.status = "done"
            self.emit(
                job,
                {
                    "type": "done",
                    "run_id": run_id,
                    "archived": job.archived,
                    "path": report.path,
                    "query": job.query,
                },
            )
            self._fire_webhook(job, "done", config, report=report)
        except asyncio.CancelledError:
            if job.status == "paused":
                job.paused_at = job.paused_at or time.time()
                self.emit(
                    job,
                    {
                        "type": "status",
                        "status": "paused",
                        "phase": job.phase,
                        "step": job.step,
                        "detail": job.detail,
                    },
                )
            else:
                job.status = "cancelled"
                self.emit(job, {"type": "cancelled"})
        except Exception as exc:
            logger.exception("research job %s failed", job.job_id)
            job.status = "failed"
            job.error = str(exc)
            self.emit(job, {"type": "error", "error": str(exc)})
            self._fire_webhook(job, "error", config, error=str(exc))
        finally:
            if job.status == "paused":
                job.paused_at = job.paused_at or time.time()
            else:
                job.completed_at = time.time()
            self._release_slot(job.user_id)

    async def _is_archived(self, config: AgentTopConfig, run_id: str) -> bool:
        """Check whether the finished report made it into the library."""
        if not config.pdl.enabled:
            return False
        try:
            from deep_research.library.storage import get_backend

            backend = await get_backend(config)
            try:
                return await backend.get_report(run_id) is not None
            finally:
                await backend.close()
        except Exception:
            logger.debug("archival check failed for %s", run_id, exc_info=True)
            return False

    def _fire_webhook(
        self,
        job: ResearchJob,
        event: str,
        config: AgentTopConfig | None,
        report: Report | None = None,
        error: str | None = None,
    ) -> None:
        """Best-effort, fire-and-forget webhook POST when a job completes or fails.

        Never awaited, so job completion is never blocked by a slow/unreachable
        webhook. Failures are logged only — no retry.
        """
        if not job.webhook_url:
            return
        _track_webhook_task(
            asyncio.create_task(self._send_webhook(job, event, config, report, error))
        )

    async def _send_webhook(
        self,
        job: ResearchJob,
        event: str,
        config: AgentTopConfig | None,
        report: Report | None,
        error: str | None,
    ) -> None:
        payload: dict[str, Any] = {
            "event": event,
            "job_id": job.job_id,
            "research_id": job.run_id or "",
            # Cap the report body so a huge report can't balloon the webhook POST.
            "report": (report.markdown or "")[:_WEBHOOK_REPORT_MAX] if report else "",
            "artifacts": 0,
            "references": len(report.citations) if report else 0,
            "error": error or "",
        }
        if report is not None and config is not None and config.pdl.enabled:
            try:
                payload["artifacts"] = await self._webhook_artifact_count(config, report)
            except Exception:
                logger.exception("webhook artifact count failed for job %s", job.job_id)
        try:
            async with httpx.AsyncClient(timeout=_WEBHOOK_TIMEOUT_S) as client:
                resp = await client.post(job.webhook_url, json=payload)
                resp.raise_for_status()
        except Exception:
            logger.exception("webhook delivery failed for job %s", job.job_id)

    async def _webhook_artifact_count(self, config: AgentTopConfig, report: Report) -> int:
        """Distinct locally-archived artifacts cited by *report*."""
        from deep_research.library.storage import get_backend

        backend = await get_backend(config)
        try:
            seen: set[str] = set()
            for c in report.citations:
                artifact: Any = None
                if c.arxiv_id and not c.arxiv_id.startswith("scholar:"):
                    artifact = await backend.find_artifact_by_arxiv_id(
                        strip_arxiv_version(c.arxiv_id)
                    )
                if artifact is None and c.url.startswith(("http://", "https://")):
                    artifact = await backend.find_artifact_by_url(c.url)
                if artifact is not None:
                    seen.add(artifact.artifact_id)
            return len(seen)
        finally:
            await backend.close()
