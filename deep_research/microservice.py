"""FastAPI microservice — wraps run_research as an HTTP endpoint.

P12(e): implemented. Provides a single POST /research endpoint that accepts
a query and optional config path, runs the agent, and returns the Report as JSON.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from deep_research import run_research
from deep_research.config import AgentTopConfig

logger = logging.getLogger(__name__)

app = FastAPI(title="Deep Research Agent", version="0.1.0")

# Resolved so a symlinked cwd does not cause false rejections when the config
# path is `.resolve()`d (which follows symlinks) before the containment check.
_ALLOWED_CONFIG_DIR = Path.cwd().resolve()

# Hard timeout for a single research request. Deep research can take many
# minutes; this prevents the HTTP server from hanging indefinitely.
_REQUEST_TIMEOUT_S = 600  # 10 minutes


class ResearchRequest(BaseModel):
    query: str
    path_override: Literal["quick", "deep", "academic", "url_source", "applied"] | None = None
    profile: Literal["auto", "general", "academic", "applied", "mixed"] | None = None
    engine: Literal["legacy", "verified"] | None = None
    config_path: str = "config.yaml"


class ResearchResponse(BaseModel):
    markdown: str
    path: str
    citations: list[dict[str, Any]]
    iterations: int = 0
    profile: str = ""
    engine: str = "legacy"
    verification_status: str = "not_applied"
    verified_claim_count: int = 0
    unsupported_claim_count: int = 0
    coverage: dict[str, Any] | None = None
    manifest: dict[str, Any] | None = None


@app.post("/research", response_model=ResearchResponse)
async def research_endpoint(request: ResearchRequest) -> ResearchResponse:
    """Run a research query and return the result."""

    config_file = Path(request.config_path).resolve()
    if not config_file.is_relative_to(_ALLOWED_CONFIG_DIR):
        raise HTTPException(status_code=400, detail="config_path outside allowed directory")

    config = AgentTopConfig.load_yaml(config_file)
    # Multi-user deployments: the microservice is single-tenant, so reports
    # archive into the owner's personal library (no-op in single_user mode).
    try:
        from deep_research.accounts.bootstrap import resolve_user_library_config

        config = await resolve_user_library_config(config)
    except (RuntimeError, ValueError) as e:
        raise HTTPException(status_code=500, detail=f"library account error: {e}") from e
    # Run the agent as a child task and wait with a timeout. On timeout we
    # cancel and return promptly (the thread-pool workers launched via
    # asyncio.to_thread inside the agent can't be cancelled, so they keep
    # running in the background) instead of letting wait_for block until
    # cancellation completes — which would defeat the hard timeout whenever
    # a request is stuck in a blocking call.
    task = asyncio.create_task(
        run_research(
            query=request.query,
            config=config,
            path_override=request.path_override,
            profile=request.profile,
            engine=request.engine,
        )
    )
    try:
        done, _pending = await asyncio.wait({task}, timeout=_REQUEST_TIMEOUT_S)
    except Exception as e:
        logger.exception("research failed")
        task.cancel()
        raise HTTPException(status_code=500, detail=str(e))
    if task in done:
        report = task.result()
    else:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise HTTPException(
            status_code=504,
            detail=f"Research exceeded {_REQUEST_TIMEOUT_S}s timeout",
        )

    return ResearchResponse(
        markdown=report.markdown,
        path=report.path,
        citations=[c.model_dump() for c in report.citations],
        iterations=report.iterations,
        profile=report.profile,
        engine=report.engine,
        verification_status=report.verification_status,
        verified_claim_count=report.verified_claim_count,
        unsupported_claim_count=report.unsupported_claim_count,
        coverage=report.coverage.model_dump(mode="json") if report.coverage else None,
        manifest=report.manifest.model_dump(mode="json") if report.manifest else None,
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


def serve(host: str = "0.0.0.0", port: int = 8080) -> None:
    """Start the FastAPI microservice."""
    import uvicorn

    uvicorn.run(app, host=host, port=port)
