"""CLI entrypoint — typer-based shell over `agent.run_research()`.

PK flags:
  --quick        force quick path
  --deep         force deep path
  --academic     force academic path
  --url-source   force url_source mode
  --applied      force applied/blog-first path

If none of the above is set, the agent auto-routes (URL detection first,
then classifier LLM call) unless `agent.classifier.enabled: false` in config.

Output controls:
  --out PATH                write the final markdown report to file
  --format {markdown,json}  output format
  --dump-graph PATH         write the BibTeX citation graph (academic mode) to .bib
  --glossary-out PATH       write extracted glossary terms to JSON file (any path mode)

Config:
  --config PATH             path to config.yaml (default: ./config.yaml or ./config.example.yaml)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.traceback import Traceback as RichTraceback

from deep_research.agent import run_research
from deep_research.cli.progress import RichProgressReporter
from deep_research.config import AgentTopConfig
from deep_research.report import (
    render_report_bibtex,
    render_report_citations_json,
    render_report_json,
    render_report_markdown,
)

logger = logging.getLogger(__name__)
console = Console()
err_console = Console(stderr=True)

app = typer.Typer(
    name="deep-research",
    help="Async deep-research agent with LLM-driven routing, PDF vision, and academic citation mining.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,  # we use RichTraceback manually
)


def _setup_logging(verbose: bool) -> None:
    """Config root logger with rich-friendly formatting."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Silence chatty deps
    for noisy in ("httpx", "httpcore", "openai._base_client", "asyncpraw", "trafilatura"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _load_env_dotlocal(cwd: Path) -> None:
    """If .env.local exists in cwd, load env vars from it quietly.

    Optional convenience — the project's `pyproject.toml` lists `python-dotenv`
    under `dev`. We tolerate it being missing, in which case we silently skip.
    """
    p = cwd / ".env.local"
    if not p.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(p, override=False)
    except ImportError:
        # python-dotenv not installed — silently skip
        pass


def _load_config(config_path: Path | None) -> AgentTopConfig:
    """Find and load a config.yaml; fall back to defaults if none found."""
    candidates: list[Path] = []
    if config_path is not None:
        candidates.append(config_path)
    else:
        candidates += [Path.cwd() / "config.yaml", Path.cwd() / "config.example.yaml"]
    for p in candidates:
        if p.exists():
            try:
                return AgentTopConfig.load_yaml(p)
            except Exception as e:
                err_console.print(f"[red]Error loading config {p}:[/red] {e}")
                raise typer.Exit(code=2)
    err_console.print("[yellow]No config.yaml found; using all defaults.[/yellow]")
    return AgentTopConfig()


def _resolve_path_override(
    quick: bool, deep: bool, academic: bool, url_source: bool, applied: bool = False
) -> str | None:
    """At most one of the path flags may be passed; return the corresponding value or None."""
    selected = [
        name
        for flag, name in [
            (quick, "quick"),
            (deep, "deep"),
            (academic, "academic"),
            (url_source, "url_source"),
            (applied, "applied"),
        ]
        if flag
    ]
    if len(selected) > 1:
        err_console.print(
            f"[red]Ambiguous flags — pick ONE of "
            f"--quick/--deep/--academic/--url-source/--applied[/red]: {selected}"
        )
        raise typer.Exit(code=2)
    return selected[0] if selected else None


@app.command()
def main(
    query: str = typer.Argument(..., help="The research query or 'URL [optional question]'"),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.yaml"),
    quick: bool = typer.Option(
        False, "--quick", help="Force the quick path (1 search + summarize)"
    ),
    deep: bool = typer.Option(
        False, "--deep", help="Force the deep path (planner -> researcher -> critic -> writer)"
    ),
    academic: bool = typer.Option(
        False, "--academic", help="Force the academic path (recursive citation mining)"
    ),
    url_source: bool = typer.Option(
        False, "--url-source", help="Force URL-source mode (URL must be in query)"
    ),
    applied: bool = typer.Option(
        False, "--applied", help="Force the applied/blog-first path (implementation questions)"
    ),
    profile: str | None = typer.Option(
        None,
        "--profile",
        help="Evidence profile override: auto|general|academic|applied|mixed",
    ),
    engine: str | None = typer.Option(
        None,
        "--engine",
        help="Research engine: legacy|verified (verified covers deep/academic routes)",
    ),
    out: Path | None = typer.Option(None, "--out", "-o", help="Write final report to this file"),
    fmt: str = typer.Option("markdown", "--format", "-f", help="markdown | json"),
    dump_graph: Path | None = typer.Option(
        None, "--dump-graph", help="Write BibTeX citation graph to this file (academic mode)"
    ),
    cite_path: Path | None = typer.Option(
        None,
        "--cite",
        help="Write the Report's citation list to this JSON file (any path mode)",
    ),
    glossary_out: Path | None = typer.Option(
        None,
        "--glossary-out",
        "-go",
        help="Write extracted glossary terms to this JSON file",
    ),
    max_iterations: int | None = typer.Option(
        None,
        "--max-iterations",
        help="Cap the deep path's iteration loop (overrides agent.max_iterations)",
    ),
    max_depth: int | None = typer.Option(
        None,
        "--max-depth",
        help="Academic mode: cap citation-graph recursion depth (overrides academic.max_depth)",
    ),
    max_papers: int | None = typer.Option(
        None,
        "--max-papers",
        help="Academic mode: cap total papers analyzed (overrides academic.max_papers)",
    ),
    run_id: str = typer.Option(
        "",
        "--run-id",
        help="Resume from a specific checkpoint run_id; omitted starts a fresh run",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Suppress the live progress panel (useful for piping output to a file)",
    ),
    user: str | None = typer.Option(
        None,
        "--user",
        envvar="DEEP_RESEARCH_USER",
        help="Archive the report into this account's library (multi_user mode; default: owner)",
    ),
) -> None:
    """Run a deep research query and print/write the report."""
    _setup_logging(verbose)
    _load_env_dotlocal(Path.cwd())
    config = _load_config(config_path)
    if config.pdl.auth.mode == "multi_user":
        import asyncio as _asyncio

        from deep_research.accounts.bootstrap import resolve_user_library_config

        try:
            config = _asyncio.run(resolve_user_library_config(config, user))
        except (RuntimeError, ValueError) as e:
            err_console.print(f"[red]Library account error:[/red] {e}")
            raise typer.Exit(code=2) from e
        target = user or config.pdl.auth.owner_email or "the owner"
        err_console.print(f"[dim]Archiving into {target}'s library ({config.pdl.root_dir})[/dim]")
    config.ensure_dirs()

    if fmt not in {"markdown", "json"}:
        err_console.print(f"[red]Invalid --format {fmt!r}[/red]; must be 'markdown' or 'json'")
        raise typer.Exit(code=2)
    if profile is not None and profile not in {"auto", "general", "academic", "applied", "mixed"}:
        err_console.print(f"[red]Invalid --profile {profile!r}[/red]")
        raise typer.Exit(code=2)
    if engine is not None and engine not in {"legacy", "verified"}:
        err_console.print(f"[red]Invalid --engine {engine!r}[/red]; must be legacy or verified")
        raise typer.Exit(code=2)

    path_override = _resolve_path_override(quick, deep, academic, url_source, applied)
    _apply_flag_overrides(
        config,
        max_iterations=max_iterations,
        max_depth=max_depth,
        max_papers=max_papers,
    )

    import asyncio
    import time

    t0 = time.monotonic()
    rich_reporter = RichProgressReporter(
        # `enabled=None` lets the reporter auto-disable when stdout is not a
        # TTY (piped to a file, captured by another process, run under a
        # test runner, etc.). `--quiet` ALWAYS disables the live panel
        # regardless of whether stdout is a TTY — so cron / CI users get a
        # pure log line instead of a flickering panel.
        enabled=False if quiet else None,
    )
    try:
        rich_reporter.start()
        run_kwargs: dict[str, Any] = {
            "path_override": path_override,
            "progress": rich_reporter,
            "run_id": run_id,
        }
        if profile is not None:
            run_kwargs["profile"] = profile
        if engine is not None:
            run_kwargs["engine"] = engine
        report = asyncio.run(
            run_research(
                query,
                config,
                **run_kwargs,
            )
        )
        # Mark the live panel done (green styling, "— done" title) before
        # we tear down. The agent itself has already sent a final `.phase()`
        # call so the last row will be the path's own "done" message.
        rich_reporter.complete()
    except KeyboardInterrupt:
        rich_reporter.complete()
        err_console.print("[yellow]Interrupted.[/yellow]")
        raise typer.Exit(code=130)
    except Exception as e:
        rich_reporter.complete()
        if verbose:
            err_console.print(RichTraceback())
        else:
            err_console.print(f"[red]Error:[/red] {type(e).__name__}: {e}")
        raise typer.Exit(code=1)
    finally:
        # Belt-and-braces: ensure the Live panel is stopped even on the
        # happy path (complete() is a no-op if already stopped).
        rich_reporter.stop()

    # Render final output
    if fmt == "markdown":
        rendered = render_report_markdown(report, config.output)
    else:
        rendered = render_report_json(report)

    if out is None:
        console.print(rendered)
    else:
        Path(out).write_text(rendered, encoding="utf-8")
        console.print(f"[green]Wrote[/green] {out}")

    # BibTeX graph dump (academic mode)
    if dump_graph is not None:
        bib = render_report_bibtex(report)
        if bib:
            Path(dump_graph).write_text(bib, encoding="utf-8")
            console.print(f"[green]Wrote citation graph[/green] {dump_graph}")
        else:
            console.print(
                f"[yellow]No citation graph found in report; nothing to dump to {dump_graph}[/yellow]"
            )

    # Citations JSON dump (any path mode)
    if cite_path is not None:
        cits_json = render_report_citations_json(report)
        if cits_json.strip() != "[]":
            Path(cite_path).write_text(cits_json, encoding="utf-8")
            console.print(f"[green]Wrote citations[/green] {cite_path}")
        else:
            console.print(
                f"[yellow]No citations in report; wrote empty JSON array to {cite_path}[/yellow]"
            )
            Path(cite_path).write_text(cits_json, encoding="utf-8")

    # Glossary JSON dump
    if glossary_out is not None and report.glossary_entries:
        glossary_data = [
            {
                "term": e.term,
                "term_canonical": e.term_canonical,
                "kind": e.kind,
                "short_def": e.short_def,
                "long_def": e.long_def,
                "acronym_expansion": e.acronym_expansion,
                "related_terms": json.loads(e.related_terms) if e.related_terms else [],
                "domain_tags": json.loads(e.domain_tags) if e.domain_tags else [],
                "confidence": e.confidence,
            }
            for e in report.glossary_entries
        ]
        Path(glossary_out).write_text(
            json.dumps(glossary_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        console.print(f"[green]Wrote {len(glossary_data)} glossary entries[/green] {glossary_out}")

    elapsed = time.monotonic() - t0
    mins, secs = divmod(int(elapsed), 60)
    err_console.print(
        f"[bold green]Done.[/bold green] "
        f"path=[bold]{report.path}[/bold]  "
        f"iterations={report.iterations}  "
        f"citations={len(report.citations)}  "
        f"time={mins}m{secs:02d}s"
    )


def _apply_flag_overrides(
    config: AgentTopConfig,
    *,
    max_iterations: int | None,
    max_depth: int | None,
    max_papers: int | None,
) -> None:
    """Patch `config` in-place with CLI flag values when provided.

    Each flag overrides the corresponding YAML knob for the duration of this
    single CLI invocation. `None` means "user didn't pass the flag" — leave
    the YAML default intact.

    Validation:
      - max_iterations must be >= 1
      - max_depth must be >= 0 (0 = no recursion; analyze seeds only)
      - max_papers must be >= 1
    Bad values print a friendly error and exit(2).
    """
    if max_iterations is not None:
        if max_iterations < 1:
            err_console.print(f"[red]Invalid --max-iterations {max_iterations}[/red]; must be >= 1")
            raise typer.Exit(code=2)
        config.agent.max_iterations = max_iterations
    if max_depth is not None:
        if max_depth < 0:
            err_console.print(
                f"[red]Invalid --max-depth {max_depth}[/red]; must be >= 0 (0 = no recursion)"
            )
            raise typer.Exit(code=2)
        config.academic.max_depth = max_depth
    if max_papers is not None:
        if max_papers < 1:
            err_console.print(f"[red]Invalid --max-papers {max_papers}[/red]; must be >= 1")
            raise typer.Exit(code=2)
        config.academic.max_papers = max_papers


if __name__ == "__main__":
    app()
