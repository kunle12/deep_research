"""AgentConfig — the strict pydantic schema for config.yaml.

Resolved at startup; never mutated. All env-var bindings happen here.
"""

from __future__ import annotations

import contextlib
import logging
import os
from enum import Enum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

logger = logging.getLogger(__name__)


def _env(name: str, default: str | None = None) -> str | None:
    """Read an env var, returning default if unset or empty."""
    v = os.environ.get(name, "")
    return v if v else default


class LLMRole(str, Enum):
    """Task roles used to route LLM calls when a secondary endpoint is configured.

    Vision-bearing calls never consult this routing table — they always stay on
    the primary (vision-capable) endpoint."""

    CLASSIFIER = "classifier"  # query routing / clarification judgement
    PLANNER = "planner"  # sub-question decomposition, search-term generation
    RESEARCHER = "researcher"  # tool loop: query generation + in-research judgement
    CRITIC = "critic"  # coverage judgement, gap detection, paper selection
    ANALYSIS = "analysis"  # text-only source/paper analysis, synthesis, scoring
    WRITER = "writer"  # final report synthesis
    POST = "post"  # glossary, auto-tag, library merge, titles


class SecondaryLLMConfig(BaseModel):
    """Optional secondary LLM endpoint for text reasoning tasks.

    When present (and `enabled`), text-role calls route here while any call
    carrying images stays on the primary endpoint — so this model does NOT
    need vision capability. Omit entirely to run everything on the primary.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    base_url: str = "http://localhost:8001/v1"
    api_key: str = "llama.cpp"
    model: str = "qwen3.5-122b"
    max_context_tokens: int = 131072
    timeout_s: int = 240
    # Which text roles route to this endpoint. None = all text roles.
    roles: list[LLMRole] | None = None

    @model_validator(mode="after")
    def _apply_env_overrides(self) -> SecondaryLLMConfig:
        if v := os.environ.get("DEEP_RESEARCH_LLM_SECONDARY_BASE_URL"):
            self.base_url = v
        if v := os.environ.get("DEEP_RESEARCH_LLM_SECONDARY_API_KEY"):
            self.api_key = v
        if v := os.environ.get("DEEP_RESEARCH_LLM_SECONDARY_MODEL"):
            self.model = v
        return self


class LLMConfig(BaseModel):
    """LLM endpoint config. Each field may be overridden by an env var of the
    same name prefixed with `DEEP_RESEARCH_LLM_` (e.g.
    `DEEP_RESEARCH_LLM_BASE_URL`), or by `OPENAI_BASE_URL` / `OPENAI_API_KEY`
    for compatibility with the standard OpenAI SDK convention."""

    model_config = ConfigDict(extra="forbid")

    base_url: str = "http://localhost:8000/v1"
    api_key: str = "llama.cpp"
    text_model: str = "qwen3.5-122b"
    vision_model: str = "qwen3.5-122b"
    max_context_tokens: int = 131072
    timeout_s: int = 240
    # Process-wide in-flight LLM request cap, enforced at the client boundary.
    max_concurrent_requests: int = Field(default=2, ge=1)
    # SDK-level retries for the primary endpoint. Secondary is fixed at 0.
    max_retries: int = Field(default=2, ge=0)
    # Optional: separate api key for vision calls (some endpoints require this)
    vision_api_key: str | None = None
    # Optional secondary (typically text-only) LLM for reasoning tasks; see
    # SecondaryLLMConfig and llm/router.py. None = single-endpoint mode.
    secondary: SecondaryLLMConfig | None = None

    @model_validator(mode="after")
    def _apply_env_overrides(self) -> LLMConfig:
        # Precedence (low to high): default, yaml, provider-specific env, then
        # the standard OPENAI_* fallback ONLY when the provider-specific env is
        # unset. An ambient OPENAI_API_KEY must not override a project key.
        if (v := os.environ.get("DEEP_RESEARCH_LLM_BASE_URL")) or (v := os.environ.get("OPENAI_BASE_URL")):
            self.base_url = v
        if (v := os.environ.get("DEEP_RESEARCH_LLM_API_KEY")) or (v := os.environ.get("OPENAI_API_KEY")):
            self.api_key = v
        if v := os.environ.get("DEEP_RESEARCH_LLM_TEXT_MODEL"):
            self.text_model = v
        if v := os.environ.get("DEEP_RESEARCH_LLM_VISION_MODEL"):
            self.vision_model = v
        # Enable the secondary endpoint purely from env vars when no YAML
        # `secondary:` block is present (its own validator applies the env
        # overrides). Without this, setting only the env vars silently did
        # nothing because `secondary` stayed None.
        if self.secondary is None and any(
            os.environ.get(k)
            for k in (
                "DEEP_RESEARCH_LLM_SECONDARY_BASE_URL",
                "DEEP_RESEARCH_LLM_SECONDARY_API_KEY",
                "DEEP_RESEARCH_LLM_SECONDARY_MODEL",
            )
        ):
            self.secondary = SecondaryLLMConfig()
        return self

    @property
    def secondary_enabled(self) -> bool:
        return self.secondary is not None and self.secondary.enabled


class ClassifierConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    force_path: Literal["quick", "deep", "academic", "url_source", "applied"] | None = None


class AgentConfig(BaseModel):
    """Top-level agent execution knobs."""

    model_config = ConfigDict(extra="forbid")

    max_iterations: int = Field(default=3, ge=1)
    max_subquestions: int = Field(default=6, ge=1)
    max_concurrent_tools: int = Field(default=8, ge=1)
    researcher_timeout_s: float = Field(default=3600, gt=0)
    # The tool-loop turn budget must fit the wall-clock budget:
    #   researcher_max_turns * config.llm.timeout_s
    #   must stay comfortably below researcher_timeout_s, leaving headroom
    #   for tool I/O (per-call `tool_timeout_s`) per turn. With defaults
    #   12 * 240s = 2880s < 3600s, leaving ~720s of headroom for tool calls.
    researcher_max_turns: int = Field(default=12, ge=1)
    # Hard per-tool-call timeout applied by ToolRegistry.call. Prevents a
    # single slow tool (hung fetch_page, browser_navigate on a JS-heavy page)
    # from monopolising the researcher's overall time budget. Set to 0 to
    # disable the per-call guard entirely (tools may then run until the
    # researcher's own wall-clock timeout).
    tool_timeout_s: float = 300.0
    max_refinement_depth: int = 2
    max_refinement_per_researcher: int = 3
    max_total_refinements_per_iteration: int = 6
    # How many times a sub-question may fail (timeout / error) before it is
    # forcibly marked "covered" with an empty draft to prevent infinite loops.
    max_subquestion_retries: int = Field(default=3, ge=0)
    # Upper bound on the citations one researcher may return, so a chatty
    # model cannot flood the final bibliography. The researcher prompt asks
    # for 3-8 sources per sub-question.
    max_citations_per_researcher: int = 10
    # Dedicated pre-writer evidence extraction pass: turns drafts into an
    # atomic claim/quote/stance table for the writer. Disable to save one LLM
    # call per deep run.
    evidence_pass: bool = True
    evidence_max_items: int = 60
    # Deep-mode paper deep-analysis: the critic selects a small set of arxiv
    # papers for full PDF analysis (download -> extract -> render -> analyze).
    # Set deep_analysis_max_papers to 0 to disable the feature entirely.
    deep_analysis_max_papers: int = 3
    # Drop critic proposals below this priority (0..1).
    deep_analysis_min_priority: float = 0.6
    # Parallel downloads/analyses in the deep-analysis pass.
    deep_analysis_concurrency: int = Field(default=2, ge=1)
    # Per-paper wall-clock cap: worst-case download+extract+render plus LLM
    # calls on vision runs can exceed 600s, so default is 900s.
    deep_analysis_timeout_s: float = Field(default=900.0, gt=0)
    # Reuse prior analyze_paper results from the personal library instead of
    # re-running the LLM analysis for papers already analyzed.
    deep_analysis_use_library_cache: bool = True
    # 0..1 — relevance gate for critic-selected deep-path papers. A paper whose
    # LLM-scored `relevance_score` is below this is treated as off-topic: it is
    # NOT stored in `state.deep_analyses` and NOT archived to the personal
    # library. Lower than academic.key_reference_threshold because deep mode is
    # broad multi-source coverage, not a focused literature review.
    deep_analysis_relevance_threshold: float = 0.5
    classifier: ClassifierConfig = Field(default_factory=ClassifierConfig)


class TavilyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key_env: str = "TAVILY_API_KEY"
    search_depth: Literal["basic", "advanced"] = "basic"
    max_results: int = 10
    rate_limit_retries: int = 2  # retries on 429 before falling back
    max_calls_per_session: int | None = (
        None  # None = unlimited; set to switch to SearXNG proactively
    )


class SearXNGConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = "http://localhost:8080/search"
    fetch_format: str = "json"
    max_results: int = 10


class FirecrawlConfig(BaseModel):
    """Firecrawl cloud search (https://firecrawl.dev) — second-priority backend.

    Costs 2 credits per 10 results; free keys ship 1,000 credits, so set
    ``max_calls_per_session`` to cap spend per run.
    """

    model_config = ConfigDict(extra="forbid")

    api_key_env: str = "FIRECRAWL_API_KEY"
    endpoint: str = "https://api.firecrawl.dev/v2/search"
    timeout_s: float = 30.0
    rate_limit_retries: int = 2  # retries on 429/408/5xx before falling back
    max_calls_per_session: int | None = (
        None  # None = unlimited; set to switch to the next backend proactively
    )


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary: Literal["tavily", "searxng", "firecrawl"] = "tavily"
    fallback_chain: list[Literal["tavily", "searxng", "firecrawl"]] = Field(
        default_factory=lambda: ["firecrawl", "searxng"]
    )
    tavily: TavilyConfig = Field(default_factory=TavilyConfig)
    searxng: SearXNGConfig = Field(default_factory=SearXNGConfig)
    firecrawl: FirecrawlConfig = Field(default_factory=FirecrawlConfig)

    def resolve_tavily_key(self) -> str | None:
        return _env(self.tavily.api_key_env)

    def resolve_firecrawl_key(self) -> str | None:
        return _env(self.firecrawl.api_key_env)


class BrowserConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    mcp_command: str = "npx"
    mcp_args: list[str] = Field(
        default_factory=lambda: ["-y", "@playwright/mcp@latest", "--headless"]
    )
    transport: Literal["stdio", "http"] = "stdio"
    mcp_url: str | None = None  # only when transport == "http"
    # Fail-closed default: browser navigation must be explicitly enabled by the
    # operator. The external Playwright MCP server cannot enforce the shared
    # request-level URL policy for page-initiated subresources/redirects; the
    # static blocked_origins list below is defense-in-depth, not a boundary.
    allow_navigation: bool = False
    # Defense-in-depth origin blocklist passed to Playwright MCP. This is not a
    # complete network security boundary (redirects/subresources still need
    # the initial URL policy), but blocks obvious loopback/metadata origins.
    blocked_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:*",
            "http://127.0.0.1:*",
            "http://[::1]:*",
            "http://169.254.169.254:*",
        ]
    )


class ArxivConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_results_per_query: int = 15
    download_pdfs: bool = True
    pdf_cache_dir: str = "./.cache/arxiv_pdfs"
    concurrency: int = 2  # global semaphore around arxiv calls (3s rate limit)
    request_delay_s: float = 3.0
    # Transient transport/rate-limit failures (HTTP 429, 5xx) are retried with
    # exponential backoff so a temporary rate limit is not silently misread as
    # "no matching papers". Retries apply on top of request_delay_s spacing.
    retry_attempts: int = 3
    retry_backoff_s: float = 2.0


class RedditConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    client_id_env: str = "REDDIT_CLIENT_ID"
    client_secret_env: str = "REDDIT_CLIENT_SECRET"
    user_agent: str = "deep_research_bot/0.1"
    max_results_per_query: int = 25


class ScholarSerperConfig(BaseModel):
    """Serper API (https://serper.dev) — paid Scholar backend, primary."""

    model_config = ConfigDict(extra="forbid")

    api_key_env: str = "SERPER_API_KEY"
    endpoint: str = "https://google.serper.dev/scholar"
    timeout_s: int = 30
    max_calls_per_session: int | None = (
        None  # None = unlimited; set to switch to SearXNG proactively
    )


class ScholarSearXNGConfig(BaseModel):
    """SearXNG fallback: requires the `scholar` engine enabled on the instance."""

    model_config = ConfigDict(extra="forbid")

    url: str = "http://localhost:8080/search"
    timeout_s: int = 30


class ScholarConfig(BaseModel):
    """Google Scholar discovery backend for the academic path.

    Disabled by default. To enable: set `scholar.enabled: true` and either
    `export SERPER_API_KEY=...` (primary) or point `scholar.searxng.url` at a
    SearXNG instance with the `scholar` engine enabled (fallback), and add
    `"scholar"` to `academic.seed_backends`.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    primary: Literal["serper", "searxng"] = "serper"
    fallback_chain: list[Literal["serper", "searxng"]] = Field(default_factory=lambda: ["searxng"])
    serper: ScholarSerperConfig = Field(default_factory=ScholarSerperConfig)
    searxng: ScholarSearXNGConfig = Field(default_factory=ScholarSearXNGConfig)

    max_results_per_query: int = 10
    concurrency: int = 2  # global rate-limit semaphore
    request_delay_s: float = 1.0  # spacing between calls (Serper ~1 rps)
    # When True, parse the free-PDF side link from each hit and store on Citation.pdf_url
    include_pdf_links: bool = True
    # Optional year window — Serper `tbs=qdr:yYYYY..yYYYY`; SearXNG `time_range` heuristic
    year_from: int | None = None
    year_to: int | None = None
    # Cost guardrail: skip Scholar when arxiv seeds already returned >= this many hits.
    # None = always call Scholar regardless of arxiv hit count (default).
    skip_if_arxiv_hits_ge: int | None = None

    def resolve_serper_key(self) -> str | None:
        return _env(self.serper.api_key_env)


class PdfVisionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    renderer: Literal["pdf2image"] = "pdf2image"
    poppler_path: str | None = None  # None = system PATH
    render_dpi: int = 150
    max_dim: int = 1024  # longest side in px after downscale
    jpeg_quality: int = 80
    text_extract_first: bool = True  # also run text extraction alongside vision
    # Canonical roots from which PDF tools may read files. Cache/library roots
    # are added by build_tool_registry; extra roots are explicit config.
    allowed_pdf_roots: list[str] = Field(default_factory=list)
    max_pdf_bytes: int = Field(default=50 * 1024 * 1024, ge=1024)
    max_render_pages: int = Field(default=50, ge=1, le=200)


class FetchPageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    cache_dir: str = "./.cache/pages"
    # 24h keeps volatile news/current-events pages from becoming week-old
    # evidence by default; callers can request a fresh bypass explicitly.
    cache_ttl_hours: int = Field(default=24, ge=1)
    user_agent: str = "DeepResearchBot/0.1 (+https://example.com)"
    request_timeout_s: int = 30
    # If trafilatura extraction returns fewer chars than this, auto-try browser MCP
    min_content_chars_for_browser_fallback: int = 500
    # How long a blocked verdict (bot detection / 4xx / 5xx) is remembered per
    # URL, so a blocked page is not re-fetched repeatedly within a run.
    blocked_cache_ttl_s: int = 3600
    # When a page is blocked (bot detection / HTTP error), retry it through the
    # Wayback Machine's latest snapshot before declaring it unavailable.
    archive_org_fallback: bool = True
    # Firecrawl scrape rescue for bot-blocked pages (1 credit/page), tried
    # BEFORE the Wayback fallback. Requires search.firecrawl.api_key_env to be
    # set; skipped silently otherwise. PDF URLs and 404s are never rescued.
    firecrawl_rescue: bool = False
    firecrawl_rescue_endpoint: str = "https://api.firecrawl.dev/v2/scrape"
    firecrawl_rescue_timeout_s: int = 60
    # Credit cap per run: after this many rescue attempts, fall straight to
    # Wayback for the rest of the session.
    firecrawl_rescue_max_per_session: int = 20


class CacheConfig(BaseModel):
    """Deprecated: kept for backward compat. The diskcache_dir is only used
    for directory creation; the config object is otherwise unused."""

    model_config = ConfigDict(extra="forbid")

    diskcache_dir: str = "./.cache/misc"


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["markdown", "json"] = "markdown"
    include_citations_bibliography: bool = True


class AcademicConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    mode: Literal["flat", "recursive"] = "recursive"
    max_depth: int = 2
    max_papers: int = 15
    concurrency: int = 3  # parallel paper processing
    # 0..1 — LLM-scored relevance gate. Papers the analyzer scores below this
    # are treated as off-topic: excluded from the synthesis digest, the
    # bibliography, and recursive reference mining (prevents topic drift).
    key_reference_threshold: float = 0.7
    # Batch LLM pre-gate on seed candidates (title + abstract) before any
    # PDF download / full analysis. Stops clearly off-topic keyword-overlap
    # papers from consuming max_papers slots, compute, or library storage.
    seed_relevance_gate: bool = True
    # Seeds scored below this (0..1) are dropped by the pre-gate.
    seed_relevance_threshold: float = 0.7
    always_extract_text: bool = True
    seed_count: int = 5
    output_citation_graph: bool = True
    citation_graph_formats: list[Literal["bibtex", "json"]] = Field(
        default_factory=lambda: ["bibtex", "json"]
    )
    # Per-paper cap on how many of its references get recursed into
    max_key_references_to_recurse: int = 5
    # Which discovery backends engage in the academic path's seed phase.
    # Default ["arxiv"] preserves backward-compat; add "scholar" to also draw
    # seeds from Google Scholar (requires `scholar.enabled: true`).
    seed_backends: list[Literal["arxiv", "scholar"]] = Field(default_factory=lambda: ["arxiv"])


class BlogSearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    primary: Literal["tavily", "direct", "both"] = "tavily"
    use_domains_fallback: bool = True
    known_domains: list[str] | None = None  # None = use defaults in blog_search.py
    search_limit: int = 8
    concurrency: int = 8
    domain_fallback_per_domain_limit: int = 3
    domain_fallback_min_spacing_ms: int = 500
    cross_ref_arxiv: bool = True
    last_known_good_date: str = ""


class UrlSourceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    allowed_url_types: list[Literal["arxiv", "pdf", "html"]] = Field(
        default_factory=lambda: ["arxiv", "pdf", "html"]
    )
    fetch_pdf_size_limit_mb: int = 50
    fetch_html_size_limit_mb: int = 10
    head_probe_timeout_s: int = 8
    follow_up_trigger_phrases: list[str] = Field(default_factory=list)
    auto_follow_up: bool = False
    # If fetch_page returns fewer content chars than this for an HTML url, try browser
    min_content_chars_for_browser_fallback: int = 500
    # 0..1 — relevance gate for `add-source` (attach). A source whose
    # LLM-scored `relevance_score` to the target research's query is below
    # this is refused with `status: "skipped"` (unless attach is forced).
    attach_relevance_threshold: float = 0.4


class PDLStorageSQLiteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    wal_mode: bool = True
    busy_timeout_ms: int = 5000


class PDLStorageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["sqlite", "postgres"] = "sqlite"
    sqlite: PDLStorageSQLiteConfig = Field(default_factory=PDLStorageSQLiteConfig)
    postgres_dsn_env: str = "DEEP_RESEARCH_PG_DSN"
    # Multi-user runtime plumbing (docs/MULTI_USER_PLAN.md §4): the per-user
    # Postgres schema ("library_<user_id>"). Managed internally by the
    # job/CLI/microservice scoping helpers — do not set this in config.yaml.
    pg_schema: str = ""


class PDLAuthSMTPConfig(BaseModel):
    """Outbound SMTP for verification / password-reset emails."""

    model_config = ConfigDict(extra="forbid")

    host: str = ""
    port: int = 587
    use_starttls: bool = True
    username_env: str = "DEEP_RESEARCH_SMTP_USER"
    password_env: str = "DEEP_RESEARCH_SMTP_PASSWORD"
    from_address: str = ""


class PDLAuthSSOConfig(BaseModel):
    """Trusted-reverse-proxy SSO (the console's guard identity).

    When enabled, a request may assert its identity with ``header`` instead of
    a password cookie. The header is only honoured from ``trusted_proxies``
    (exact source IPs, e.g. the nginx host); a browser cannot forge it because
    nginx overwrites the header on the way in. Accounts are linked by
    normalized email and auto-provisioned on first sight (docs/MULTI_USER_PLAN
    §3: verified-email linking).

    ``required`` makes the header the only credential: cookie sessions and the
    password/registration endpoints are ignored, so a direct connection to the
    app port cannot bypass the console. Leave it false for a local fallback.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    header: str = "X-Auth-User"
    # Exact host strings compared with request.client.host. Empty => no source
    # is trusted and the header is ignored (fail closed).
    trusted_proxies: list[str] = Field(default_factory=list)
    auto_provision: bool = True
    required: bool = False
    # Where the SPA's account chip sends an SSO user ("Workspace").
    workspace_url: str = "/"


class PDLAuthConfig(BaseModel):
    """Library account/auth settings.

    `single_user` (default) preserves the legacy behavior exactly: no login
    wall, one library at `pdl.root_dir`. `multi_user` enables per-user
    libraries under `<root_dir>/users/<user_id>/`, migrates a legacy library
    into the owner's directory on first startup, and requires login.
    """

    model_config = ConfigDict(extra="forbid")

    mode: Literal["single_user", "multi_user"] = "single_user"
    # Owner identity used to provision/migrate the legacy library. Required
    # (non-empty) when mode is multi_user and a legacy library is migrated.
    owner_email: str = ""
    session_ttl_days: int = 30
    # open: anyone may register (and must verify their email); closed:
    # accounts are created out-of-band via the library CLI.
    registration: Literal["open", "closed"] = "open"
    smtp: PDLAuthSMTPConfig = Field(default_factory=PDLAuthSMTPConfig)
    sso: PDLAuthSSOConfig = Field(default_factory=PDLAuthSSOConfig)

    @model_validator(mode="after")
    def _validate_sso(self) -> PDLAuthConfig:
        """Fail closed on configurations that would silently weaken auth."""
        if self.sso.enabled:
            if self.mode != "multi_user":
                raise ValueError("pdl.auth.sso requires pdl.auth.mode: multi_user")
            if not self.sso.header.strip():
                raise ValueError("pdl.auth.sso.header must not be empty")
            # Normalize so " 192.168.0.1 " cannot silently fail the exact
            # source comparison at request time.
            self.sso.trusted_proxies = [p.strip() for p in self.sso.trusted_proxies if p.strip()]
            if not self.sso.trusted_proxies:
                raise ValueError("pdl.auth.sso.trusted_proxies must not be empty")
        if self.sso.required and not self.sso.enabled:
            raise ValueError("pdl.auth.sso.required requires pdl.auth.sso.enabled: true")
        return self


class PDLRefreshConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    stale_after_days_by_source_type: dict[str, int] = Field(
        default_factory=lambda: {
            "arxiv": 365,
            "blog": 30,
            "html": 14,
            "research_report": 0,
            "scholar": 365,
        }
    )
    refresh_concurrency: int = 4
    re_analyze_on_change: bool = True
    notify_on_change: list[str] = Field(default_factory=lambda: ["log"])


class PDLWebUIConfig(BaseModel):
    """Presentation settings for the bundled web UI.

    ``original`` is the project's default look. ``lcars`` opts into the
    private Kunle-workspace LCARS theme (light-first, self-hosted fonts) for
    deployments that integrate with that workspace.
    """

    model_config = ConfigDict(extra="forbid")

    theme: Literal["original", "lcars"] = "original"


class PDLConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    root_dir: str = ".deep_research_library"
    storage: PDLStorageConfig = Field(default_factory=PDLStorageConfig)
    refresh: PDLRefreshConfig = Field(default_factory=PDLRefreshConfig)
    auth: PDLAuthConfig = Field(default_factory=PDLAuthConfig)
    webui: PDLWebUIConfig = Field(default_factory=PDLWebUIConfig)
    # Opt-in: after each run, download + archive PDFs for citations that carry
    # an arxiv_id so the web UI can serve local copies. Deep-path citations
    # reference arXiv papers without downloading them, so without this they
    # fall back to the upstream link.
    archive_cited_arxiv_pdfs: bool = False
    # Archive fetched HTML sources (blogs/web pages) as a rendered PDF when the
    # conversion is usable; otherwise fall back to a screenshot image. When both
    # fail, the fetched HTML text is stored as before.
    archive_html_as_pdf: bool = True
    archive_html_image_fallback: bool = True
    # Archive web/blog pages fetched during deep and academic research as
    # library artifacts (otherwise they live only as citations). Disable to
    # save storage / wall-clock time on HTML-heavy runs.
    archive_fetched_html: bool = True
    # Per-archive wall-clock budget for the render+image-fallback pipeline so a
    # slow weasyprint/browser step can never stall the researcher or run.
    archive_timeout_s: float = 120.0


class Ros2IntegrationConfig(BaseModel):
    """ROS 2 deep-research node settings.

    The web UI and CLI ignore this block; the `deep_research_ros` node reads it
    (or uses its ROS parameters as overrides). Defaults are safe for a local
    single-user deployment.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    node_id: str = "deep_research"
    config_path: str = "config.yaml"
    # Base URL of the library web UI. Keep the path prefix (e.g. /research) but
    # no trailing slash; the template appends the hash route.
    public_base_url: str = "http://127.0.0.1:8080"
    report_url_template: str = "{base}/#/report/{run_id}"
    max_concurrent_jobs: int = 2
    max_jobs_per_user: int = 1
    max_queue: int = 32
    quick_timeout_s: int = 180
    # 0 = no hard deadline; deep research can legitimately run for hours.
    job_timeout_s: int = 0
    # 0 = do not publish progress NodeStatus messages (Discord default).
    progress_interval_s: float = 0.0
    request_ttl_s: int = 3600
    auto_mode: bool = True
    # Paths that archive to the personal library. `quick`/`unclear` are omitted
    # on purpose: quick research returns the answer inline without a record.
    persist_paths: list[str] = Field(
        default_factory=lambda: ["deep", "academic", "applied", "url_source"]
    )


class IntegrationConfig(BaseModel):
    """Optional external-integration settings."""

    model_config = ConfigDict(extra="forbid")

    ros2: Ros2IntegrationConfig = Field(default_factory=Ros2IntegrationConfig)


class ScholarlyConfig(BaseModel):
    """Metadata-provider settings (OpenAlex + Crossref; optional enrichment)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    openalex_base_url: str = "https://api.openalex.org"
    crossref_base_url: str = "https://api.crossref.org"
    semantic_scholar_base_url: str = "https://api.semanticscholar.org/graph/v1"
    semantic_scholar_api_key_env: str = "SEMANTIC_SCHOLAR_API_KEY"
    timeout_s: float = Field(default=30.0, gt=0)
    max_results: int = Field(default=20, ge=1, le=100)
    cache_ttl_hours: int = Field(default=24, ge=1)
    mailto: str = ""


class ResearchConfig(BaseModel):
    """Evidence policy, engine rollout, budgets, and delegation concurrency."""

    model_config = ConfigDict(extra="forbid")

    profile: Literal["auto", "general", "academic", "applied", "mixed"] = "auto"
    engine: Literal["legacy", "verified"] = "legacy"
    max_parallel_subagents: int = Field(default=2, ge=1)
    planning_enabled: bool = True
    recon_enabled: bool = True
    recon_budget_fraction: float = Field(default=0.10, ge=0.0, le=0.5)
    max_recon_queries: int = Field(default=4, ge=0)
    max_recon_fetches: int = Field(default=2, ge=0)
    max_plan_versions: int = Field(default=3, ge=1)
    verification_enabled: bool = True
    strict_verification: bool = True
    repair_enabled: bool = True
    allow_unverified_draft: bool = False
    max_llm_calls: int = Field(default=40, ge=4)
    max_tool_calls: int = Field(default=80, ge=1)
    max_tokens: int = Field(default=400_000, ge=1)
    wall_clock_s: float = Field(default=1800.0, gt=0)
    max_paid_attempts: int = Field(default=40, ge=1)
    max_papers: int = Field(default=3, ge=0)
    max_subquestions: int = Field(default=12, ge=1)
    evidence_max_sources_per_round: int = Field(default=6, ge=1)
    max_verification_claims: int = Field(default=24, ge=1)
    min_independent_sources: dict[str, int] = Field(
        default_factory=lambda: {"general": 2, "academic": 2, "applied": 2, "mixed": 3}
    )
    lane_weights: dict[str, dict[str, float]] = Field(
        default_factory=lambda: {
            "general": {"authoritative": 0.45, "independent": 0.25, "context": 0.30},
            "academic": {"scholarly": 0.60, "independent": 0.25, "context": 0.15},
            "applied": {"official": 0.55, "practitioner": 0.25, "benchmarks": 0.20},
            "mixed": {"scholarly": 0.40, "official": 0.25, "independent": 0.20, "context": 0.15},
        }
    )
    checkpoint_dir: str = "./.cache/research_checkpoints"
    source_store_dir: str = "./.cache/research_sources"
    scholarly: ScholarlyConfig = Field(default_factory=ScholarlyConfig)


class AgentTopConfig(BaseModel):
    """Top-level config.yaml schema."""

    model_config = ConfigDict(extra="forbid")

    llm: LLMConfig = Field(default_factory=LLMConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    browser: BrowserConfig = Field(default_factory=BrowserConfig)
    arxiv: ArxivConfig = Field(default_factory=ArxivConfig)
    reddit: RedditConfig = Field(default_factory=RedditConfig)
    scholar: ScholarConfig = Field(default_factory=ScholarConfig)
    pdf_vision: PdfVisionConfig = Field(default_factory=PdfVisionConfig)
    fetch_page: FetchPageConfig = Field(default_factory=FetchPageConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    academic: AcademicConfig = Field(default_factory=AcademicConfig)
    url_source: UrlSourceConfig = Field(default_factory=UrlSourceConfig)
    blog_search: BlogSearchConfig = Field(default_factory=BlogSearchConfig)
    pdl: PDLConfig = Field(default_factory=PDLConfig)
    integration: IntegrationConfig = Field(default_factory=IntegrationConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)

    @model_validator(mode="after")
    def _validate_runtime_budgets(self) -> AgentTopConfig:
        # A researcher's worst-case LLM wall-clock must stay below its outer
        # timeout, otherwise the turn budget is unreachable and the researcher
        # is killed mid-work. Warn rather than reject so existing configs with
        # slightly over-budget values still load.
        llm_product = self.agent.researcher_max_turns * self.llm.timeout_s
        if llm_product > self.agent.researcher_timeout_s:
            logger.warning(
                "agent.researcher_max_turns (%d) x llm.timeout_s (%d) = %ds exceeds "
                "agent.researcher_timeout_s (%ds); the outer timeout may fire before "
                "the turn budget is exhausted",
                self.agent.researcher_max_turns,
                self.llm.timeout_s,
                llm_product,
                self.agent.researcher_timeout_s,
            )
        return self

    def ensure_dirs(self) -> None:
        """Create cache directories. Call explicitly at startup, not during config load."""
        for p in [
            self.arxiv.pdf_cache_dir,
            self.fetch_page.cache_dir,
            self.cache.diskcache_dir,
        ]:
            with contextlib.suppress(OSError):
                Path(p).mkdir(parents=True, exist_ok=True)

    @classmethod
    def load_yaml(cls, path: str | Path) -> AgentTopConfig:
        p = Path(path)
        if not p.exists():
            # Fall back to all defaults
            return cls()
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.model_validate(data)


__all__ = [
    "AcademicConfig",
    "AgentConfig",
    "AgentTopConfig",
    "ArxivConfig",
    "BlogSearchConfig",
    "BrowserConfig",
    "CacheConfig",
    "ClassifierConfig",
    "FetchPageConfig",
    "IntegrationConfig",
    "LLMConfig",
    "LLMRole",
    "OutputConfig",
    "PDLAuthConfig",
    "PDLConfig",
    "PdfVisionConfig",
    "RedditConfig",
    "ResearchConfig",
    "Ros2IntegrationConfig",
    "ScholarConfig",
    "ScholarSearXNGConfig",
    "ScholarSerperConfig",
    "ScholarlyConfig",
    "SearXNGConfig",
    "SearchConfig",
    "SecondaryLLMConfig",
    "TavilyConfig",
    "UrlSourceConfig",
]
