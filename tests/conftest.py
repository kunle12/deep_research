"""Pytest setup — fixtures shared across tests."""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest

import deep_research  # noqa: F401  (sys.path fixup before any fastapi/pydantic import)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def hermetic_test_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Keep unit tests deterministic and prevent workspace/network mutation.

    Loopback sockets remain allowed for local ASGI/unit test servers. External
    sockets and DNS are rejected so an ambient key or endpoint cannot turn a
    unit test into a live run.
    """
    import deep_research.checkpoint as checkpoint

    monkeypatch.setattr(checkpoint, "_CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setenv("DEEP_RESEARCH_HERMETIC_TESTS", "1")
    for key in (
        "TAVILY_API_KEY",
        "FIRECRAWL_API_KEY",
        "SERPER_API_KEY",
        "SEMANTIC_SCHOLAR_API_KEY",
        "OPENAI_API_KEY",
        "DEEP_RESEARCH_LLM_API_KEY",
        "DEEP_RESEARCH_LLM_SECONDARY_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_getaddrinfo = socket.getaddrinfo

    def _is_loopback(address) -> bool:
        try:
            host = str(address[0])
            return host in {"127.0.0.1", "::1", "localhost"} or host.startswith("127.")
        except Exception:
            return False

    def guarded_connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(address):
            raise OSError("network disabled in hermetic unit tests")
        return original_connect(self, address)

    def guarded_connect_ex(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(address):
            return errno.ENETUNREACH
        return original_connect_ex(self, address)

    def guarded_getaddrinfo(host, *args, **kwargs):
        text = str(host)
        if text in {"127.0.0.1", "::1", "localhost"} or text.startswith("127."):
            return original_getaddrinfo(host, *args, **kwargs)
        # Policy validation resolves test hostnames to a public documentation
        # address. Actual non-loopback connects remain blocked above, so respx
        # tests can exercise URL policy without gaining network access.
        if "family" in kwargs:
            family = kwargs["family"]
        elif len(args) >= 2:
            family = args[1]
        else:
            family = socket.AF_UNSPEC
        if family == socket.AF_INET6:
            return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2001:4860:4860::8888", 443, 0, 0))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    import errno

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    yield

# Load .env.local EXPLICITLY only when a test requests network via
# `requires_tavily` / `requires_firecrawl` / `requires_llm_endpoint` fixtures,
# so unit tests stay deterministic.
_ENV_LOCAL_PATH = Path(__file__).resolve().parents[1] / ".env.local"
_ENV_DOTLOCAL_LOADED = False


def _load_env_dotlocal_once() -> None:
    global _ENV_DOTLOCAL_LOADED
    if _ENV_DOTLOCAL_LOADED:
        return
    _ENV_DOTLOCAL_LOADED = True
    if not _ENV_LOCAL_PATH.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(_ENV_LOCAL_PATH, override=False)
    except ImportError:
        pass


def _has_tavily_key() -> bool:
    return bool(os.environ.get("TAVILY_API_KEY", "").strip())


def _has_firecrawl_key() -> bool:
    return bool(os.environ.get("FIRECRAWL_API_KEY", "").strip())


def _has_llm_endpoint() -> bool:
    return bool(os.environ.get("OPENAI_BASE_URL") or os.environ.get("LLM_BASE_URL"))


# Skips for tests that require network access
@pytest.fixture
def requires_tavily():
    _load_env_dotlocal_once()
    if os.environ.get("DEEP_RESEARCH_HERMETIC_TESTS") == "1":
        pytest.skip("hermetic unit suite: live tests run separately")
    if not _has_tavily_key():
        pytest.skip("TAVILY_API_KEY unset; skipping real-Tavily test")


@pytest.fixture
def requires_firecrawl():
    _load_env_dotlocal_once()
    if os.environ.get("DEEP_RESEARCH_HERMETIC_TESTS") == "1":
        pytest.skip("hermetic unit suite: live tests run separately")
    if not _has_firecrawl_key():
        pytest.skip("FIRECRAWL_API_KEY unset; skipping real-Firecrawl test")


@pytest.fixture
def requires_llm_endpoint():
    _load_env_dotlocal_once()
    if os.environ.get("DEEP_RESEARCH_HERMETIC_TESTS") == "1":
        pytest.skip("hermetic unit suite: live tests run separately")
    if not _has_llm_endpoint():
        pytest.skip("LLM endpoint env unset; skipping real-LLM test")


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def sample_markdown_query() -> str:
    return "Survey recent advances in RLHF for large language models"


@pytest.fixture
def sample_quick_query() -> str:
    return "What is the capital of France?"


@pytest.fixture
def sample_arxiv_url() -> str:
    return "https://arxiv.org/abs/2401.12345"


@pytest.fixture
def sample_blog_url() -> str:
    return "https://blog.example.com/post"


@pytest.fixture
def sample_pdf_url() -> str:
    return "https://example.com/paper.pdf"
