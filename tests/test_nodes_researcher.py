"""Dedicated unit tests for `nodes.researcher.research` (P3).

Covers:
  - Happy path: run_with_tools loop, JSON answer+citations parsing
  - _hint_blurb: tool_hint routing logic (arxiv, reddit, browser-required, general-web)
  - _parse_final_assistant: JSON parse, fallback to raw markdown
  - ToolRegistry integration edge cases
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deep_research.config import AgentTopConfig
from deep_research.library.writer import LibraryWriter
from deep_research.llm.tool_loop import ToolRegistry, ToolResult
from deep_research.nodes.researcher import (
    _BlockedTrackingScopedRegistry,
    _hint_blurb,
    _parse_final_assistant,
    research,
)
from deep_research.state import SubQuestion

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sub_q(question: str = "test question", tool_hint: str = "general-web") -> SubQuestion:
    return SubQuestion(id="sq1", question=question, tool_hint=tool_hint, rationale="test")


class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content
        self.tool_calls = None


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.choices = [_FakeChoice(content)]


def _fake_client_always(content: str) -> MagicMock:
    """Return a client whose `create` always returns the same response."""
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_FakeResponse(content))
    return client


# ---------------------------------------------------------------------------
# _hint_blurb
# ---------------------------------------------------------------------------


class TestHintBlurb:
    def test_general_web_returns_empty(self) -> None:
        assert _hint_blurb("general-web", ["web_search"]) == ""

    def test_arxiv_with_tool_available(self) -> None:
        out = _hint_blurb("arxiv", ["arxiv_search", "web_search"])
        assert "arxiv_search" in out

    def test_arxiv_without_tool_returns_empty(self) -> None:
        assert _hint_blurb("arxiv", ["web_search"]) == ""

    def test_reddit_with_tool_available(self) -> None:
        out = _hint_blurb("reddit", ["reddit_search", "web_search"])
        assert "Reddit" in out

    def test_reddit_without_tool_returns_empty(self) -> None:
        assert _hint_blurb("reddit", ["web_search"]) == ""

    def test_browser_required_with_tool(self) -> None:
        out = _hint_blurb("browser-required", ["browser_navigate"])
        assert "browser_navigate" in out

    def test_browser_required_without_tool_returns_empty(self) -> None:
        assert _hint_blurb("browser-required", ["web_search"]) == ""

    def test_empty_hint_returns_empty(self) -> None:
        assert _hint_blurb("", ["web_search"]) == ""


# ---------------------------------------------------------------------------
# Image-producing tool guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scoped_registry_blocks_hidden_image_tool_by_name() -> None:
    """Hiding the schema must not allow a model to call the tool anyway."""
    called = {"value": False}
    parent = ToolRegistry()

    async def _fake(**_: Any) -> ToolResult:
        called["value"] = True
        return ToolResult(content="data:image/jpeg;base64,AAAA")

    parent.register(
        "pdf_render_pages",
        _fake,
        {"description": "render", "parameters": {"type": "object", "properties": {}}},
    )
    scoped = _BlockedTrackingScopedRegistry(parent, [])
    res = await scoped.call("pdf_render_pages", {})
    assert res.error is not None
    assert "unavailable" in res.error
    assert called["value"] is False


# ---------------------------------------------------------------------------
# _parse_final_assistant
# ---------------------------------------------------------------------------


class TestParseFinalAssistant:
    def test_valid_json_with_citations(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "answer": "Paris is the capital.",
                        "citations": [
                            {
                                "url": "https://a",
                                "title": "A",
                                "snippet": "s",
                                "confidence_score": 0.9,
                            },
                            {"url": "https://b", "title": "B", "snippet": "s2"},
                        ],
                    }
                ),
            },
        ]
        answer, cites = _parse_final_assistant(messages)
        assert "Paris" in answer
        assert len(cites) == 2
        assert cites[0].url == "https://a"
        assert cites[0].confidence_score == 0.9

    def test_valid_json_no_citations(self) -> None:
        messages = [
            {"role": "assistant", "content": json.dumps({"answer": "just text", "citations": []})},
        ]
        answer, cites = _parse_final_assistant(messages)
        assert answer == "just text"
        assert cites == []

    def test_drops_citation_without_url(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "answer": "text",
                        "citations": [{"title": "no url"}],
                    }
                ),
            },
        ]
        _, cites = _parse_final_assistant(messages)
        assert cites == []

    def test_invalid_json_returns_raw_content(self) -> None:
        messages = [
            {"role": "assistant", "content": "plain markdown answer"},
        ]
        answer, cites = _parse_final_assistant(messages)
        assert answer == "plain markdown answer"
        assert cites == []

    def test_no_assistant_messages_returns_empty_answer(self) -> None:
        messages = [{"role": "user", "content": "hello"}]
        answer, cites = _parse_final_assistant(messages)
        assert "(no answer synthesized)" in answer
        assert cites == []

    def test_last_assistant_wins(self) -> None:
        messages = [
            {"role": "assistant", "content": "first"},
            {"role": "user", "content": "tool result"},
            {"role": "assistant", "content": json.dumps({"answer": "final", "citations": []})},
        ]
        answer, _ = _parse_final_assistant(messages)
        assert answer == "final"

    def test_empty_assistant_content_skipped(self) -> None:
        messages = [
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": json.dumps({"answer": "real", "citations": []})},
        ]
        answer, _ = _parse_final_assistant(messages)
        assert answer == "real"


# ---------------------------------------------------------------------------
# research() integration
# ---------------------------------------------------------------------------


class TestResearch:
    @pytest.mark.asyncio
    async def test_happy_path(self) -> None:
        payload = json.dumps({"answer": "found results", "citations": []})
        client = _fake_client_always(payload)

        reg = ToolRegistry()
        answer, cites, refs, _blocked = await research(_sub_q(), client, "m", reg)
        assert "found results" in answer
        assert cites == []
        assert refs == []

    @pytest.mark.asyncio
    async def test_parses_citations_from_final_message(self) -> None:
        payload = json.dumps(
            {
                "answer": "answer with refs",
                "citations": [
                    {
                        "url": "https://ref",
                        "title": "ref",
                        "snippet": "snip",
                        "confidence_score": 0.8,
                    }
                ],
            }
        )
        client = _fake_client_always(payload)

        reg = ToolRegistry()
        _, cites, _, _ = await research(_sub_q(), client, "m", reg)
        # Parsing still reads the JSON, but a model-listed URL with no matching
        # tool-returned candidate is not provenance and is dropped.
        assert cites == []

    @pytest.mark.asyncio
    async def test_non_json_fallback(self) -> None:
        client = _fake_client_always("plain text answer")
        reg = ToolRegistry()
        answer, cites, _, _ = await research(_sub_q(), client, "m", reg)
        assert "plain text answer" in answer
        assert cites == []

    @pytest.mark.asyncio
    async def test_hint_blurb_prepended_when_applicable(self) -> None:
        """Verify the hint blurb is included when tool_hint matches available tools."""
        captured: list[dict] = []

        async def _capture(**kwargs: Any) -> _FakeResponse:
            captured.append(kwargs)
            return _FakeResponse(json.dumps({"answer": "done", "citations": []}))

        client = MagicMock()
        client.chat.completions.create = AsyncMock(side_effect=_capture)

        reg = ToolRegistry()

        async def _dummy(**kw: Any) -> Any:
            from deep_research.llm.tool_loop import ToolResult

            return ToolResult(content="ok")

        reg.register("arxiv_search", _dummy, {"type": "function", "name": "arxiv_search"})
        sq = _sub_q(question="arxiv question", tool_hint="arxiv")
        await research(sq, client, "m", reg)

        msgs = captured[0]["messages"]
        user_content = msgs[1]["content"]
        assert "arxiv_search" in user_content  # hint blurb was prepended

    @pytest.mark.asyncio
    async def test_no_hint_for_general_web(self) -> None:
        captured: list[dict] = []

        async def _capture(**kwargs: Any) -> _FakeResponse:
            captured.append(kwargs)
            return _FakeResponse(json.dumps({"answer": "done", "citations": []}))

        client = MagicMock()
        client.chat.completions.create = AsyncMock(side_effect=_capture)

        reg = ToolRegistry()
        sq = _sub_q(question="general question")
        await research(sq, client, "m", reg)

        msgs = captured[0]["messages"]
        user_content = msgs[1]["content"]
        # No hint blurb for general-web
        assert "Hint:" not in user_content


# ---------------------------------------------------------------------------
# Citation gating + turn-budget truncation
# ---------------------------------------------------------------------------


class _FakeFunction:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, name: str = "web_search", arguments: str = "{}") -> None:
        self.id = "call_1"
        self.type = "function"
        self.function = _FakeFunction(name, arguments)


class _FakeToolMessage:
    def __init__(self, calls: list[_FakeToolCall]) -> None:
        self.content = None
        self.tool_calls = calls


class _FakeToolChoice:
    def __init__(self, calls: list[_FakeToolCall]) -> None:
        self.message = _FakeToolMessage(calls)


class _FakeToolResponse:
    def __init__(self, calls: list[_FakeToolCall]) -> None:
        self.choices = [_FakeToolChoice(calls)]


class TestCitationGating:
    @pytest.mark.asyncio
    async def test_drops_unreferenced_tool_citations(self) -> None:
        """Search-hit citations the answer never references must be dropped."""
        from deep_research.llm.tool_loop import ToolResult
        from deep_research.state import Citation

        async def _web_search(**kw: Any) -> ToolResult:
            return ToolResult(
                content="results",
                citations=[
                    Citation(
                        url="https://used",
                        title="Used",
                        snippet="s",
                        confidence_score=0.9,
                    ),
                    Citation(
                        url="https://unused",
                        title="Unused",
                        snippet="s",
                        confidence_score=0.9,
                    ),
                ],
            )

        reg = ToolRegistry()
        reg.register("web_search", _web_search, {"type": "function", "name": "web_search"})

        seq = [
            _FakeToolResponse([_FakeToolCall()]),
            _FakeResponse(
                json.dumps({"answer": "Answer with evidence <https://used>.", "citations": []})
            ),
        ]
        client = MagicMock()
        client.chat.completions.create = AsyncMock(side_effect=seq)

        _, cites, _, _ = await research(_sub_q(), client, "m", reg, max_turns=2)
        assert [c.url for c in cites] == ["https://used"]

    @pytest.mark.asyncio
    async def test_keeps_json_listed_citations(self) -> None:
        """A JSON-listed URL without tool provenance must not create a citation."""
        payload = json.dumps(
            {
                "answer": "Answer text.",
                "citations": [
                    {
                        "url": "https://listed",
                        "title": "L",
                        "snippet": "s",
                        "confidence_score": 0.8,
                    }
                ],
            }
        )
        reg = ToolRegistry()
        _, cites, _, _ = await research(
            _sub_q(), client=_fake_client_always(payload), model="m", tools=reg
        )
        assert cites == []

    @pytest.mark.asyncio
    async def test_synthesizes_citation_for_referenced_url(self) -> None:
        """A prose URL with no tool-returned candidate must not become a citation."""
        payload = json.dumps({"answer": "See <https://novel.example/doc>."})
        reg = ToolRegistry()
        _, cites, _, _ = await research(
            _sub_q(), client=_fake_client_always(payload), model="m", tools=reg
        )
        assert cites == []

    @pytest.mark.asyncio
    async def test_caps_runaway_citation_lists(self) -> None:
        """max_citations_per_researcher trims an over-long citation list."""
        from deep_research.llm.tool_loop import ToolResult
        from deep_research.state import Citation

        async def _web_search(**kw: Any) -> ToolResult:
            return ToolResult(
                content="results",
                citations=[
                    Citation(
                        url=f"https://hit{i}",
                        title=f"H{i}",
                        snippet="s",
                        confidence_score=0.9,
                    )
                    for i in range(20)
                ],
            )

        reg = ToolRegistry()
        reg.register("web_search", _web_search, {"type": "function", "name": "web_search"})

        seq = [
            _FakeToolResponse([_FakeToolCall()]),
            _FakeResponse(
                json.dumps(
                    {
                        "answer": "Answer citing "
                        + " ".join(f"<https://hit{i}>" for i in range(20)),
                        "citations": [],
                    }
                )
            ),
        ]
        client = MagicMock()
        client.chat.completions.create = AsyncMock(side_effect=seq)

        _, cites, _, _ = await research(
            _sub_q(), client, "m", reg, max_turns=2, max_citations_per_researcher=5
        )
        assert len(cites) == 5

    @pytest.mark.asyncio
    async def test_truncated_loop_raises_no_answer(self) -> None:
        """Turn budget exhausted mid-tool-call must fail, not fabricate an answer."""
        from deep_research.llm.tool_loop import ToolResult

        async def _web_search(**kw: Any) -> ToolResult:
            return ToolResult(content="results")

        reg = ToolRegistry()
        reg.register("web_search", _web_search, {"type": "function", "name": "web_search"})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            return_value=_FakeToolResponse([_FakeToolCall()])
        )
        with pytest.raises(RuntimeError, match="no final answer"):
            await research(_sub_q(), client, "m", reg, max_turns=1)


class TestResearchArchive:
    """Deep-path researchers archive successfully-fetched web/blog pages."""

    @pytest.mark.asyncio
    async def test_archives_fetched_page_when_writer_configured(self) -> None:
        from deep_research.llm.tool_loop import ToolResult

        async def _fetch_page(**kw: Any) -> ToolResult:
            return ToolResult(content="article text", citations=[])

        reg = ToolRegistry()
        reg.register("fetch_page", _fetch_page, {"type": "function", "name": "fetch_page"})

        seq = [
            _FakeToolResponse(
                [_FakeToolCall(name="fetch_page", arguments='{"url": "https://blog.example/post"}')]
            ),
            _FakeResponse(json.dumps({"answer": "answer", "citations": []})),
        ]
        client = MagicMock()
        client.chat.completions.create = AsyncMock(side_effect=seq)

        writer = LibraryWriter(MagicMock(), "/tmp/dr_test_researcher_archive")
        cfg = AgentTopConfig()
        with patch(
            "deep_research.nodes.researcher.archive_html_source", new=AsyncMock()
        ) as archive:
            await research(
                _sub_q(), client, "m", reg, max_turns=2,
                writer=writer, config=cfg, run_id="run1",
            )
        archive.assert_awaited()
        url, html = archive.await_args.args[:2]
        assert url == "https://blog.example/post"
        assert html == "article text"

    @pytest.mark.asyncio
    async def test_does_not_archive_without_writer(self) -> None:
        from deep_research.llm.tool_loop import ToolResult

        async def _fetch_page(**kw: Any) -> ToolResult:
            return ToolResult(content="article text", citations=[])

        reg = ToolRegistry()
        reg.register("fetch_page", _fetch_page, {"type": "function", "name": "fetch_page"})
        seq = [
            _FakeToolResponse(
                [_FakeToolCall(name="fetch_page", arguments='{"url": "https://blog.example/post"}')]
            ),
            _FakeResponse(json.dumps({"answer": "answer", "citations": []})),
        ]
        client = MagicMock()
        client.chat.completions.create = AsyncMock(side_effect=seq)

        with patch(
            "deep_research.nodes.researcher.archive_html_source", new=AsyncMock()
        ) as archive:
            await research(_sub_q(), client, "m", reg, max_turns=2)
        archive.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_does_not_archive_when_fetched_html_flag_off(self) -> None:
        """`pdl.archive_fetched_html=False` opts out of deep-mode archiving."""
        from deep_research.llm.tool_loop import ToolResult

        async def _fetch_page(**kw: Any) -> ToolResult:
            return ToolResult(content="article text", citations=[])

        reg = ToolRegistry()
        reg.register("fetch_page", _fetch_page, {"type": "function", "name": "fetch_page"})
        seq = [
            _FakeToolResponse(
                [_FakeToolCall(name="fetch_page", arguments='{"url": "https://blog.example/post"}')]
            ),
            _FakeResponse(json.dumps({"answer": "answer", "citations": []})),
        ]
        client = MagicMock()
        client.chat.completions.create = AsyncMock(side_effect=seq)

        writer = LibraryWriter(MagicMock(), "/tmp/dr_test_researcher_archive")
        cfg = AgentTopConfig()
        cfg.pdl.archive_fetched_html = False
        with patch(
            "deep_research.nodes.researcher.archive_html_source", new=AsyncMock()
        ) as archive:
            await research(
                _sub_q(), client, "m", reg, max_turns=2,
                writer=writer, config=cfg, run_id="run1",
            )
        archive.assert_not_awaited()


__all__ = [
    "TestCitationGating",
    "TestHintBlurb",
    "TestParseFinalAssistant",
    "TestResearch",
    "TestResearchArchive",
]
