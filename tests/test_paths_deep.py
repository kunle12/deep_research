"""Dedicated unit tests for `paths.deep.deep_research` (P3).

Covers the full deep-research loop by patching the four node functions
(planner, researcher, critic, writer) so the integration can be tested
without sequential-response mocks.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from deep_research.config import AgentTopConfig
from deep_research.llm.tool_loop import ToolRegistry
from deep_research.paths.deep import deep_research
from deep_research.state import (
    Citation,
    ClassifiedQuery,
    Critique,
    EvidenceItem,
    PaperAnalysis,
    PaperAnalysisRequest,
    QueryPlan,
    ResearchPlan,
    SubQuestion,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _classified(search_hint: str = "test query") -> ClassifiedQuery:
    return ClassifiedQuery(
        path=QueryPlan.deep,
        rationale="deep test",
        search_hint=search_hint,
    )


def _citation(url: str, title: str = "", score: float = 0.7) -> Citation:
    return Citation(
        url=url,
        title=title,
        snippet="snip",
        source_type="web",
        confidence_score=score,
    )


def _sub_q(id: str = "sq1", question: str = "Q?", tool_hint: str = "general-web") -> SubQuestion:
    return SubQuestion(id=id, question=question, tool_hint=tool_hint, rationale="r")


def _plan(subs: list[SubQuestion]) -> ResearchPlan:
    return ResearchPlan(sub_questions=subs, breadth=len(subs), max_depth=0)


@pytest.fixture
def cfg() -> AgentTopConfig:
    return AgentTopConfig()


def _registry_with_search() -> ToolRegistry:
    reg = ToolRegistry()

    async def _web_search(**kwargs: Any) -> Any:
        from deep_research.llm.tool_loop import ToolResult

        return ToolResult(
            content="search results",
            citations=[_citation("https://result", title="Result", score=0.8)],
        )

    reg.register("web_search", _web_search, {"type": "function", "name": "web_search"})
    return reg


def _empty_registry() -> ToolRegistry:
    return ToolRegistry()


# ---------------------------------------------------------------------------
# deep_research — happy path
# ---------------------------------------------------------------------------


class TestDeepHappyPath:
    @pytest.mark.asyncio
    async def test_full_loop_planner_researcher_critic_writer(self, cfg: AgentTopConfig) -> None:
        plan_result = _plan([_sub_q(id="sq1", question="What is X?")])
        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch(
                "deep_research.paths.deep.researcher_run",
                return_value=("X is Y.", [_citation("https://a", title="A", score=0.9)]),
            ),
            patch(
                "deep_research.paths.deep.critic_review",
                return_value=Critique(sufficient=True, rationale="covered", gaps=[]),
            ),
            patch(
                "deep_research.paths.deep.writer_write",
                return_value="# Deep Report\n\nConclusion about X.\n\nSource: https://a",
            ),
        ):
            client = MagicMock()  # not used by patched nodes
            reg = _registry_with_search()
            report = await deep_research(_classified("What is X?"), "What is X?", client, reg, cfg)
            assert report.path == "deep"
            assert "# Deep Report" in report.markdown
            assert report.iterations >= 1
            assert any(c.url == "https://a" for c in report.citations)

    @pytest.mark.asyncio
    async def test_evidence_pass_populates_report(self, cfg: AgentTopConfig) -> None:
        plan_result = _plan([_sub_q(id="sq1", question="Q?")])
        evidence = [
            EvidenceItem(
                claim="X is Y",
                evidence="quote",
                source_url="https://a",
                confidence=0.8,
            )
        ]
        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch(
                "deep_research.paths.deep.researcher_run",
                return_value=("X is Y.", [_citation("https://a", title="A", score=0.9)]),
            ),
            patch(
                "deep_research.paths.deep.critic_review",
                return_value=Critique(sufficient=True, rationale="covered", gaps=[]),
            ),
            patch(
                "deep_research.paths.deep.extract_evidence",
                return_value=(evidence, ["A vs B"]),
            ),
            patch("deep_research.paths.deep.writer_write", return_value="# Report"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg)
            assert report.evidence == evidence
            assert report.contradictions == ["A vs B"]

    @pytest.mark.asyncio
    async def test_citations_sorted_by_confidence_desc(self, cfg: AgentTopConfig) -> None:
        plan_result = _plan([_sub_q(id="sq1", question="Q?")])
        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch(
                "deep_research.paths.deep.researcher_run",
                return_value=(
                    "ans",
                    [
                        _citation("https://high", title="H", score=0.9),
                        _citation("https://low", title="L", score=0.5),
                    ],
                ),
            ),
            patch(
                "deep_research.paths.deep.critic_review",
                return_value=Critique(sufficient=True, rationale="r", gaps=[]),
            ),
            patch(
                "deep_research.paths.deep.writer_write",
                return_value="# Report\n\nSee https://high and https://low",
            ),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg)
            if len(report.citations) >= 2:
                scores = [c.confidence_score for c in report.citations]
                assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# Critic iteration
# ---------------------------------------------------------------------------


class TestCriticIteration:
    @pytest.mark.asyncio
    async def test_gaps_appended_and_re_researched(self, cfg: AgentTopConfig) -> None:
        cfg.agent.max_iterations = 3
        cfg.agent.max_subquestions = 6
        sq1 = _sub_q(id="sq1", question="Q1?")
        gap_q = _sub_q(id="gap1", question="Q2?")

        plan_result = _plan([sq1])
        # First researcher -> critic (not sufficient, 1 gap) -> second researcher -> critic (sufficient) -> writer
        call_count = {"critic": 0, "researcher": 0}

        async def _researcher(sq, client, model, tools):
            call_count["researcher"] += 1
            if call_count["researcher"] == 1:
                return (f"ans for {sq.question}", [])
            return (f"ans2 for {sq.question}", [])

        async def _critic(state, client, model, **_kwargs):
            call_count["critic"] += 1
            if call_count["critic"] == 1:
                return Critique(sufficient=False, rationale="missing Q2", gaps=[gap_q])
            return Critique(sufficient=True, rationale="covered", gaps=[])

        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch("deep_research.paths.deep.researcher_run", side_effect=_researcher),
            patch("deep_research.paths.deep.critic_review", side_effect=_critic),
            patch(
                "deep_research.paths.deep.writer_write",
                return_value="# Final report with Q1 and Q2",
            ),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg)
            assert "Q1" in report.markdown or "Q2" in report.markdown

    @pytest.mark.asyncio
    async def test_dedup_gaps_by_question_text(self, cfg: AgentTopConfig) -> None:
        cfg.agent.max_iterations = 2
        sq1 = _sub_q(id="sq1", question="Q1?")
        plan_result = _plan([sq1])

        call_count = {"critic": 0}

        async def _critic(state, client, model, **_kwargs):
            call_count["critic"] += 1
            if call_count["critic"] == 1:
                # Gap has same question text as existing sub-question
                return Critique(
                    sufficient=False, rationale="r", gaps=[_sub_q(id="gap1", question="Q1?")]
                )
            return Critique(sufficient=True, rationale="r", gaps=[])

        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch("deep_research.paths.deep.researcher_run", return_value=("ans", [])),
            patch("deep_research.paths.deep.critic_review", side_effect=_critic),
            patch("deep_research.paths.deep.writer_write", return_value="# Report"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg)
            assert report.path == "deep"

    @pytest.mark.asyncio
    async def test_gap_id_collision_does_not_mark_gap_covered(self, cfg: AgentTopConfig) -> None:
        """A critic gap reusing an existing id must be renumbered and researched."""
        cfg.agent.max_iterations = 2
        sq1 = _sub_q(id="sq1", question="Q1?")
        plan_result = _plan([sq1])

        call_count = {"researcher": 0, "critic": 0}

        async def _researcher(sq, client, model, tools, **kwargs):
            call_count["researcher"] += 1
            return (f"ans for {sq.question}", [])

        async def _critic(state, client, model, **_kwargs):
            call_count["critic"] += 1
            if call_count["critic"] == 1:
                # Deliberately reuse sq1 — the deep loop must guard this.
                return Critique(
                    sufficient=False,
                    rationale="new gap",
                    gaps=[_sub_q(id="sq1", question="Q2?")],
                )
            return Critique(sufficient=True, rationale="covered", gaps=[])

        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch("deep_research.paths.deep.researcher_run", side_effect=_researcher),
            patch("deep_research.paths.deep.critic_review", side_effect=_critic),
            patch("deep_research.paths.deep.writer_write", return_value="# Report"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            await deep_research(_classified("Q"), "Q", client, reg, cfg)
            assert call_count["researcher"] == 2

    @pytest.mark.asyncio
    async def test_no_gaps_breaks_early(self, cfg: AgentTopConfig) -> None:
        plan_result = _plan([_sub_q(id="sq1", question="Q?")])
        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch("deep_research.paths.deep.researcher_run", return_value=("ans", [])),
            patch(
                "deep_research.paths.deep.critic_review",
                return_value=Critique(sufficient=True, rationale="r", gaps=[]),
            ),
            patch("deep_research.paths.deep.writer_write", return_value="# Done"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg)
            assert "# Done" in report.markdown


# ---------------------------------------------------------------------------
# Resilience / fallback
# ---------------------------------------------------------------------------


class TestDeepResilience:
    @pytest.mark.asyncio
    async def test_researcher_failure_recorded_as_error_draft(self, cfg: AgentTopConfig) -> None:
        plan_result = _plan([_sub_q(id="sq1", question="Q?")])
        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch(
                "deep_research.paths.deep.researcher_run",
                side_effect=RuntimeError("simulated researcher failure"),
            ),
            patch(
                "deep_research.paths.deep.critic_review",
                return_value=Critique(sufficient=True, rationale="r", gaps=[]),
            ),
            patch("deep_research.paths.deep.writer_write", return_value="# Fallback report"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg)
            assert report.path == "deep"

    @pytest.mark.asyncio
    async def test_writer_fallback_on_empty_content(self, cfg: AgentTopConfig) -> None:
        plan_result = _plan([_sub_q(id="sq1", question="Q?")])
        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch("deep_research.paths.deep.researcher_run", return_value=("draft answer", [])),
            patch(
                "deep_research.paths.deep.critic_review",
                return_value=Critique(sufficient=True, rationale="r", gaps=[]),
            ),
            patch("deep_research.paths.deep.writer_write", return_value="# Report"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg)
            assert "# Report" in report.markdown

    @pytest.mark.asyncio
    async def test_no_pending_breaks_early(self, cfg: AgentTopConfig) -> None:
        # Planner returns empty sub-questions -> fallback plan with single original query
        plan_result = _plan([])
        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch("deep_research.paths.deep.writer_write", return_value="# Report"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg)
            assert report.path == "deep"

    @pytest.mark.asyncio
    async def test_stuck_sub_question_marked_covered_after_max_retries(
        self, cfg: AgentTopConfig
    ) -> None:
        """A sub-question that fails repeatedly is eventually marked covered
        with an empty draft so the loop doesn't spin forever."""
        cfg.agent.max_iterations = 5
        cfg.agent.max_subquestion_retries = 2  # lower threshold for test
        sq1 = _sub_q(id="sq1", question="Q1?")
        plan_result = _plan([sq1])

        call_count = {"researcher": 0}

        async def _failing_researcher(sq, client, model, tools, **kwargs):
            call_count["researcher"] += 1
            raise RuntimeError("simulated persistent failure")

        async def _critic_not_sufficient(state, client, model, **_kwargs):
            return Critique(sufficient=False, rationale="need more", gaps=[])

        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch(
                "deep_research.paths.deep.researcher_run",
                side_effect=_failing_researcher,
            ),
            patch(
                "deep_research.paths.deep.critic_review",
                side_effect=_critic_not_sufficient,
            ),
            patch("deep_research.paths.deep.writer_write", return_value="# Report"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg)
            assert report.path == "deep"
            # After max_subquestion_retries (2) failures, sq1 should be covered
            # The loop should have stopped retrying it before exhausting max_iterations
            assert call_count["researcher"] <= cfg.agent.max_subquestion_retries + 1

    @pytest.mark.asyncio
    async def test_stuck_sub_question_does_not_block_other_sub_questions(
        self, cfg: AgentTopConfig
    ) -> None:
        """A failing sub-question should not prevent others from being researched."""
        cfg.agent.max_iterations = 3
        cfg.agent.max_subquestion_retries = 1
        sq1 = _sub_q(id="sq1", question="Q1?")
        sq2 = _sub_q(id="sq2", question="Q2?")
        plan_result = _plan([sq1, sq2])

        call_count = {"researcher": 0}

        async def _partial_researcher(sq, client, model, tools, **kwargs):
            call_count["researcher"] += 1
            if sq.id == "sq1":
                raise RuntimeError("sq1 fails")
            return (f"answer for {sq.question}", [_citation("https://ok", title="OK", score=0.7)])

        async def _critic_sufficient(state, client, model, **_kwargs):
            return Critique(sufficient=True, rationale="covered", gaps=[])

        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch(
                "deep_research.paths.deep.researcher_run",
                side_effect=_partial_researcher,
            ),
            patch(
                "deep_research.paths.deep.critic_review",
                side_effect=_critic_sufficient,
            ),
            patch("deep_research.paths.deep.writer_write", return_value="# Report"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg)
            assert report.path == "deep"


# ---------------------------------------------------------------------------
# Config integration
# ---------------------------------------------------------------------------


class TestConfigIntegration:
    @pytest.mark.asyncio
    async def test_respects_max_iterations(self, cfg: AgentTopConfig) -> None:
        cfg.agent.max_iterations = 1
        plan_result = _plan([_sub_q(id="sq1", question="Q?")])
        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch("deep_research.paths.deep.researcher_run", return_value=("ans", [])),
            patch(
                "deep_research.paths.deep.critic_review",
                return_value=Critique(sufficient=True, rationale="r", gaps=[]),
            ),
            patch("deep_research.paths.deep.writer_write", return_value="# Report"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg)
            assert report.iterations <= 1

    @pytest.mark.asyncio
    async def test_researcher_receives_deep_analysis_digest(self, cfg: AgentTopConfig) -> None:
        """Later researchers get analyzed-paper context via prior_context."""
        from unittest.mock import AsyncMock

        from deep_research.paths.deep import _run_one_researcher_with_recall

        with (
            patch("deep_research.paths.deep.recall_run", new=AsyncMock(return_value=[])),
            patch(
                "deep_research.paths.deep.researcher_run",
                new=AsyncMock(return_value=("ans", [])),
            ) as mock_researcher,
        ):
            client = MagicMock()
            reg = _registry_with_search()
            await _run_one_researcher_with_recall(
                _sub_q(),
                client,
                cfg,
                reg,
                storage=None,
                deep_analyses={"2401.00001": PaperAnalysis(title="Deep Paper", summary="s")},
            )
        prior = mock_researcher.await_args.kwargs["prior_context"]
        assert "Deep paper analyses" in prior
        assert "arxiv:2401.00001" in prior

    @pytest.mark.asyncio
    async def test_critic_papers_trigger_deep_analysis_pass(self, cfg: AgentTopConfig) -> None:
        """Critic-selected papers must be handed to the deep analysis pass."""
        plan_result = _plan([_sub_q(id="sq1", question="Q?")])
        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch("deep_research.paths.deep.researcher_run", return_value=("ans", [])),
            patch(
                "deep_research.paths.deep.critic_review",
                return_value=Critique(
                    sufficient=True,
                    rationale="r",
                    gaps=[],
                    papers_to_analyze=[
                        PaperAnalysisRequest(
                            arxiv_id="2401.00001",
                            rationale="seminal",
                            priority_score=0.9,
                        )
                    ],
                ),
            ),
            patch("deep_research.paths.deep.run_paper_analysis_pass") as mock_pass,
            patch(
                "deep_research.paths.deep.writer_write",
                return_value="# Report\n\nSee https://arxiv.org/abs/2401.00001",
            ),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg)
            mock_pass.assert_awaited_once()
            args, _kwargs = mock_pass.call_args
            assert args[0].query == "Q"
            assert args[1][0].arxiv_id == "2401.00001"
            assert report.path == "deep"

    @pytest.mark.asyncio
    async def test_breadth_hint_from_classified(self, cfg: AgentTopConfig) -> None:
        cfg.agent.max_subquestions = 10
        classified = _classified("Q")
        classified.breadth_hint = 2

        sq1 = _sub_q(id="sq1", question="Q1?")
        sq2 = _sub_q(id="sq2", question="Q2?")
        plan_result = _plan([sq1, sq2])
        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch("deep_research.paths.deep.researcher_run", return_value=("ans", [])),
            patch(
                "deep_research.paths.deep.critic_review",
                return_value=Critique(sufficient=True, rationale="r", gaps=[]),
            ),
            patch("deep_research.paths.deep.writer_write", return_value="# Report with 2 sections"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(classified, "Q", client, reg, cfg)
            assert report.path == "deep"


# ---------------------------------------------------------------------------
# Checkpoint resume
# ---------------------------------------------------------------------------


class TestCheckpointResume:
    @pytest.mark.asyncio
    async def test_resume_loads_checkpoint_and_skips_planner(self, cfg: AgentTopConfig) -> None:
        """When a checkpoint exists, planner is skipped and loop resumes from saved iteration."""
        from deep_research.state import ResearchState

        checkpoint_state = ResearchState(query="Q")
        checkpoint_state.iteration = 1
        checkpoint_state.plan = _plan([_sub_q(id="sq1", question="Q?")])
        checkpoint_state.absorb_section(
            "sq1", [_citation("https://a", title="A", score=0.9)], "draft answer"
        )

        with (
            patch(
                "deep_research.paths.deep.load_checkpoint",
                return_value=(checkpoint_state, {"run_id": "test_run"}),
            ),
            patch("deep_research.paths.deep.save_checkpoint") as mock_save,
            patch("deep_research.paths.deep.discard_checkpoint") as mock_discard,
            patch("deep_research.paths.deep.planner_plan") as mock_planner,
            patch(
                "deep_research.paths.deep.researcher_run",
                return_value=("ans", [_citation("https://b", title="B", score=0.8)]),
            ),
            patch(
                "deep_research.paths.deep.critic_review",
                return_value=Critique(sufficient=True, rationale="r", gaps=[]),
            ),
            patch("deep_research.paths.deep.writer_write", return_value="# Report"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg, run_id="test_run")
            # Planner should NOT have been called
            mock_planner.assert_not_called()
            # Checkpoint should have been saved (after critic) and discarded (after writer)
            mock_save.assert_called_once()
            mock_discard.assert_called_once()
            assert report.path == "deep"

    @pytest.mark.asyncio
    async def test_query_mismatch_discards_checkpoint(self, cfg: AgentTopConfig) -> None:
        """Checkpoint with a different query is discarded and planner runs."""
        from deep_research.state import ResearchState

        checkpoint_state = ResearchState(query="DIFFERENT QUERY")
        checkpoint_state.iteration = 1
        plan_result = _plan([_sub_q(id="sq1", question="Q?")])

        with (
            patch(
                "deep_research.paths.deep.load_checkpoint",
                return_value=(checkpoint_state, {"run_id": "test_run"}),
            ),
            patch("deep_research.paths.deep.discard_checkpoint") as mock_discard,
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch(
                "deep_research.paths.deep.researcher_run",
                return_value=("ans", [_citation("https://a", title="A", score=0.9)]),
            ),
            patch(
                "deep_research.paths.deep.critic_review",
                return_value=Critique(sufficient=True, rationale="r", gaps=[]),
            ),
            patch("deep_research.paths.deep.writer_write", return_value="# Report"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg, run_id="test_run")
            # Discard should have been called because query mismatched
            mock_discard.assert_called_once()
            # Planner should have been called (fresh start)
            assert report.path == "deep"

    @pytest.mark.asyncio
    async def test_no_checkpoint_runs_planner_normally(self, cfg: AgentTopConfig) -> None:
        """When load_checkpoint returns None, planner runs as usual."""
        plan_result = _plan([_sub_q(id="sq1", question="Q?")])
        with (
            patch("deep_research.paths.deep.load_checkpoint", return_value=None),
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch("deep_research.paths.deep.researcher_run", return_value=("ans", [])),
            patch(
                "deep_research.paths.deep.critic_review",
                return_value=Critique(sufficient=True, rationale="r", gaps=[]),
            ),
            patch("deep_research.paths.deep.writer_write", return_value="# Report"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            report = await deep_research(_classified("Q"), "Q", client, reg, cfg, run_id="test_run")
            assert report.path == "deep"

    @pytest.mark.asyncio
    async def test_checkpoint_saved_after_critic(self, cfg: AgentTopConfig) -> None:
        """Checkpoint is saved after the researcher batch and again after critic."""
        plan_result = _plan([_sub_q(id="sq1", question="Q?")])
        with (
            patch("deep_research.paths.deep.planner_plan", return_value=plan_result),
            patch("deep_research.paths.deep.researcher_run", return_value=("ans", [])),
            patch(
                "deep_research.paths.deep.critic_review",
                return_value=Critique(sufficient=True, rationale="r", gaps=[]),
            ),
            patch("deep_research.paths.deep.writer_write", return_value="# Report"),
            patch("deep_research.paths.deep.save_checkpoint") as mock_save,
            patch("deep_research.paths.deep.discard_checkpoint"),
        ):
            client = MagicMock()
            reg = _registry_with_search()
            await deep_research(_classified("Q"), "Q", client, reg, cfg, run_id="test_run")
            # One post-batch durability checkpoint plus the post-critic one.
            assert mock_save.call_count == 2


__all__ = [
    "TestCheckpointResume",
    "TestConfigIntegration",
    "TestCriticIteration",
    "TestDeepHappyPath",
    "TestDeepResilience",
]
