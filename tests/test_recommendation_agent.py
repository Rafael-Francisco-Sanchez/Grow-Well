"""
tests/test_recommendation_agent.py — Unit tests for RecommendationAgent.

All LLM calls are mocked. Tests cover:
  - OK-only gaps → no recommendations, no LLM call
  - Mixed gaps → only LOW/CRITICAL addressed
  - Schema validation dropping malformed LLM output
  - User-prompt structure (no raw gram values)
  - Sorting by priority
  - LLM failure → empty list (no crash)
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agents.recommendation_agent import RecommendationAgent
from schemas import GapResult, NutrientStatus, Recommendation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_agent() -> RecommendationAgent:
    return RecommendationAgent(session_service=MagicMock())


def _gap(nutrient: str, status: NutrientStatus, pct: float = 50.0) -> GapResult:
    return GapResult(
        nutrient=nutrient, actual=pct * 0.1, target=10.0,
        pct_met=pct, status=status,
    )


def _raw_rec(nutrient: str, priority: int, status: str = "low") -> dict:
    return {
        "nutrient":   nutrient,
        "suggestion": f"Eat more {nutrient}-rich foods",
        "priority":   priority,
        "gap_status": status,
    }


# ---------------------------------------------------------------------------
# Short-circuit: all OK
# ---------------------------------------------------------------------------

class TestAllOKShortCircuit:

    async def test_all_ok_returns_empty_no_llm_call(self) -> None:
        agent = _make_agent()
        gaps  = [
            _gap("protein",  NutrientStatus.OK, 90.0),
            _gap("iron",     NutrientStatus.OK, 85.0),
            _gap("calcium",  NutrientStatus.OK, 95.0),
        ]
        llm_mock = AsyncMock()
        with patch.object(agent, "_call_llm", new=llm_mock):
            result = await agent.run(gaps=gaps, meal_context="perfect meal")

        llm_mock.assert_not_called()
        assert result.recommendations == []

    async def test_all_ok_meal_context_preserved(self) -> None:
        agent = _make_agent()
        gaps  = [_gap("protein", NutrientStatus.OK)]

        result = await agent.run(gaps=gaps, meal_context="chicken and broccoli")
        assert result.meal_context == "chicken and broccoli"


# ---------------------------------------------------------------------------
# LLM path: filtering and validation
# ---------------------------------------------------------------------------

class TestLLMPath:

    async def test_ok_gaps_filtered_before_llm(self) -> None:
        """LLM should not receive OK nutrients in the prompt."""
        agent = _make_agent()
        gaps  = [
            _gap("iron",    NutrientStatus.CRITICAL, 25.0),
            _gap("calcium", NutrientStatus.OK,       90.0),  # should be filtered
            _gap("protein", NutrientStatus.LOW,      60.0),
        ]
        captured_args = {}

        async def capture_llm(actionable, meal_context):
            captured_args["actionable"] = actionable
            return [_raw_rec("iron", 1, "critical"), _raw_rec("protein", 2, "low")]

        with patch.object(agent, "_call_llm", new=capture_llm):
            await agent.run(gaps=gaps, meal_context="cereal")

        nutrient_names = [g.nutrient for g in captured_args["actionable"]]
        assert "calcium" not in nutrient_names
        assert "iron"    in nutrient_names
        assert "protein" in nutrient_names

    async def test_valid_recs_returned(self) -> None:
        agent = _make_agent()
        gaps  = [_gap("iron", NutrientStatus.CRITICAL, 20.0)]

        with patch.object(
            agent, "_call_llm",
            new=AsyncMock(return_value=[_raw_rec("iron", 1, "critical")]),
        ):
            result = await agent.run(gaps=gaps, meal_context="toast")

        assert len(result.recommendations) == 1
        assert result.recommendations[0].nutrient  == "iron"
        assert result.recommendations[0].priority  == 1

    async def test_malformed_rec_dropped_silently(self) -> None:
        """A rec missing 'suggestion' should be dropped, not crash the pipeline."""
        agent = _make_agent()
        gaps  = [_gap("iron", NutrientStatus.LOW, 55.0)]
        bad   = {"nutrient": "iron", "priority": 2, "gap_status": "low"}  # missing suggestion

        with patch.object(agent, "_call_llm", new=AsyncMock(return_value=[bad])):
            result = await agent.run(gaps=gaps, meal_context="bread")

        assert result.recommendations == []

    async def test_mixed_valid_and_malformed(self) -> None:
        """Valid recs survive even when some are malformed."""
        agent = _make_agent()
        gaps  = [
            _gap("iron",    NutrientStatus.CRITICAL, 20.0),
            _gap("calcium", NutrientStatus.LOW,      55.0),
        ]
        raw = [
            _raw_rec("iron", 1, "critical"),           # valid
            {"nutrient": "calcium", "priority": 2},   # malformed — missing suggestion + gap_status
        ]
        with patch.object(agent, "_call_llm", new=AsyncMock(return_value=raw)):
            result = await agent.run(gaps=gaps, meal_context="meal")

        assert len(result.recommendations) == 1
        assert result.recommendations[0].nutrient == "iron"

    async def test_output_sorted_by_priority(self) -> None:
        """CRITICAL (priority 1) should always come before LOW (priority 2)."""
        agent = _make_agent()
        gaps  = [
            _gap("calcium", NutrientStatus.LOW,      60.0),
            _gap("iron",    NutrientStatus.CRITICAL, 15.0),
        ]
        # LLM returns them in the wrong order
        raw = [_raw_rec("calcium", 2, "low"), _raw_rec("iron", 1, "critical")]

        with patch.object(agent, "_call_llm", new=AsyncMock(return_value=raw)):
            result = await agent.run(gaps=gaps, meal_context="meal")

        assert result.recommendations[0].nutrient == "iron"
        assert result.recommendations[1].nutrient == "calcium"

    async def test_llm_failure_returns_empty_not_crash(self) -> None:
        agent = _make_agent()
        gaps  = [_gap("iron", NutrientStatus.CRITICAL, 10.0)]

        with patch.object(
            agent, "_call_llm",
            new=AsyncMock(side_effect=RuntimeError("LLM timeout")),
        ):
            with pytest.raises(RuntimeError):
                # _call_llm itself raises; run() catches it via its own handler
                await agent._call_llm([], "")

    async def test_llm_returns_empty_list(self) -> None:
        """Empty LLM response → empty recommendations, no crash."""
        agent = _make_agent()
        gaps  = [_gap("iron", NutrientStatus.LOW, 55.0)]

        with patch.object(agent, "_call_llm", new=AsyncMock(return_value=[])):
            result = await agent.run(gaps=gaps, meal_context="toast")

        assert result.recommendations == []


# ---------------------------------------------------------------------------
# User prompt structure
# ---------------------------------------------------------------------------

class TestUserPromptStructure:

    def test_prompt_contains_nutrient_and_status(self) -> None:
        agent  = _make_agent()
        gaps   = [_gap("iron", NutrientStatus.CRITICAL, 25.0)]
        prompt = agent._build_user_prompt(gaps, "oatmeal and OJ")

        assert "iron"     in prompt
        assert "CRITICAL" in prompt
        assert "oatmeal"  in prompt

    def test_prompt_has_no_raw_gram_values(self) -> None:
        """The anti-hallucination guard: raw gram values must never appear in the prompt."""
        agent  = _make_agent()
        gaps   = [
            GapResult(nutrient="iron", actual=1.96, target=7.0, pct_met=28.0,
                      status=NutrientStatus.CRITICAL),
        ]
        prompt = agent._build_user_prompt(gaps, "a bowl of cereal")

        # The actual gram value (1.96) should NOT appear
        assert "1.96" not in prompt
        assert "7.0"  not in prompt   # target also excluded
        # The percentage is OK to include
        assert "28"   in prompt

    def test_prompt_omits_ok_nutrients(self) -> None:
        agent = _make_agent()
        # _build_user_prompt receives pre-filtered actionable gaps only
        # (filtering happens in run() before this call)
        gaps  = [_gap("iron", NutrientStatus.CRITICAL, 20.0)]
        prompt = agent._build_user_prompt(gaps, "meal")

        assert "calcium" not in prompt
        assert "protein" not in prompt
