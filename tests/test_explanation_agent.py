"""
tests/test_explanation_agent.py — Unit tests for ExplanationAgent.

All LLM calls are mocked. Tests cover:
  - Empty recommendations → positive summary without LLM call
  - Age-tone selection (young ≤ 8 vs older > 8)
  - Safe fallback on LLM failure
  - Fallback quality: always produces non-empty tips and encouragement
  - User-prompt structure: CRITICAL before LOW
  - Pydantic validation on LLM response
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agents.explanation_agent import ExplanationAgent, _TONE_OLDER, _TONE_YOUNG
from schemas import ExplanationOutput, NutrientStatus, Recommendation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_agent() -> ExplanationAgent:
    return ExplanationAgent(session_service=MagicMock())


def _rec(nutrient: str, priority: int, status: NutrientStatus = NutrientStatus.LOW) -> Recommendation:
    return Recommendation(
        nutrient=nutrient,
        suggestion=f"Try adding {nutrient}-rich foods",
        priority=priority,
        gap_status=status,
    )


def _valid_llm_response() -> dict:
    return {
        "summary":       "Your child's meal was a great start!",
        "tips":          ["Try adding spinach to tonight's dinner."],
        "encouragement": "You're doing brilliantly.",
    }


# ---------------------------------------------------------------------------
# Empty recommendations edge case
# ---------------------------------------------------------------------------

class TestEmptyRecommendations:

    async def test_no_recs_returns_positive_without_llm(self) -> None:
        agent    = _make_agent()
        llm_mock = AsyncMock()
        with patch.object(agent, "_call_llm", new=llm_mock):
            result = await agent.run(recommendations=[], child_age_years=5)

        llm_mock.assert_not_called()
        assert result.summary       != ""
        assert len(result.tips)     >= 1
        assert result.encouragement != ""


# ---------------------------------------------------------------------------
# Age-tone calibration
# ---------------------------------------------------------------------------

class TestAgeToneCalibration:

    async def test_young_child_uses_young_tone(self) -> None:
        agent = _make_agent()
        recs  = [_rec("iron", 1, NutrientStatus.LOW)]
        captured = {}

        async def capture(system_prompt, user_prompt):
            captured["system"] = system_prompt
            return ExplanationOutput(**_valid_llm_response())

        with patch.object(agent, "_call_llm", new=capture):
            await agent.run(recommendations=recs, child_age_years=3)

        assert _TONE_YOUNG in captured["system"]
        assert _TONE_OLDER not in captured["system"]

    async def test_older_child_uses_older_tone(self) -> None:
        agent = _make_agent()
        recs  = [_rec("calcium", 2, NutrientStatus.LOW)]
        captured = {}

        async def capture(system_prompt, user_prompt):
            captured["system"] = system_prompt
            return ExplanationOutput(**_valid_llm_response())

        with patch.object(agent, "_call_llm", new=capture):
            await agent.run(recommendations=recs, child_age_years=10)

        assert _TONE_OLDER in captured["system"]
        assert _TONE_YOUNG not in captured["system"]

    async def test_boundary_age_4_uses_young_tone(self) -> None:
        """Age 4 is the upper bound of the toddler tone band."""
        agent = _make_agent()
        recs  = [_rec("iron", 1)]
        captured = {}

        async def capture(system_prompt, user_prompt):
            captured["system"] = system_prompt
            return ExplanationOutput(**_valid_llm_response())

        with patch.object(agent, "_call_llm", new=capture):
            await agent.run(recommendations=recs, child_age_years=4)

        assert _TONE_YOUNG in captured["system"]

    async def test_boundary_age_5_uses_older_tone(self) -> None:
        """Age 5 is the lower bound of the school-age tone band."""
        agent = _make_agent()
        recs  = [_rec("iron", 1)]
        captured = {}

        async def capture(system_prompt, user_prompt):
            captured["system"] = system_prompt
            return ExplanationOutput(**_valid_llm_response())

        with patch.object(agent, "_call_llm", new=capture):
            await agent.run(recommendations=recs, child_age_years=5)

        assert _TONE_OLDER in captured["system"]


# ---------------------------------------------------------------------------
# Safe fallback
# ---------------------------------------------------------------------------

class TestSafeFallback:

    def test_fallback_always_has_tips(self) -> None:
        recs   = [_rec("iron", 1, NutrientStatus.CRITICAL)]
        result = ExplanationAgent._safe_fallback(recs)

        assert len(result.tips)     >= 1
        assert result.summary       != ""
        assert result.encouragement != ""

    def test_fallback_uses_recommendations_as_tips(self) -> None:
        recs   = [
            _rec("iron",    1, NutrientStatus.CRITICAL),
            _rec("calcium", 2, NutrientStatus.LOW),
        ]
        result = ExplanationAgent._safe_fallback(recs)

        assert len(result.tips) == 2

    def test_fallback_empty_recs_still_valid(self) -> None:
        result = ExplanationAgent._safe_fallback([])
        assert isinstance(result, ExplanationOutput)
        assert result.tips == []    # no recs → no tips, but still valid object

    async def test_llm_failure_triggers_fallback(self) -> None:
        agent = _make_agent()
        recs  = [_rec("iron", 1, NutrientStatus.CRITICAL)]

        with patch.object(agent, "_call_llm", new=AsyncMock(return_value=None)):
            result = await agent.run(recommendations=recs, child_age_years=5)

        # Should still return something useful
        assert result.summary       != ""
        assert result.encouragement != ""

    async def test_fallback_names_critical_nutrient_in_summary(self) -> None:
        agent = _make_agent()
        recs  = [_rec("iron", 1, NutrientStatus.CRITICAL)]

        with patch.object(agent, "_call_llm", new=AsyncMock(return_value=None)):
            result = await agent.run(recommendations=recs, child_age_years=7)

        assert "iron" in result.summary.lower()


# ---------------------------------------------------------------------------
# User-prompt structure
# ---------------------------------------------------------------------------

class TestUserPromptStructure:

    def test_critical_before_low_in_prompt(self) -> None:
        agent = _make_agent()
        recs  = [
            _rec("calcium", 2, NutrientStatus.LOW),      # lower priority
            _rec("iron",    1, NutrientStatus.CRITICAL),  # higher priority
        ]
        prompt = agent._build_user_prompt(recs)

        iron_pos    = prompt.index("iron")
        calcium_pos = prompt.index("calcium")
        assert iron_pos < calcium_pos, "CRITICAL should appear before LOW in the prompt"

    def test_prompt_contains_suggestion_text(self) -> None:
        agent = _make_agent()
        recs  = [_rec("iron", 1, NutrientStatus.LOW)]
        prompt = agent._build_user_prompt(recs)

        assert "iron-rich foods" in prompt

    def test_prompt_indicates_status(self) -> None:
        agent = _make_agent()
        recs  = [_rec("iron", 1, NutrientStatus.CRITICAL)]
        prompt = agent._build_user_prompt(recs)

        assert "CRITICAL" in prompt


# ---------------------------------------------------------------------------
# LLM response validation
# ---------------------------------------------------------------------------

class TestLLMResponseValidation:

    async def test_valid_llm_response_parsed(self) -> None:
        agent = _make_agent()
        recs  = [_rec("iron", 1, NutrientStatus.LOW)]

        async def mock_llm(system_prompt, user_prompt):
            return ExplanationOutput(**_valid_llm_response())

        with patch.object(agent, "_call_llm", new=mock_llm):
            result = await agent.run(recommendations=recs, child_age_years=6)

        assert result.summary == "Your child's meal was a great start!"
        assert result.tips    == ["Try adding spinach to tonight's dinner."]

    async def test_multiple_tips_preserved(self) -> None:
        agent = _make_agent()
        recs  = [
            _rec("iron",    1, NutrientStatus.CRITICAL),
            _rec("calcium", 2, NutrientStatus.LOW),
        ]
        multi_tip_response = ExplanationOutput(
            summary="Here is your meal feedback.",
            tips=["Add lentils to dinner.", "Try a yoghurt snack."],
            encouragement="Keep it up!",
        )

        async def mock_llm(system_prompt, user_prompt):
            return multi_tip_response

        with patch.object(agent, "_call_llm", new=mock_llm):
            result = await agent.run(recommendations=recs, child_age_years=10)

        assert len(result.tips) == 2
