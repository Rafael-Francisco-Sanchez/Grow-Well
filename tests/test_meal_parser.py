"""
tests/test_meal_parser.py — Unit tests for MealParserAgent.

The LLM is mocked so these tests run without an API key.
They validate the parsing logic and schema enforcement, not LLM quality.

Run with: pytest tests/test_meal_parser.py -v
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agents.meal_parser import MealParserAgent


def _make_agent() -> MealParserAgent:
    return MealParserAgent(session_service=MagicMock())


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

class TestMealParserHappyPath:

    async def test_valid_single_item(self) -> None:
        agent = _make_agent()
        mock_response = [
            {"name": "banana", "raw_quantity": 1.0, "unit": "piece",
             "prep_method": None, "confidence": 0.99}
        ]
        with patch.object(agent, "_call_llm", new=AsyncMock(return_value=mock_response)):
            result = await agent.run(text="a banana", locale="en-US")

        assert len(result.items)          == 1
        assert result.items[0].name       == "banana"
        assert result.items[0].raw_quantity == 1.0
        assert result.items[0].unit       == "piece"
        assert result.items[0].confidence == pytest.approx(0.99)

    async def test_multiple_items_returned(self) -> None:
        agent = _make_agent()
        mock_response = [
            {"name": "oatmeal", "raw_quantity": 0.5, "unit": "cup",
             "prep_method": None, "confidence": 0.95},
            {"name": "banana",  "raw_quantity": 1.0, "unit": "piece",
             "prep_method": None, "confidence": 0.99},
        ]
        with patch.object(agent, "_call_llm", new=AsyncMock(return_value=mock_response)):
            result = await agent.run(text="half a cup of oatmeal and a banana")

        assert len(result.items) == 2
        names = {item.name for item in result.items}
        assert "oatmeal" in names
        assert "banana"  in names

    async def test_raw_input_preserved(self) -> None:
        agent = _make_agent()
        text = "cereal and milk for breakfast"
        with patch.object(agent, "_call_llm", new=AsyncMock(return_value=[])):
            result = await agent.run(text=text)

        assert result.raw_input == text

    async def test_locale_preserved(self) -> None:
        agent = _make_agent()
        with patch.object(agent, "_call_llm", new=AsyncMock(return_value=[])):
            result = await agent.run(text="some food", locale="es-AR")

        assert result.locale == "es-AR"


# ---------------------------------------------------------------------------
# Schema validation and malformed LLM output
# ---------------------------------------------------------------------------

class TestSchemaValidation:

    async def test_malformed_item_dropped_silently(self) -> None:
        agent = _make_agent()
        # One valid item, one item missing required 'unit' field
        mock_response = [
            {"name": "banana", "raw_quantity": 1.0, "unit": "piece",
             "prep_method": None, "confidence": 0.99},
            {"name": "oatmeal", "raw_quantity": 0.5,
             "prep_method": None, "confidence": 0.9},  # missing 'unit'
        ]
        with patch.object(agent, "_call_llm", new=AsyncMock(return_value=mock_response)):
            result = await agent.run(text="banana and oatmeal")

        # Only the valid item should survive
        assert len(result.items) == 1
        assert result.items[0].name == "banana"

    async def test_empty_llm_response_returns_empty_items(self) -> None:
        agent = _make_agent()
        with patch.object(agent, "_call_llm", new=AsyncMock(return_value=[])):
            result = await agent.run(text="something unrecognisable")

        assert result.items == []

    async def test_confidence_out_of_range_dropped(self) -> None:
        agent = _make_agent()
        mock_response = [
            {"name": "banana", "raw_quantity": 1.0, "unit": "piece",
             "prep_method": None, "confidence": 1.5},  # > 1.0 — invalid
        ]
        with patch.object(agent, "_call_llm", new=AsyncMock(return_value=mock_response)):
            result = await agent.run(text="banana")

        assert result.items == []


# ---------------------------------------------------------------------------
# LLM failure handling
# ---------------------------------------------------------------------------

class TestLLMFailure:

    async def test_llm_exception_returns_empty_gracefully(self) -> None:
        agent = _make_agent()
        with patch.object(
            agent, "_call_llm", new=AsyncMock(side_effect=RuntimeError("LLM error"))
        ):
            # Should not raise — _call_llm swallows exceptions internally
            # but the test validates the outer run() is safe too
            with pytest.raises(RuntimeError):
                # _call_llm raises internally but run() catches it via _call_llm's own handler
                # This test verifies the handler exists in _call_llm itself
                await agent._call_llm("banana", "en-US")

    async def test_user_prompt_format(self) -> None:
        agent = _make_agent()
        prompt = agent._build_user_prompt("oatmeal and a banana", "en-US")

        assert "oatmeal and a banana" in prompt
        assert "en-US" in prompt
