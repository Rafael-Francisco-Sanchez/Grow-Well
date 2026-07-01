"""
tests/test_nutrition_calculator.py — Unit tests for NutritionCalculatorAgent.

All USDA MCP calls are mocked so these tests run without an API key.

Run with: pytest tests/test_nutrition_calculator.py -v
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agents.nutrition_calculator import NutritionCalculatorAgent
from schemas import NormalizedItem, ParsedItem


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_agent() -> NutritionCalculatorAgent:
    return NutritionCalculatorAgent(session_service=MagicMock())


def _make_item(name: str, grams: float) -> NormalizedItem:
    parsed = ParsedItem(
        name=name, raw_quantity=1.0, unit="serving", confidence=0.9
    )
    return NormalizedItem(name=name, grams=grams, source="usda_table", original=parsed)


# Realistic per-100g densities (approximate USDA values)
BANANA_DENSITY   = {"protein_g": 1.09, "iron_mg": 0.26, "calcium_mg": 5.0}
OATMEAL_DENSITY  = {"protein_g": 2.40, "iron_mg": 0.70, "calcium_mg": 80.0}
MILK_DENSITY     = {"protein_g": 3.40, "iron_mg": 0.03, "calcium_mg": 113.0}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestNutritionCalculatorBasic:

    async def test_single_item_scaling(self) -> None:
        """100g of banana should give exactly the density values."""
        agent = _make_agent()
        items = [_make_item("banana", 100.0)]

        with patch(
            "agents.nutrition_calculator.get_nutrients_per_100g",
            new=AsyncMock(return_value=BANANA_DENSITY),
        ):
            result = await agent.run(items=items)

        assert result.protein_g  == pytest.approx(1.09,  abs=0.01)
        assert result.iron_mg    == pytest.approx(0.26,  abs=0.01)
        assert result.calcium_mg == pytest.approx(5.0,   abs=0.1)
        assert result.warnings   == []

    async def test_gram_scaling_half_portion(self) -> None:
        """50g should give exactly half the per-100g density."""
        agent = _make_agent()
        items = [_make_item("banana", 50.0)]

        with patch(
            "agents.nutrition_calculator.get_nutrients_per_100g",
            new=AsyncMock(return_value=BANANA_DENSITY),
        ):
            result = await agent.run(items=items)

        assert result.protein_g  == pytest.approx(1.09 / 2, abs=0.01)
        assert result.iron_mg    == pytest.approx(0.26 / 2, abs=0.01)
        assert result.calcium_mg == pytest.approx(5.0  / 2, abs=0.1)

    async def test_multiple_items_summed(self) -> None:
        """Three items should be summed correctly."""
        agent = _make_agent()
        items = [
            _make_item("banana",  118.0),   # 1 medium banana
            _make_item("oatmeal", 234.0),   # 1 cup cooked
            _make_item("milk",    244.0),   # 1 cup
        ]
        density_map = {
            "banana":  BANANA_DENSITY,
            "oatmeal": OATMEAL_DENSITY,
            "milk":    MILK_DENSITY,
        }

        async def mock_lookup(food_name: str):
            return density_map.get(food_name.lower())

        with patch(
            "agents.nutrition_calculator.get_nutrients_per_100g",
            new=mock_lookup,
        ):
            result = await agent.run(items=items)

        expected_protein = (
            (118 / 100) * 1.09 +
            (234 / 100) * 2.40 +
            (244 / 100) * 3.40
        )
        assert result.protein_g == pytest.approx(expected_protein, abs=0.05)
        assert result.warnings == []


class TestNutritionCalculatorMisses:

    async def test_usda_miss_produces_warning(self) -> None:
        """A food not in USDA should be excluded with a warning."""
        agent = _make_agent()
        items = [_make_item("unobtainium fruit", 100.0)]

        with patch(
            "agents.nutrition_calculator.get_nutrients_per_100g",
            new=AsyncMock(return_value=None),
        ):
            result = await agent.run(items=items)

        assert result.protein_g  == 0.0
        assert result.iron_mg    == 0.0
        assert result.calcium_mg == 0.0
        assert len(result.warnings) == 1
        assert "unobtainium fruit" in result.warnings[0]

    async def test_partial_miss_still_sums_known(self) -> None:
        """One miss + one hit → only the hit contributes to totals."""
        agent = _make_agent()
        items = [
            _make_item("banana",          118.0),
            _make_item("mystery berry",   100.0),
        ]

        async def mock_lookup(food_name: str):
            return BANANA_DENSITY if "banana" in food_name else None

        with patch(
            "agents.nutrition_calculator.get_nutrients_per_100g",
            new=mock_lookup,
        ):
            result = await agent.run(items=items)

        expected_protein = (118 / 100) * 1.09
        assert result.protein_g == pytest.approx(expected_protein, abs=0.05)
        assert len(result.warnings) == 1

    async def test_mcp_exception_does_not_crash(self) -> None:
        """An exception from the MCP server should be caught and treated as a miss."""
        agent = _make_agent()
        items = [_make_item("banana", 100.0)]

        with patch(
            "agents.nutrition_calculator.get_nutrients_per_100g",
            new=AsyncMock(side_effect=RuntimeError("MCP server down")),
        ):
            result = await agent.run(items=items)

        assert result.protein_g == 0.0
        assert len(result.warnings) == 1

    async def test_empty_item_list(self) -> None:
        """Empty input should return zeroed totals with no warnings."""
        agent = _make_agent()
        result = await agent.run(items=[])

        assert result.protein_g  == 0.0
        assert result.iron_mg    == 0.0
        assert result.calcium_mg == 0.0
        assert result.warnings   == []
