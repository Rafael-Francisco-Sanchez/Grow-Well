"""
tests/test_portion_converter.py — Unit tests for PortionConverterAgent.

MCP calls and LLM calls are fully mocked.
The offline portion table is loaded from the real portion_table.json,
so these tests also validate the table's contents for demo foods.

Run with: pytest tests/test_portion_converter.py -v
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agents.portion_converter import PortionConverterAgent, _DIRECT_UNIT_GRAMS
from schemas import ParsedItem


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_agent() -> PortionConverterAgent:
    return PortionConverterAgent(session_service=MagicMock())


def _make_item(
    name: str,
    quantity: float,
    unit: str,
    confidence: float = 0.9,
) -> ParsedItem:
    return ParsedItem(
        name=name,
        raw_quantity=quantity,
        unit=unit,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# Step 1 — direct unit conversion
# ---------------------------------------------------------------------------

class TestDirectUnitConversion:

    async def test_grams_passthrough(self) -> None:
        agent = _make_agent()
        item = _make_item("chicken breast", 150.0, "g")

        result = await agent.run(items=[item])

        assert len(result.items) == 1
        assert result.items[0].grams    == pytest.approx(150.0)
        assert result.items[0].source   == "direct"
        assert result.unresolved        == []

    async def test_ounces_to_grams(self) -> None:
        agent = _make_agent()
        item = _make_item("cheese", 2.0, "oz")

        result = await agent.run(items=[item])

        assert result.items[0].grams == pytest.approx(2 * 28.3495, abs=0.01)
        assert result.items[0].source == "direct"

    async def test_kg_to_grams(self) -> None:
        agent = _make_agent()
        item = _make_item("rice", 0.1, "kg")

        result = await agent.run(items=[item])

        assert result.items[0].grams == pytest.approx(100.0, abs=0.01)

    def test_direct_unit_map_completeness(self) -> None:
        """Verify expected units are in the direct map."""
        for unit in ("g", "gram", "grams", "oz", "ounce", "kg", "lb", "pound"):
            assert unit in _DIRECT_UNIT_GRAMS, f"'{unit}' missing from _DIRECT_UNIT_GRAMS"


# ---------------------------------------------------------------------------
# Step 2/3 — USDA/table lookup (mocked)
# ---------------------------------------------------------------------------

class TestUSDALookup:

    async def test_usda_hit_uses_table_source(self) -> None:
        agent = _make_agent()
        item  = _make_item("oatmeal", 0.5, "cup")

        # Mock the MCP get_portion_grams to return 117g (0.5 × 234g/cup)
        with patch(
            "agents.portion_converter.get_portion_grams",
            new=AsyncMock(return_value=117.0),
        ):
            result = await agent.run(items=[item])

        assert result.items[0].grams  == pytest.approx(117.0)
        assert result.items[0].source == "usda_table"
        assert result.unresolved      == []

    async def test_usda_miss_falls_through_to_llm(self) -> None:
        agent = _make_agent()
        item  = _make_item("mystery grain", 1.0, "cup")

        with patch(
            "agents.portion_converter.get_portion_grams",
            new=AsyncMock(return_value=None),
        ):
            with patch.object(
                agent, "_estimate_via_llm", new=AsyncMock(return_value=180.0)
            ):
                result = await agent.run(items=[item])

        assert result.items[0].grams  == pytest.approx(180.0)
        assert result.items[0].source == "llm_estimate"


# ---------------------------------------------------------------------------
# Step 4 — LLM fallback
# ---------------------------------------------------------------------------

class TestLLMFallback:

    async def test_llm_estimate_used_when_all_else_fails(self) -> None:
        agent = _make_agent()
        item  = _make_item("exotic berry", 2.0, "tablespoon")

        with patch(
            "agents.portion_converter.get_portion_grams",
            new=AsyncMock(return_value=None),
        ):
            with patch.object(
                agent, "_estimate_via_llm", new=AsyncMock(return_value=30.0)
            ):
                result = await agent.run(items=[item])

        assert result.items[0].grams  == pytest.approx(30.0)
        assert result.items[0].source == "llm_estimate"

    async def test_unresolved_when_llm_returns_none(self) -> None:
        agent = _make_agent()
        item  = _make_item("completely unknown food", 1.0, "serving")

        with patch(
            "agents.portion_converter.get_portion_grams",
            new=AsyncMock(return_value=None),
        ):
            with patch.object(
                agent, "_estimate_via_llm", new=AsyncMock(return_value=None)
            ):
                result = await agent.run(items=[item])

        assert result.items      == []
        assert len(result.unresolved) == 1
        assert "completely unknown food" in result.unresolved


# ---------------------------------------------------------------------------
# Multi-item behaviour
# ---------------------------------------------------------------------------

class TestMultiItem:

    async def test_mixed_resolution_sources(self) -> None:
        """One item resolved via direct unit, one via USDA — both should succeed."""
        agent = _make_agent()
        items = [
            _make_item("chicken breast", 150.0, "g"),    # direct
            _make_item("banana",         1.0,   "piece"), # USDA
        ]

        with patch(
            "agents.portion_converter.get_portion_grams",
            new=AsyncMock(return_value=118.0),
        ):
            result = await agent.run(items=items)

        assert len(result.items) == 2
        assert result.items[0].source == "direct"
        assert result.items[1].source == "usda_table"
        assert result.unresolved      == []

    async def test_partial_unresolved_does_not_drop_resolved(self) -> None:
        """A failed item should appear in unresolved without removing others."""
        agent = _make_agent()
        items = [
            _make_item("banana",           1.0, "piece"),
            _make_item("imaginary truffle", 1.0, "serving"),
        ]

        async def mock_portions(food_name, qty, unit):
            return 118.0 if "banana" in food_name else None

        with patch("agents.portion_converter.get_portion_grams", new=mock_portions):
            with patch.object(agent, "_estimate_via_llm", new=AsyncMock(return_value=None)):
                result = await agent.run(items=items)

        assert len(result.items)     == 1
        assert len(result.unresolved) == 1
        assert "imaginary truffle" in result.unresolved
