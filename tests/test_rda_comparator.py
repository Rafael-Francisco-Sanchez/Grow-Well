"""
tests/test_rda_comparator.py — Unit tests for RDAComparatorAgent.

These tests are entirely synchronous and require no LLM or MCP connectivity.
They should pass from Day 2 onward and serve as the first regression safety net.

Run with: pytest tests/test_rda_comparator.py -v
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from agents.rda_comparator import RDAComparatorAgent
from schemas import NutrientStatus, NutrientTotals


# ---------------------------------------------------------------------------
# Fixture: a real-enough session mock (RDAComparatorAgent never uses session)
# ---------------------------------------------------------------------------


@pytest.fixture
def agent() -> RDAComparatorAgent:
    return RDAComparatorAgent(session_service=MagicMock())


# ---------------------------------------------------------------------------
# Age band resolution
# ---------------------------------------------------------------------------


class TestAgeBandResolution:
    def test_age_2_maps_to_band_2_4(self, agent: RDAComparatorAgent) -> None:
        result = agent.run(
            nutrients=NutrientTotals(protein_g=0, iron_mg=0, calcium_mg=0),
            child_age_years=2,
        )
        assert result.age_band.value == "2-4"

    def test_age_4_maps_to_band_2_4(self, agent: RDAComparatorAgent) -> None:
        result = agent.run(
            nutrients=NutrientTotals(protein_g=0, iron_mg=0, calcium_mg=0),
            child_age_years=4,
        )
        assert result.age_band.value == "2-4"

    def test_age_5_maps_to_band_5_10(self, agent: RDAComparatorAgent) -> None:
        """Age 5 is the boundary between the two supported bands."""
        result = agent.run(
            nutrients=NutrientTotals(protein_g=0, iron_mg=0, calcium_mg=0),
            child_age_years=5,
        )
        assert result.age_band.value == "5-10"

    def test_age_10_maps_to_band_5_10(self, agent: RDAComparatorAgent) -> None:
        result = agent.run(
            nutrients=NutrientTotals(protein_g=0, iron_mg=0, calcium_mg=0),
            child_age_years=10,
        )
        assert result.age_band.value == "5-10"

    def test_age_1_raises(self, agent: RDAComparatorAgent) -> None:
        """Age 1 is below the supported minimum of 2."""
        with pytest.raises(ValueError, match="outside the supported range"):
            agent.run(
                nutrients=NutrientTotals(protein_g=0, iron_mg=0, calcium_mg=0),
                child_age_years=1,
            )

    def test_age_11_raises(self, agent: RDAComparatorAgent) -> None:
        """Age 11 is above the supported maximum of 10."""
        with pytest.raises(ValueError, match="outside the supported range"):
            agent.run(
                nutrients=NutrientTotals(protein_g=0, iron_mg=0, calcium_mg=0),
                child_age_years=11,
            )

    def test_age_0_raises(self, agent: RDAComparatorAgent) -> None:
        with pytest.raises(ValueError):
            agent.run(
                nutrients=NutrientTotals(protein_g=0, iron_mg=0, calcium_mg=0),
                child_age_years=0,
            )


# ---------------------------------------------------------------------------
# Status classification
# ---------------------------------------------------------------------------


class TestStatusClassification:
    def test_zero_nutrients_all_critical(self, agent: RDAComparatorAgent) -> None:
        """All zeros should yield CRITICAL for every nutrient."""
        result = agent.run(
            nutrients=NutrientTotals(protein_g=0.0, iron_mg=0.0, calcium_mg=0.0),
            child_age_years=5,
        )
        for gap in result.gaps:
            assert gap.status == NutrientStatus.CRITICAL, (
                f"{gap.nutrient} should be CRITICAL at 0%, got {gap.status}"
            )

    def test_full_rda_all_ok(self, agent: RDAComparatorAgent) -> None:
        """Meeting exactly 100% of RDA should yield OK for all nutrients."""
        result = agent.run(
            nutrients=NutrientTotals(
                protein_g=19.0, fats_g=50.0, carbohydrates_g=130.0, fiber_g=25.0,
                vitamin_a_mcg=400.0, vitamin_b6_mg=0.6, vitamin_b12_mcg=1.2,
                vitamin_c_mg=25.0, vitamin_d_mcg=15.0, vitamin_e_mg=7.0, vitamin_k_mcg=55.0,
                calcium_mg=1000.0, magnesium_mg=130.0, potassium_mg=2300.0,
                iron_mg=10.0, zinc_mg=5.0, iodine_mcg=90.0,
            ),
            child_age_years=5,
        )
        for gap in result.gaps:
            assert gap.status == NutrientStatus.OK, (
                f"{gap.nutrient} should be OK at 100%, got {gap.status}"
            )

    def test_low_boundary_exactly_40_pct(self, agent: RDAComparatorAgent) -> None:
        """Exactly 40% should be LOW (not CRITICAL)."""
        # Age 5 (4-8): iron RDA = 10mg → 40% = 4mg
        result = agent.run(
            nutrients=NutrientTotals(protein_g=19.0, iron_mg=4.0, calcium_mg=1000.0),
            child_age_years=5,
        )
        iron_gap = next(g for g in result.gaps if g.nutrient == "iron")
        assert iron_gap.status == NutrientStatus.LOW

    def test_critical_below_40_pct(self, agent: RDAComparatorAgent) -> None:
        """Just below 40% should be CRITICAL."""
        # Age 5 (4-8): iron RDA = 10mg → 3.9mg = 39%
        result = agent.run(
            nutrients=NutrientTotals(protein_g=19.0, iron_mg=3.9, calcium_mg=1000.0),
            child_age_years=5,
        )
        iron_gap = next(g for g in result.gaps if g.nutrient == "iron")
        assert iron_gap.status == NutrientStatus.CRITICAL

    def test_ok_boundary_exactly_80_pct(self, agent: RDAComparatorAgent) -> None:
        """Exactly 80% should be OK."""
        # Age 5: protein RDA = 19g → 80% = 15.2g
        result = agent.run(
            nutrients=NutrientTotals(protein_g=15.2, iron_mg=10.0, calcium_mg=1000.0),
            child_age_years=5,
        )
        protein_gap = next(g for g in result.gaps if g.nutrient == "protein")
        assert protein_gap.status == NutrientStatus.OK


# ---------------------------------------------------------------------------
# Output completeness
# ---------------------------------------------------------------------------


class TestOutputCompleteness:
    def test_always_returns_all_gaps(self, agent: RDAComparatorAgent) -> None:
        """There should be exactly 17 gap results."""
        result = agent.run(
            nutrients=NutrientTotals(
                protein_g=10.0, fats_g=10.0, carbohydrates_g=50.0, fiber_g=10.0,
                vitamin_a_mcg=100.0, vitamin_b6_mg=0.2, vitamin_b12_mcg=0.5,
                vitamin_c_mg=10.0, vitamin_d_mcg=5.0, vitamin_e_mg=2.0, vitamin_k_mcg=10.0,
                calcium_mg=500.0, magnesium_mg=50.0, potassium_mg=1000.0,
                iron_mg=5.0, zinc_mg=2.0, iodine_mcg=30.0,
            ),
            child_age_years=7,
        )
        assert len(result.gaps) == 17
        nutrient_names = {g.nutrient for g in result.gaps}
        assert "protein" in nutrient_names
        assert "fats" in nutrient_names
        assert "carbohydrates" in nutrient_names
        assert "fiber" in nutrient_names
        assert "vitamin_a" in nutrient_names
        assert "vitamin_b6" in nutrient_names
        assert "vitamin_b12" in nutrient_names
        assert "vitamin_c" in nutrient_names
        assert "vitamin_d" in nutrient_names
        assert "vitamin_e" in nutrient_names
        assert "vitamin_k" in nutrient_names
        assert "calcium" in nutrient_names
        assert "magnesium" in nutrient_names
        assert "potassium" in nutrient_names
        assert "iron" in nutrient_names
        assert "zinc" in nutrient_names
        assert "iodine" in nutrient_names

    def test_pct_met_is_rounded(self, agent: RDAComparatorAgent) -> None:
        """pct_met should be rounded to 2 decimal places."""
        result = agent.run(
            nutrients=NutrientTotals(protein_g=10.0, iron_mg=3.333, calcium_mg=333.0),
            child_age_years=5,
        )
        for gap in result.gaps:
            assert gap.pct_met == round(gap.pct_met, 2)
