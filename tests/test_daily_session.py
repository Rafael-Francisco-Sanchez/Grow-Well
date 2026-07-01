"""
tests/test_daily_session.py — Unit tests for DailySession and NutrientTotals.add().

No LLM or MCP calls needed — these are pure schema/logic tests.

Run with: pytest tests/test_daily_session.py -v
"""

from __future__ import annotations

import pytest
from datetime import datetime

from schemas import (
    AgeBand,
    DailySession,
    GapResult,
    MealRecord,
    NutrientStatus,
    NutrientTotals,
)


# ---------------------------------------------------------------------------
# NutrientTotals.add()
# ---------------------------------------------------------------------------

class TestNutrientTotalsAdd:

    def test_add_sums_all_fields(self) -> None:
        a = NutrientTotals(protein_g=10.0, iron_mg=3.0, calcium_mg=300.0,
                           vitamin_d_mcg=2.0, fiber_g=5.0)
        b = NutrientTotals(protein_g=8.0,  iron_mg=2.5, calcium_mg=200.0,
                           vitamin_d_mcg=1.5, fiber_g=3.5)
        result = a.add(b)

        assert result.protein_g     == pytest.approx(18.0,  abs=0.01)
        assert result.iron_mg       == pytest.approx(5.5,   abs=0.01)
        assert result.calcium_mg    == pytest.approx(500.0, abs=0.1)
        assert result.vitamin_d_mcg == pytest.approx(3.5,   abs=0.01)
        assert result.fiber_g       == pytest.approx(8.5,   abs=0.01)

    def test_add_concatenates_warnings(self) -> None:
        a = NutrientTotals(protein_g=5.0, iron_mg=1.0, calcium_mg=100.0,
                           warnings=["Warning A"])
        b = NutrientTotals(protein_g=5.0, iron_mg=1.0, calcium_mg=100.0,
                           warnings=["Warning B", "Warning C"])
        result = a.add(b)

        assert len(result.warnings) == 3
        assert "Warning A" in result.warnings
        assert "Warning B" in result.warnings
        assert "Warning C" in result.warnings

    def test_add_is_commutative_on_nutrients(self) -> None:
        a = NutrientTotals(protein_g=10.0, iron_mg=3.0, calcium_mg=300.0)
        b = NutrientTotals(protein_g=5.0,  iron_mg=1.5, calcium_mg=150.0)
        assert a.add(b).protein_g == pytest.approx(b.add(a).protein_g)
        assert a.add(b).iron_mg   == pytest.approx(b.add(a).iron_mg)

    def test_add_zero_is_identity(self) -> None:
        a    = NutrientTotals(protein_g=15.0, iron_mg=7.0, calcium_mg=800.0,
                              vitamin_d_mcg=3.0, fiber_g=12.0)
        zero = NutrientTotals.zero()
        result = a.add(zero)

        assert result.protein_g     == pytest.approx(a.protein_g)
        assert result.iron_mg       == pytest.approx(a.iron_mg)
        assert result.calcium_mg    == pytest.approx(a.calcium_mg)
        assert result.vitamin_d_mcg == pytest.approx(a.vitamin_d_mcg)
        assert result.fiber_g       == pytest.approx(a.fiber_g)

    def test_zero_factory(self) -> None:
        z = NutrientTotals.zero()
        assert z.protein_g     == 0.0
        assert z.iron_mg       == 0.0
        assert z.calcium_mg    == 0.0
        assert z.vitamin_d_mcg == 0.0
        assert z.fiber_g       == 0.0
        assert z.warnings      == []

    def test_add_three_meals(self) -> None:
        """Chained add() across three meals should accumulate correctly."""
        breakfast = NutrientTotals(protein_g=8.0,  iron_mg=2.0, calcium_mg=200.0)
        lunch     = NutrientTotals(protein_g=15.0, iron_mg=3.5, calcium_mg=300.0)
        dinner    = NutrientTotals(protein_g=25.0, iron_mg=4.0, calcium_mg=450.0)
        daily     = breakfast.add(lunch).add(dinner)

        assert daily.protein_g  == pytest.approx(48.0, abs=0.01)
        assert daily.iron_mg    == pytest.approx(9.5,  abs=0.01)
        assert daily.calcium_mg == pytest.approx(950.0, abs=0.1)

    def test_add_returns_new_instance(self) -> None:
        """add() must not mutate either operand (frozen model)."""
        a = NutrientTotals(protein_g=10.0, iron_mg=2.0, calcium_mg=100.0)
        b = NutrientTotals(protein_g=5.0,  iron_mg=1.0, calcium_mg=50.0)
        _ = a.add(b)

        assert a.protein_g == 10.0  # unchanged
        assert b.protein_g == 5.0   # unchanged


# ---------------------------------------------------------------------------
# DailySession
# ---------------------------------------------------------------------------

def _make_record(protein: float, iron: float, calcium: float) -> MealRecord:
    nutrients = NutrientTotals(protein_g=protein, iron_mg=iron, calcium_mg=calcium)
    return MealRecord(description="test meal", nutrients=nutrients)


class TestDailySession:

    def test_new_session_has_zero_totals(self) -> None:
        session = DailySession(child_age_years=5)
        assert session.daily_totals.protein_g  == 0.0
        assert session.daily_totals.iron_mg    == 0.0
        assert session.daily_totals.calcium_mg == 0.0

    def test_new_session_has_no_meals(self) -> None:
        session = DailySession(child_age_years=5)
        assert session.meal_count == 0
        assert session.meals      == []

    def test_add_meal_increments_count(self) -> None:
        session = DailySession(child_age_years=5)
        session.add_meal(_make_record(10.0, 3.0, 300.0))

        assert session.meal_count == 1

    def test_add_meal_updates_totals(self) -> None:
        session = DailySession(child_age_years=5)
        session.add_meal(_make_record(10.0, 3.0, 300.0))
        session.add_meal(_make_record(15.0, 4.0, 400.0))

        assert session.daily_totals.protein_g  == pytest.approx(25.0, abs=0.01)
        assert session.daily_totals.iron_mg    == pytest.approx(7.0,  abs=0.01)
        assert session.daily_totals.calcium_mg == pytest.approx(700.0, abs=0.1)

    def test_add_meal_stores_record(self) -> None:
        session = DailySession(child_age_years=5)
        record  = _make_record(10.0, 3.0, 300.0)
        session.add_meal(record)

        assert session.meals[0] is record

    def test_add_three_meals_cumulative(self) -> None:
        session = DailySession(child_age_years=7)
        session.add_meal(_make_record(8.0,  2.0, 200.0))
        session.add_meal(_make_record(12.0, 3.0, 300.0))
        session.add_meal(_make_record(20.0, 4.0, 500.0))

        assert session.meal_count             == 3
        assert session.daily_totals.protein_g == pytest.approx(40.0, abs=0.01)

    def test_session_id_is_unique(self) -> None:
        s1 = DailySession(child_age_years=5)
        s2 = DailySession(child_age_years=5)
        assert s1.session_id != s2.session_id

    def test_daily_gaps_empty_before_any_meal(self) -> None:
        session = DailySession(child_age_years=5)
        assert session.daily_gaps == []

    def test_daily_gaps_all_critical_with_zero_nutrients(self) -> None:
        session = DailySession(child_age_years=5)
        # A meal with truly zero nutrients (edge case)
        record = MealRecord(
            description="nothing",
            nutrients=NutrientTotals(protein_g=0.0, iron_mg=0.0, calcium_mg=0.0),
        )
        session.add_meal(record)
        gaps = session.daily_gaps

        assert len(gaps) > 0
        for gap in gaps:
            if gap.nutrient in ("protein", "iron", "calcium"):
                assert gap.status == NutrientStatus.CRITICAL

    def test_daily_gaps_ok_with_full_rda(self) -> None:
        """Full day meeting all targets should yield all-OK gaps."""
        # Age 5 → band 5-10: protein=19g, iron=10mg, calcium=1000mg
        session = DailySession(child_age_years=5)
        session.add_meal(_make_record(protein=19.0, iron=10.0, calcium=1000.0))
        gaps = session.daily_gaps

        for gap in gaps:
            if gap.nutrient in ("protein", "iron", "calcium"):
                assert gap.status == NutrientStatus.OK, (
                    f"{gap.nutrient} should be OK at {gap.pct_met:.1f}%"
                )

    def test_meal_record_has_unique_id(self) -> None:
        r1 = _make_record(10.0, 2.0, 200.0)
        r2 = _make_record(10.0, 2.0, 200.0)
        assert r1.meal_id != r2.meal_id

    def test_meal_record_description_preserved(self) -> None:
        nutrients = NutrientTotals(protein_g=10.0, iron_mg=2.0, calcium_mg=200.0)
        record    = MealRecord(description="oatmeal and banana", nutrients=nutrients)
        assert record.description == "oatmeal and banana"
