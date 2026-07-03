"""
schemas.py — GrowWell inter-agent data contracts.

All data flowing between agents is typed and validated here.
Agents must consume and produce these models exclusively; they never
pass raw dicts across pipeline boundaries.

Design principles:
  - Every inter-agent model is immutable (frozen=True) to prevent accidental
    mutation as data travels through the shared session.
  - Optional fields carry explicit defaults so callers never get AttributeError.
  - GrowWellResponse is the single object exposed to the API / UI layer.
  - DailySession enables multi-meal accumulation across one day.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class NutrientStatus(str, Enum):
    """Traffic-light classification for a single nutrient gap."""
    OK       = "ok"        # >= 80 % of RDA met
    LOW      = "low"       # 40–79 % of RDA met
    CRITICAL = "critical"  # < 40 % of RDA met


class AgeBand(str, Enum):
    """
    Valid age bands for DRI lookup. Matches keys in rda_table.py.
    GrowWell supports children aged 2–10 only.
    """
    BAND_2_4  = "2-4"    # Ages 2–4  (NIH 1–3 DRI group)
    BAND_5_10 = "5-10"   # Ages 5–10 (NIH 4–8 DRI group)


# ---------------------------------------------------------------------------
# Stage 1 — Meal Parser output
# ---------------------------------------------------------------------------


class ParsedItem(BaseModel, frozen=True):
    """
    A single food item extracted from natural-language meal input.
    Produced by: MealParserAgent  |  Consumed by: PortionConverterAgent
    """
    name:         str            = Field(..., description="Canonical food name")
    raw_quantity: float          = Field(..., gt=0)
    unit:         str            = Field(..., description="Unit as spoken")
    prep_method:  Optional[str]  = Field(None)
    confidence:   float          = Field(..., ge=0.0, le=1.0)


class MealParserOutput(BaseModel, frozen=True):
    """Complete output from the Meal Parser stage."""
    items:     List[ParsedItem] = Field(default_factory=list)
    raw_input: str              = Field(...)
    locale:    str              = Field(default="en-US")


# ---------------------------------------------------------------------------
# Stage 2 — Portion Converter output
# ---------------------------------------------------------------------------


class NormalizedItem(BaseModel, frozen=True):
    """
    A food item with its quantity expressed in grams.
    Produced by: PortionConverterAgent  |  Consumed by: NutritionCalculatorAgent
    """
    name:     str         = Field(...)
    grams:    float       = Field(..., gt=0)
    source:   str         = Field(..., description="'usda_table' | 'llm_estimate' | 'direct'")
    original: ParsedItem  = Field(..., description="Original parsed item for traceability")


class PortionConverterOutput(BaseModel, frozen=True):
    """Complete output from the Portion Converter stage."""
    items:      List[NormalizedItem] = Field(default_factory=list)
    unresolved: List[str]            = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 3 — Nutrition Calculator output
# ---------------------------------------------------------------------------


class NutrientTotals(BaseModel, frozen=True):
    """
    Summed nutrients across all normalised items in a meal.
    Produced by: NutritionCalculatorAgent  |  Consumed by: RDAComparatorAgent

    Nutrient fields (all >= 0):
      protein_g      — grams of protein
      iron_mg        — milligrams of iron
      calcium_mg     — milligrams of calcium
      vitamin_d_mcg  — micrograms of vitamin D  (Fix 5 — new)
      fiber_g        — grams of dietary fibre   (Fix 5 — new)
    """
    protein_g:        float      = Field(..., ge=0.0)
    fats_g:           float      = Field(default=0.0, ge=0.0)
    carbohydrates_g:  float      = Field(default=0.0, ge=0.0)
    fiber_g:          float      = Field(default=0.0, ge=0.0)
    vitamin_a_mcg:    float      = Field(default=0.0, ge=0.0)
    vitamin_b6_mg:    float      = Field(default=0.0, ge=0.0)
    vitamin_b12_mcg:  float      = Field(default=0.0, ge=0.0)
    vitamin_c_mg:     float      = Field(default=0.0, ge=0.0)
    vitamin_d_mcg:    float      = Field(default=0.0, ge=0.0)
    vitamin_e_mg:     float      = Field(default=0.0, ge=0.0)
    vitamin_k_mcg:    float      = Field(default=0.0, ge=0.0)
    calcium_mg:       float      = Field(..., ge=0.0)
    magnesium_mg:     float      = Field(default=0.0, ge=0.0)
    potassium_mg:     float      = Field(default=0.0, ge=0.0)
    iron_mg:          float      = Field(..., ge=0.0)
    zinc_mg:          float      = Field(default=0.0, ge=0.0)
    iodine_mcg:       float      = Field(default=0.0, ge=0.0)
    warnings:         List[str]  = Field(default_factory=list)

    def add(self, other: "NutrientTotals") -> "NutrientTotals":
        """
        Return a new NutrientTotals with all nutrient fields summed.

        Used by DailySession to accumulate nutrients across multiple meals.
        Warnings from both operands are concatenated.
        """
        return NutrientTotals(
            protein_g=        round(self.protein_g        + other.protein_g,        3),
            fats_g=           round(self.fats_g           + other.fats_g,           3),
            carbohydrates_g=  round(self.carbohydrates_g  + other.carbohydrates_g,  3),
            fiber_g=          round(self.fiber_g          + other.fiber_g,          2),
            vitamin_a_mcg=    round(self.vitamin_a_mcg    + other.vitamin_a_mcg,    2),
            vitamin_b6_mg=    round(self.vitamin_b6_mg    + other.vitamin_b6_mg,    3),
            vitamin_b12_mcg=  round(self.vitamin_b12_mcg  + other.vitamin_b12_mcg,  3),
            vitamin_c_mg=     round(self.vitamin_c_mg     + other.vitamin_c_mg,     2),
            vitamin_d_mcg=    round(self.vitamin_d_mcg    + other.vitamin_d_mcg,    2),
            vitamin_e_mg=     round(self.vitamin_e_mg     + other.vitamin_e_mg,     2),
            vitamin_k_mcg=    round(self.vitamin_k_mcg    + other.vitamin_k_mcg,    2),
            calcium_mg=       round(self.calcium_mg       + other.calcium_mg,       1),
            magnesium_mg=     round(self.magnesium_mg     + other.magnesium_mg,     1),
            potassium_mg=     round(self.potassium_mg     + other.potassium_mg,     1),
            iron_mg=          round(self.iron_mg          + other.iron_mg,          3),
            zinc_mg=          round(self.zinc_mg          + other.zinc_mg,          2),
            iodine_mcg=       round(self.iodine_mcg       + other.iodine_mcg,       2),
            warnings=         self.warnings + other.warnings,
        )

    @classmethod
    def zero(cls) -> "NutrientTotals":
        """Return a zeroed NutrientTotals — the identity element for add()."""
        return cls(
            protein_g=0.0, fats_g=0.0, carbohydrates_g=0.0, fiber_g=0.0,
            vitamin_a_mcg=0.0, vitamin_b6_mg=0.0, vitamin_b12_mcg=0.0,
            vitamin_c_mg=0.0, vitamin_d_mcg=0.0, vitamin_e_mg=0.0, vitamin_k_mcg=0.0,
            calcium_mg=0.0, magnesium_mg=0.0, potassium_mg=0.0, iron_mg=0.0, zinc_mg=0.0, iodine_mcg=0.0,
        )


# ---------------------------------------------------------------------------
# Stage 4 — RDA Comparator output
# ---------------------------------------------------------------------------


class GapResult(BaseModel, frozen=True):
    """
    Gap analysis for a single nutrient vs. the child's age-band RDA.
    Produced by: RDAComparatorAgent (deterministic)  |  Consumed by: RecommendationAgent
    """
    nutrient: str            = Field(..., description="'protein'|'iron'|'calcium'|'vitamin_d'|'fiber'")
    actual:   float          = Field(..., ge=0.0)
    target:   float          = Field(..., gt=0.0)
    pct_met:  float          = Field(..., ge=0.0)
    status:   NutrientStatus = Field(...)

    @field_validator("pct_met", mode="before")
    @classmethod
    def round_pct(cls, v: float) -> float:
        return round(v, 2)


class RDAComparatorOutput(BaseModel, frozen=True):
    """Complete output from the RDA Comparator stage."""
    gaps:            List[GapResult] = Field(default_factory=list)
    age_band:        AgeBand         = Field(...)
    child_age_years: int             = Field(..., ge=2, le=10)


# ---------------------------------------------------------------------------
# Stage 5 — Recommendation Agent output
# ---------------------------------------------------------------------------


class Recommendation(BaseModel, frozen=True):
    """
    A single actionable food suggestion targeting a specific nutrient gap.
    Produced by: RecommendationAgent  |  Consumed by: ExplanationAgent
    """
    nutrient:   str            = Field(...)
    suggestion: str            = Field(...)
    priority:   int            = Field(..., ge=1)
    gap_status: NutrientStatus = Field(...)


class RecommendationOutput(BaseModel, frozen=True):
    """Complete output from the Recommendation Agent stage."""
    recommendations: List[Recommendation] = Field(default_factory=list)
    meal_context:    str                   = Field(...)


# ---------------------------------------------------------------------------
# Stage 6 — Explanation Agent output
# ---------------------------------------------------------------------------


class ExplanationOutput(BaseModel, frozen=True):
    """
    Parent-facing narrative produced by the Explanation Agent.
    Produced by: ExplanationAgent  |  Consumed by: GrowWellResponse
    """
    summary:       str        = Field(...)
    tips:          List[str]  = Field(...)
    encouragement: str        = Field(...)


# ---------------------------------------------------------------------------
# Multi-meal session (Fix 4)
# ---------------------------------------------------------------------------


class MealRecord(BaseModel, frozen=True):
    """
    A single logged meal within a DailySession.

    Stores the original input, the computed nutrients, and a timestamp so
    the history endpoint can display meals in order.
    """
    meal_id:     str           = Field(default_factory=lambda: str(uuid4())[:8])
    description: str           = Field(..., description="Original NL meal description")
    logged_at:   datetime      = Field(default_factory=lambda: datetime.now(timezone.utc))
    nutrients:   NutrientTotals = Field(...)
    gaps:        List[GapResult] = Field(default_factory=list)
    warnings:    List[str]      = Field(default_factory=list)


class DailySession(BaseModel):
    """
    Accumulates nutrient totals across multiple meals logged in one day.

    This is the state object stored server-side (keyed by session_id).
    The API layer creates one DailySession per child per day and passes
    session_id on every subsequent /analyse call.

    Usage:
        session = DailySession(child_age_years=6)
        session.add_meal(meal_record)
        daily_gaps = session.daily_gaps   # re-evaluated after every add
    """
    session_id:      str              = Field(default_factory=lambda: str(uuid4()))
    child_age_years: int              = Field(..., ge=2, le=10)
    created_at:      datetime         = Field(default_factory=lambda: datetime.now(timezone.utc))
    meals:           List[MealRecord] = Field(default_factory=list)

    # Running daily total — updated by add_meal()
    daily_totals: NutrientTotals = Field(default_factory=NutrientTotals.zero)

    def add_meal(self, record: MealRecord) -> None:
        """
        Append a MealRecord and update the running daily totals.

        Args:
            record: Completed MealRecord from a single pipeline run.
        """
        self.meals.append(record)
        self.daily_totals = self.daily_totals.add(record.nutrients)

    @property
    def meal_count(self) -> int:
        """Number of meals logged in this session."""
        return len(self.meals)

    @property
    def daily_gaps(self) -> List[GapResult]:
        """
        Re-evaluate gaps against the accumulated daily totals.

        Returns an empty list until at least one meal has been added.
        Delegates to RDAComparatorAgent logic — but we import it lazily
        to avoid a circular import (agents → schemas → agents).
        """
        if not self.meals:
            return []
        # Lazy import to avoid circular dependency
        from agents.rda_comparator import RDAComparatorAgent
        from unittest.mock import MagicMock
        comparator = RDAComparatorAgent(session_service=MagicMock())
        result = comparator.run(
            nutrients=self.daily_totals,
            child_age_years=self.child_age_years,
        )
        return result.gaps


# ---------------------------------------------------------------------------
# Top-level pipeline response
# ---------------------------------------------------------------------------


class GrowWellResponse(BaseModel):
    """
    The single object returned to the API / UI layer for a single meal analysis.

    For daily accumulation, clients should also call GET /session/{session_id}
    which returns a DailySession with the running totals.
    """
    # Happy-path fields
    nutrients:      Optional[NutrientTotals]  = None
    gaps:           Optional[List[GapResult]] = None
    summary:        Optional[str]             = None
    tips:           Optional[List[str]]       = None
    encouragement:  Optional[str]             = None

    # Session tracking (populated when session_id is provided to /analyse)
    session_id:     Optional[str]             = None
    meal_id:        Optional[str]             = None

    # Transparency
    warnings: List[str] = Field(default_factory=list)

    # Error — if set, all other fields should be treated as unreliable
    error: Optional[str] = Field(None)

    @property
    def has_error(self) -> bool:
        return self.error is not None
