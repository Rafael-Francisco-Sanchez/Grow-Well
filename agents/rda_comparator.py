"""
agents/rda_comparator.py — RDA Comparator Agent.

Compares a meal's NutrientTotals against the child's age-band DRI targets
and produces a per-nutrient gap analysis.

LLM usage: NONE — fully deterministic arithmetic.
MCP tools:  None.
Hallucination risk: Zero — all targets come from the hardcoded rda_table.py.

This agent is synchronous (no I/O) and run() is a regular method.
It is kept as a class for consistency with the rest of the pipeline.
"""

from __future__ import annotations

from agents.base import BaseAgent, SkillDefinition
from data.rda_table import THRESHOLD_LOW, THRESHOLD_OK, get_rda, resolve_age_band
from schemas import AgeBand, GapResult, NutrientTotals, NutrientStatus, RDAComparatorOutput

SKILL = SkillDefinition(
    name="compare_to_rda",
    description=(
        "Compares a meal's nutrient totals to the child's age-appropriate DRI "
        "targets (NIH 2020). Returns a per-nutrient gap with traffic-light status. "
        "Fully deterministic — no LLM, no I/O."
    ),
    input_schema={
        "nutrients":        "NutrientTotals",
        "child_age_years":  "int (2–10)",
    },
    output_schema={
        "gaps":            "list[GapResult]",
        "age_band":        "AgeBand",
        "child_age_years": "int",
    },
)

# Maps NutrientTotals field name → (display_name, unit_label)
# Add a row here when extending with new nutrients.
_NUTRIENT_MAP: dict[str, tuple[str, str]] = {
    "protein_g":        ("protein",        "g"),
    "fats_g":           ("fats",           "g"),
    "carbohydrates_g":  ("carbohydrates",  "g"),
    "fiber_g":          ("fiber",          "g"),
    "vitamin_a_mcg":    ("vitamin_a",      "mcg"),
    "vitamin_b6_mg":    ("vitamin_b6",     "mg"),
    "vitamin_b12_mcg":  ("vitamin_b12",    "mcg"),
    "vitamin_c_mg":     ("vitamin_c",      "mg"),
    "vitamin_d_mcg":    ("vitamin_d",      "mcg"),
    "vitamin_e_mg":     ("vitamin_e",      "mg"),
    "vitamin_k_mcg":    ("vitamin_k",      "mcg"),
    "calcium_mg":       ("calcium",        "mg"),
    "magnesium_mg":     ("magnesium",      "mg"),
    "potassium_mg":     ("potassium",      "mg"),
    "iron_mg":          ("iron",           "mg"),
    "zinc_mg":          ("zinc",           "mg"),
    "iodine_mcg":       ("iodine",         "mcg"),
}


class RDAComparatorAgent(BaseAgent):
    """
    Deterministic nutrient gap calculator.

    Compares each nutrient in NutrientTotals against the RDA for the child's
    age band and assigns a NutrientStatus (OK / LOW / CRITICAL).
    Supports all five MVP nutrients: protein, iron, calcium, vitamin D, fiber.
    """

    SKILL = SKILL

    def run(  # type: ignore[override]  # sync — no async needed
        self,
        nutrients: NutrientTotals,
        child_age_years: int,
    ) -> RDAComparatorOutput:
        """
        Compare meal nutrients to age-appropriate RDA targets.

        Args:
            nutrients:        Summed nutrient totals from NutritionCalculatorAgent.
            child_age_years:  Child's age in whole years (2–10 inclusive).

        Returns:
            RDAComparatorOutput with one GapResult per nutrient and resolved age band.

        Raises:
            ValueError: If child_age_years is outside 2–10.
        """
        self._log_start(age=child_age_years)

        age_band: AgeBand = resolve_age_band(child_age_years)
        rda = get_rda(child_age_years)

        gaps: list[GapResult] = []

        for field_name, (display_name, _unit) in _NUTRIENT_MAP.items():
            actual: float = getattr(nutrients, field_name, 0.0)
            target: float = rda[field_name]  # type: ignore[literal-required]

            pct_met = (actual / target * 100.0) if target > 0 else 0.0
            status  = self._classify(pct_met)

            gaps.append(GapResult(
                nutrient=display_name,
                actual=actual,
                target=target,
                pct_met=pct_met,
                status=status,
            ))

        self._log_done(f"{len(gaps)} nutrients evaluated, band={age_band}")
        return RDAComparatorOutput(
            gaps=gaps,
            age_band=age_band,
            child_age_years=child_age_years,
        )

    @staticmethod
    def _classify(pct_met: float) -> NutrientStatus:
        """
        Assign a traffic-light status from a percentage-of-RDA-met value.

        Thresholds (from data/rda_table.py):
          >= THRESHOLD_OK  (80 %) → OK
          >= THRESHOLD_LOW (40 %) → LOW
          <  THRESHOLD_LOW        → CRITICAL
        """
        if pct_met >= THRESHOLD_OK:
            return NutrientStatus.OK
        elif pct_met >= THRESHOLD_LOW:
            return NutrientStatus.LOW
        else:
            return NutrientStatus.CRITICAL
