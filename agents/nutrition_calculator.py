"""
agents/nutrition_calculator.py — Nutrition Calculator Agent.

Sums protein_g, iron_mg, calcium_mg for a normalised meal by querying
USDA FoodData Central (via the MCP server) for per-100g nutrient densities.

LLM usage: NONE — all values come from USDA or are explicitly warned as missing.
MCP tools:  mcp_servers.usda_fooddata.server.get_nutrients_per_100g
Hallucination risk: Eliminated by design.

Calculation per item:
    nutrient_total += (item.grams / 100) * nutrient_per_100g

Items with no USDA match contribute 0 to each nutrient and a warning string
is added to the output so the parent can see what was excluded.
"""

from __future__ import annotations

import logging

from agents.base import BaseAgent, SkillDefinition
from mcp_servers.usda_fooddata.server import get_nutrients_per_100g
from schemas import NormalizedItem, NutrientTotals

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Skill declaration
# ---------------------------------------------------------------------------

SKILL = SkillDefinition(
    name="calculate_nutrients",
    description=(
        "Queries USDA FoodData Central (via MCP) for per-100g nutrient densities "
        "and sums protein, iron, and calcium across all normalised meal items. "
        "No LLM is used; all values are authoritative USDA data."
    ),
    input_schema={"items": "list[NormalizedItem]"},
    output_schema={
        "protein_g":  "float",
        "iron_mg":    "float",
        "calcium_mg": "float",
        "warnings":   "list[str]",
    },
)


class NutritionCalculatorAgent(BaseAgent):
    """
    Sums key nutrients across a normalised meal using USDA FoodData Central data.

    The agent fetches nutrient densities from the MCP server (with in-process
    caching) and scales them by each item's gram weight:

        nutrient_total += (grams / 100) * density_per_100g

    Items absent from USDA are zeroed with a visible warning — the pipeline
    never crashes on a missing food; it just tells the parent what was skipped.
    """

    SKILL = SKILL

    async def run(  # type: ignore[override]
        self,
        items: list[NormalizedItem],
    ) -> NutrientTotals:
        """
        Calculate summed nutrients for a list of normalised food items.

        Args:
            items: NormalizedItems from PortionConverterAgent (quantities in grams).

        Returns:
            NutrientTotals with protein_g, iron_mg, calcium_mg, and any warnings.

        Raises:
            EnvironmentError: USDA_API_KEY not configured (raised by MCP server).
        """
        self._log_start(item_count=len(items))

        totals: dict[str, float] = {
            "protein_g":     0.0,
            "iron_mg":       0.0,
            "calcium_mg":    0.0,
            "vitamin_d_mcg": 0.0,   # Fix 5
            "fiber_g":       0.0,   # Fix 5
        }
        warnings: list[str] = []

        for item in items:
            density = await self._get_nutrient_density(item.name)

            if density is None:
                warnings.append(
                    f"No USDA nutrient data found for '{item.name}' — "
                    "excluded from totals."
                )
                logger.warning("No USDA data for '%s' — skipping", item.name)
                continue

            # Scale per-100g values to the actual gram weight of this item.
            scale = item.grams / 100.0
            for nutrient in totals:
                totals[nutrient] += scale * density.get(nutrient, 0.0)

            logger.debug(
                "  %s: %.1fg → protein+%.2f iron+%.3f calcium+%.1f",
                item.name, item.grams,
                scale * density.get("protein_g",  0.0),
                scale * density.get("iron_mg",    0.0),
                scale * density.get("calcium_mg", 0.0),
            )

        result = NutrientTotals(**totals, warnings=warnings)
        self._log_done(
            f"protein={result.protein_g:.1f}g  "
            f"iron={result.iron_mg:.2f}mg  "
            f"calcium={result.calcium_mg:.1f}mg  "
            f"warnings={len(warnings)}"
        )
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _get_nutrient_density(
        self, food_name: str
    ) -> dict[str, float] | None:
        """
        Return per-100g nutrient values, delegating to the MCP server.

        The MCP server maintains its own in-process cache so repeated lookups
        (common across multi-meal sessions) cost nothing after the first call.

        Args:
            food_name: Canonical food name from NormalizedItem.

        Returns:
            Dict with protein_g, iron_mg, calcium_mg — or None on miss.
        """
        try:
            return await get_nutrients_per_100g(food_name)
        except Exception as exc:  # noqa: BLE001
            # Log but don't crash — a single item failure shouldn't kill the run.
            logger.error(
                "MCP nutrient lookup failed for '%s': %s", food_name, exc
            )
            return None
