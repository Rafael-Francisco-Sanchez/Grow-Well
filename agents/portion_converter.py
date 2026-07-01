"""
agents/portion_converter.py — Portion Converter Agent.

Converts each ParsedItem's (quantity, unit) into a gram weight using a
four-step resolution ladder ordered by reliability and cost:

  1. Direct unit conversion  — "200g of chicken" (fixed ratio)
  2. Offline portion table   — JSON cache of ~84 common foods, zero API cost
  3. USDA FoodData API       — authoritative, costs one API call per miss
  4. LLM gram estimate       — last resort; labelled source='llm_estimate'

Items that survive none of the four steps are collected in `unresolved`
and excluded from downstream calculation with a user-visible warning.

LLM usage: Step 4 fallback only (temperature=0.0).
MCP tools:  mcp_servers.usda_fooddata.server.get_portion_grams
SDK:        google.genai (current SDK).
"""

from __future__ import annotations

import json
import logging

from agents._llm_client import call_llm
from agents.base import BaseAgent, SkillDefinition
from config import get_api_keys, settings
from mcp_servers.usda_fooddata.server import get_portion_grams
from schemas import NormalizedItem, ParsedItem, PortionConverterOutput

logger = logging.getLogger(__name__)

SKILL = SkillDefinition(
    name="convert_to_grams",
    description=(
        "Normalises food quantities to grams via a 4-step ladder: "
        "direct unit -> offline table -> USDA API -> LLM estimate."
    ),
    input_schema={"items": "list[ParsedItem]"},
    output_schema={
        "items":      "list[NormalizedItem]",
        "unresolved": "list[str]",
    },
)

# Units convertible with a fixed ratio — no food-specific lookup needed.
_DIRECT_UNIT_GRAMS: dict[str, float] = {
    "g":       1.0,
    "gram":    1.0,
    "grams":   1.0,
    "kg":      1000.0,
    "oz":      28.3495,
    "ounce":   28.3495,
    "ounces":  28.3495,
    "lb":      453.592,
    "pound":   453.592,
    "pounds":  453.592,
    "ml":      1.0,
    "l":       1000.0,
}

_LLM_ESTIMATE_SYSTEM = (
    "You are a nutritionist. Respond ONLY with a single JSON number representing "
    "the total gram weight of the food described. No units, no text, no markdown."
)


class PortionConverterAgent(BaseAgent):
    """
    Normalises ParsedItem quantities to grams via a 4-step resolution ladder.

    NormalizedItem.source records which step resolved the weight:
      'direct'       — fixed unit ratio (g, oz, lb ...)
      'usda_table'   — offline JSON cache or USDA FoodData API
      'llm_estimate' — LLM fallback (least reliable; triggers a warning)
    """

    SKILL = SKILL

    async def run(  # type: ignore[override]
        self,
        items: list[ParsedItem],
    ) -> PortionConverterOutput:
        """
        Convert a list of ParsedItems to NormalizedItems (grams).

        Args:
            items: Structured food items from MealParserAgent.

        Returns:
            PortionConverterOutput with resolved NormalizedItems and
            a list of food names that could not be converted.
        """
        self._log_start(item_count=len(items))

        resolved:   list[NormalizedItem] = []
        unresolved: list[str]            = []

        for item in items:
            norm = await self._resolve(item)
            if norm is not None:
                resolved.append(norm)
            else:
                unresolved.append(item.name)
                logger.warning("Could not resolve grams for '%s'", item.name)

        self._log_done(f"resolved={len(resolved)}  unresolved={len(unresolved)}")
        return PortionConverterOutput(items=resolved, unresolved=unresolved)

    async def _resolve(self, item: ParsedItem) -> NormalizedItem | None:
        """Run through all four resolution steps for a single item."""
        unit_key = item.unit.lower().strip()

        # Step 1 — direct unit (g, oz, lb ...)
        if unit_key in _DIRECT_UNIT_GRAMS:
            grams = round(item.raw_quantity * _DIRECT_UNIT_GRAMS[unit_key], 2)
            logger.debug("Direct unit: %s -> %.2fg", item.name, grams)
            return NormalizedItem(name=item.name, grams=grams,
                                  source="direct", original=item)

        # Steps 2 + 3 — offline table then USDA API (both live in the MCP server)
        grams = await get_portion_grams(item.name, item.raw_quantity, item.unit)
        if grams is not None:
            logger.debug("USDA/table: %s -> %.2fg", item.name, grams)
            return NormalizedItem(name=item.name, grams=grams,
                                  source="usda_table", original=item)

        # Step 4 — LLM estimate (last resort)
        grams = await self._estimate_via_llm(item)
        if grams is not None:
            logger.info("LLM estimate: %s -> %.2fg", item.name, grams)
            return NormalizedItem(name=item.name, grams=grams,
                                  source="llm_estimate", original=item)

        return None

    async def _estimate_via_llm(self, item: ParsedItem) -> float | None:
        """
        Ask the LLM for a gram weight when no table entry exists.

        Uses google.genai via the shared _llm_client helper with
        temperature=0.0 for deterministic output. Returns None if the
        response cannot be parsed as a float — never raises.
        """
        try:
            api_key = get_api_keys().google_api_key
        except EnvironmentError as exc:
            logger.warning("Could not get API key for LLM estimate: %s", exc)
            return None

        user_prompt = (
            f"{item.raw_quantity} {item.unit} of {item.name}"
        )

        raw = await call_llm(
            api_key=api_key,
            model_id=settings.models.for_agent("portion_converter"),
            system_prompt=_LLM_ESTIMATE_SYSTEM,
            user_prompt=user_prompt,
            temperature=0.0,
            max_output_tokens=16,
            caller="PortionConverterAgent",
        )

        if raw is None:
            return None

        # strip backticks in case the model wraps the number
        cleaned = raw.strip().strip("`").strip()
        try:
            return float(cleaned)
        except (ValueError, AttributeError) as exc:
            logger.warning(
                "LLM estimate parse failed for '%s': %s (raw=%r)", item.name, exc, raw
            )
            return None
