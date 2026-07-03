"""
agents/meal_parser.py — Meal Parser Agent.

Converts a raw natural-language meal description into a typed list of
ParsedItem objects using a single Gemini LLM call with strict JSON output.

LLM usage: Yes — one extraction call per pipeline run (temperature=0.1).
MCP tools:  None.
SDK:        google.genai (current SDK — replaces deprecated google.generativeai)
"""

from __future__ import annotations

import json
import logging
from typing import Any

from agents._llm_client import call_llm
from agents.base import BaseAgent, SkillDefinition
from config import get_api_keys, settings
from schemas import MealParserOutput, ParsedItem
from security.guardrails import OutputGuardrail
from security.kill_switch import KillSwitch

logger = logging.getLogger(__name__)

SKILL = SkillDefinition(
    name="parse_meal_description",
    description=(
        "Extracts food items and portions from natural language. "
        "Returns a structured list with name, quantity, unit, and confidence."
    ),
    input_schema={
        "text":   "str — raw meal description",
        "locale": "str — BCP-47 locale, default 'en-US'",
    },
    output_schema={"items": "list[ParsedItem]", "raw_input": "str", "locale": "str"},
)

_SYSTEM_PROMPT = """\
You are a precise nutritional data extractor for a child nutrition app.
Given a parent's natural-language description of their child's meal, extract
every distinct food item and return ONLY a JSON array — no markdown, no explanation.

Each element must match this schema exactly:
{
  "name":         "<canonical English food name, lowercase>",
  "raw_quantity": <positive number>,
  "unit":         "<cup|tablespoon|teaspoon|gram|ounce|slice|piece|bowl|plate|serving>",
  "prep_method":  "<boiled|fried|raw|baked|steamed|grilled|null>",
  "confidence":   <float 0.0-1.0>
}

Rules:
- Output ONLY the JSON array. Nothing else.
- Vague quantities ("some", "a bit") -> raw_quantity=1.0, confidence=0.5.
- Compound items ("cereal with milk") -> one element per component.
- If the food is ambiguous -> confidence=0.6.
- Never invent foods not mentioned by the parent.
- prep_method is null when not specified.

Examples:
Input:  "half a cup of oatmeal and a banana"
Output: [{"name":"oatmeal","raw_quantity":0.5,"unit":"cup","prep_method":null,"confidence":0.95},
         {"name":"banana","raw_quantity":1.0,"unit":"piece","prep_method":null,"confidence":0.99}]

Input:  "some pasta with tomato sauce"
Output: [{"name":"pasta","raw_quantity":1.0,"unit":"serving","prep_method":"boiled","confidence":0.5},
         {"name":"tomato sauce","raw_quantity":1.0,"unit":"serving","prep_method":null,"confidence":0.5}]

Input:  "a bowl of cereal with milk"
Output: [{"name":"cereal","raw_quantity":1.0,"unit":"bowl","prep_method":null,"confidence":0.6},
         {"name":"milk","raw_quantity":0.5,"unit":"cup","prep_method":null,"confidence":0.75}]
"""


class MealParserAgent(BaseAgent):
    """
    Parses a natural-language meal description into structured ParsedItem objects.

    Uses a single Gemini call via agents._llm_client.call_llm (google.genai SDK).
    The response is validated with Pydantic; malformed items are dropped rather
    than crashing the pipeline.
    """

    SKILL = SKILL

    async def run(  # type: ignore[override]
        self,
        text:   str,
        locale: str = "en-US",
    ) -> MealParserOutput:
        """
        Parse a meal description into structured food items.

        Args:
            text:   Raw meal description from the parent.
            locale: BCP-47 locale.

        Returns:
            MealParserOutput with items list (may be empty on failure).
        """
        self._log_start(text_length=len(text), locale=locale)
        raw_items = await self._call_llm(text, locale)
        validated = self._validate_items(raw_items)
        self._log_done(f"parsed={len(validated)} items from {len(raw_items)} candidates")
        return MealParserOutput(items=validated, raw_input=text, locale=locale)

    async def _call_llm(self, text: str, locale: str) -> list[dict[str, Any]]:
        """
        Call Gemini via the shared _llm_client helper.

        Security: kill switch guard, OutputGuardrail on raw response,
        circuit-breaker failure/success recording.

        Returns raw dicts (not yet Pydantic-validated) or [] on any failure.
        """
        if KillSwitch.llm_disabled():
            logger.warning("MealParserAgent: LLM disabled — returning empty")
            return []

        try:
            api_key = get_api_keys().google_api_key
        except EnvironmentError as exc:
            logger.error(str(exc))
            return []

        raw = await call_llm(
            api_key=api_key,
            model_id=settings.models.for_agent("meal_parser"),
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=self._build_user_prompt(text, locale),
            temperature=0.1,
            max_output_tokens=512,
            caller="MealParserAgent",
        )

        if raw is None:
            KillSwitch.record_failure()
            return []

        guard = OutputGuardrail.check(raw, "MealParserAgent")
        if not guard.passed:
            logger.warning("MealParserAgent output blocked: %s", guard.reason)
            KillSwitch.record_failure()
            return []

        try:
            data = json.loads(raw)
            if not isinstance(data, list):
                logger.warning("MealParserAgent: non-list JSON response")
                return []
            KillSwitch.record_success()
            return data
        except json.JSONDecodeError as exc:
            logger.warning("MealParserAgent JSON parse error: %s", exc)

            fallback_items = self._fallback_parse_simple_meal(text)
            if fallback_items:
                logger.info(
                    "MealParserAgent fallback parser recovered %d items",
                    len(fallback_items),
                )
                return fallback_items

            KillSwitch.record_failure()
            return []

    def _fallback_parse_simple_meal(self, text: str) -> list[dict[str, Any]]:
        """Simple rule-based fallback when LLM JSON parsing fails."""
        import re

        default_units = {
            "milk": "cup",
            "juice": "cup",
            "water": "cup",
            "rice": "cup",
            "brown rice": "cup",
            "oatmeal": "cup",
            "chicken": "serving",
            "chicken breast": "serving",
            "broccoli": "serving",
            "banana": "piece",
            "apple": "piece",
            "egg": "piece",
            "toast": "slice",
            "bread": "slice",
            "yogurt": "cup",
            "peanut butter": "tablespoon",
        }

        cleaned = text.lower()

        known_food_terms = {
            "milk", "juice", "water", "rice", "brown rice", "oatmeal",
            "chicken", "chicken breast", "broccoli", "banana", "apple",
            "egg", "toast", "bread", "yogurt", "peanut butter",
        }

        if not any(term in cleaned for term in known_food_terms):
            return []

        parts = re.split(r",| and | with |\+", cleaned)

        items = []

        for part in parts:
            name = part.strip()
            if not name:
                continue

            name = re.sub(
                r"\b(a|an|one|half|cup|glass|slice|piece|serving|of|grilled|steamed|boiled|fried|baked)\b",
                "",
                name,
            ).strip()

            name = re.sub(r"\s+", " ", name)

            if not name:
                continue

            unit = default_units.get(name, "serving")

            items.append({
                "name": name,
                "raw_quantity": 1.0,
                "unit": unit,
                "prep_method": None,
                "confidence": 0.55,
            })

        return items

    def _validate_items(self, raw_items: list[dict[str, Any]]) -> list[ParsedItem]:
        """Validate raw LLM dicts against ParsedItem; drop malformed ones silently."""
        validated: list[ParsedItem] = []
        for raw in raw_items:
            try:
                validated.append(ParsedItem(**raw))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Dropping malformed item %s: %s", raw.get("name", "?"), exc)
        return validated

    def _build_user_prompt(self, text: str, locale: str) -> str:
        """Format the user turn. Exposed for unit-testing."""
        return f"Locale: {locale}\nMeal description: {text}"
