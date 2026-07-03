"""
agents/recommendation_agent.py — Recommendation Agent.

Maps nutrient gaps to prioritised food-based action items using a constrained
Gemini LLM call.

LLM usage: One call per pipeline run (temperature=0.2).
MCP tools:  None.
SDK:        google.genai (current SDK).

Hallucination mitigations:
  1. LLM receives ONLY gap status + percentage — never raw gram values.
  2. System prompt restricts output to food suggestions only.
  3. OutputGuardrail validates raw response before JSON parse.
  4. Recommendation Pydantic model validates each item before returning.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from agents._llm_client import call_llm
from agents.base import BaseAgent, SkillDefinition
from config import get_api_keys, settings
from schemas import GapResult, NutrientStatus, Recommendation, RecommendationOutput
from security.guardrails import OutputGuardrail
from security.kill_switch import KillSwitch

logger = logging.getLogger(__name__)

SKILL = SkillDefinition(
    name="generate_recommendations",
    description=(
        "Converts nutrient gaps into prioritised food-based suggestions. "
        "LLM receives only gap percentages and status labels — never raw gram values."
    ),
    input_schema={
        "gaps":         "list[GapResult]",
        "meal_context": "str — original meal text for contextual suggestions",
    },
    output_schema={
        "recommendations": "list[Recommendation]",
        "meal_context":    "str",
    },
)

_SYSTEM_PROMPT = """\
You are a registered dietitian advising parents on children's nutrition.
You will receive a list of nutrient gaps from a child's meal analysis.

Your task: For each nutrient flagged as LOW or CRITICAL, suggest ONE specific,
practical, child-friendly food that would help address the gap.

STRICT RULES:
- Suggest ONLY common, accessible, whole foods. No supplements, vitamins, or medications.
- Do NOT mention specific gram amounts or percentages in your suggestions.
- Do NOT make medical claims, diagnoses, or recommendations to see a doctor.
- Output ONLY a valid JSON array — no markdown, no explanation, no preamble.

Output schema (one object per gap addressed, omit OK nutrients):
[{
  "nutrient":   "<protein|fats|carbohydrates|fiber|vitamin_a|vitamin_b6|vitamin_b12|vitamin_c|vitamin_d|vitamin_e|vitamin_k|calcium|magnesium|potassium|iron|zinc|iodine>",
  "suggestion": "<one practical food suggestion, max 25 words>",
  "priority":   <1 for CRITICAL, 2 for LOW>,
  "gap_status": "<critical|low>"
}]

Sort output by priority ascending (CRITICAL first).

Food sources reference:
  protein         - chicken, eggs, lentils, cheese, Greek yoghurt, peanut butter
  fats            - olive oil, avocado, butter, nuts, eggs, whole milk, seeds
  carbohydrates   - whole wheat bread, oats, sweet potatoes, brown rice, bananas, apples
  fiber           - oats, beans, lentils, fruits with skin, wholegrain bread, vegetables
  vitamin_a       - carrots, sweet potato, spinach, eggs, cantaloupe, red pepper
  vitamin_b6      - bananas, poultry, beef, chickpeas, potatoes, fortified cereals
  vitamin_b12     - beef, tuna, milk, yoghurt, cheese, eggs, fortified cereals
  vitamin_c       - oranges, strawberries, bell peppers, broccoli, kiwi, tomatoes
  vitamin_d       - tinned salmon, fortified milk, eggs, fortified cereal
  vitamin_e       - sunflower seeds, almonds, spinach, peanut butter, avocado
  vitamin_k       - spinach, kale, broccoli, Brussels sprouts, cabbage, kiwi
  calcium         - milk, yoghurt, cheese, fortified plant milk, sardines, broccoli
  magnesium       - spinach, pumpkin seeds, almonds, black beans, peanut butter, banana
  potassium       - bananas, sweet potatoes, potatoes, spinach, yoghurt, oranges
  iron            - lentils, spinach, fortified cereal, lean beef, tofu, pumpkin seeds
  zinc            - beef, poultry, beans, pumpkin seeds, cheese, fortified cereals
  iodine          - iodized salt, cod, yoghurt, milk, eggs, seaweed, tuna

Example:
Input: iron is CRITICAL (28%), calcium is LOW (65%), protein is OK
Output: [
  {"nutrient":"iron","suggestion":"Add a small portion of lentils or lean beef to dinner","priority":1,"gap_status":"critical"},
  {"nutrient":"calcium","suggestion":"Swap juice for a cup of milk or add yoghurt as a snack","priority":2,"gap_status":"low"}
]
"""


class RecommendationAgent(BaseAgent):
    """
    Generates prioritised food suggestions for LOW and CRITICAL nutrient gaps.

    OK-status nutrients are filtered before the LLM call to keep the
    prompt token count proportional to actual need.
    """

    SKILL = SKILL

    async def run(  # type: ignore[override]
        self,
        gaps:         list[GapResult],
        meal_context: str,
    ) -> RecommendationOutput:
        """
        Generate food-based recommendations for actionable nutrient gaps.

        Args:
            gaps:         GapResult list from RDAComparatorAgent.
            meal_context: Original meal text for contextual suggestions.

        Returns:
            RecommendationOutput with prioritised Recommendation objects.
            Empty list if all nutrients are OK or if the LLM call fails.
        """
        self._log_start(gap_count=len(gaps))

        macro_keys = {'protein', 'fats', 'carbohydrates', 'fiber'}
        vitamin_keys = {'vitamin_a', 'vitamin_b6', 'vitamin_b12', 'vitamin_c', 'vitamin_d', 'vitamin_e', 'vitamin_k'}
        mineral_keys = {'calcium', 'magnesium', 'potassium', 'iron', 'zinc', 'iodine'}

        actionable: list[GapResult] = []

        macro_gaps = [g for g in gaps if g.nutrient in macro_keys and g.status != NutrientStatus.OK]
        if macro_gaps:
            actionable.append(min(macro_gaps, key=lambda g: g.pct_met))

        vitamin_gaps = [g for g in gaps if g.nutrient in vitamin_keys and g.status != NutrientStatus.OK]
        if vitamin_gaps:
            actionable.append(min(vitamin_gaps, key=lambda g: g.pct_met))

        mineral_gaps = [g for g in gaps if g.nutrient in mineral_keys and g.status != NutrientStatus.OK]
        if mineral_gaps:
            actionable.append(min(mineral_gaps, key=lambda g: g.pct_met))

        if not actionable:
            self._log_done("all nutrients OK — no recommendations generated")
            return RecommendationOutput(recommendations=[], meal_context=meal_context)

        raw_recs = await self._call_llm(actionable, meal_context)
        validated = self._validate_recommendations(raw_recs)
        validated.sort(key=lambda r: r.priority)

        self._log_done(f"generated {len(validated)} recommendations")
        return RecommendationOutput(recommendations=validated, meal_context=meal_context)

    async def _call_llm(
        self,
        actionable:   list[GapResult],
        meal_context: str,
    ) -> list[dict[str, Any]]:
        """
        Call Gemini via the shared _llm_client helper.

        Security: kill switch guard, OutputGuardrail on raw response,
        circuit-breaker failure/success recording.
        """
        if KillSwitch.llm_disabled():
            logger.warning("RecommendationAgent: LLM disabled — returning empty")
            return []

        try:
            api_key = get_api_keys().google_api_key
        except EnvironmentError as exc:
            logger.error(str(exc))
            return []

        raw = await call_llm(
            api_key=api_key,
            model_id=settings.models.for_agent("recommendation"),
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=self._build_user_prompt(actionable, meal_context),
            temperature=0.2,
            max_output_tokens=512,
            caller="RecommendationAgent",
        )

        if raw is None:
            KillSwitch.record_failure()
            return []

        guard = OutputGuardrail.check(raw, "RecommendationAgent")
        if not guard.passed:
            logger.warning("RecommendationAgent output blocked: %s", guard.reason)
            KillSwitch.record_failure()
            return []

        try:
            data = json.loads(raw)
            if not isinstance(data, list):
                logger.warning("RecommendationAgent: non-list JSON response")
                return []
            KillSwitch.record_success()
            return data
        except json.JSONDecodeError as exc:
            KillSwitch.record_failure()
            logger.warning("RecommendationAgent JSON parse error: %s", exc)
            return []

    def _build_user_prompt(self, gaps: list[GapResult], meal_context: str) -> str:
        """
        Build the user turn from gap results.

        Deliberately omits raw gram values — the LLM only sees the nutrient
        name, traffic-light status, and percentage of RDA met.
        """
        lines = [f"Child's meal: \"{meal_context}\"\n", "Nutrient gaps to address:"]
        for gap in gaps:
            lines.append(
                f"  {gap.nutrient} is {gap.status.value.upper()} "
                f"({gap.pct_met:.0f}% of daily target met from this meal)"
            )
        return "\n".join(lines)

    def _validate_recommendations(
        self, raw_items: list[dict[str, Any]]
    ) -> list[Recommendation]:
        """Validate raw LLM dicts against Recommendation Pydantic model."""
        validated: list[Recommendation] = []
        for raw in raw_items:
            try:
                validated.append(Recommendation(**raw))
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Dropping malformed recommendation for '%s': %s",
                    raw.get("nutrient", "?"), exc,
                )
        return validated
