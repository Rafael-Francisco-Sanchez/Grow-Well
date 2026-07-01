"""
agents/explanation_agent.py — Explanation Agent.

Rewrites structured recommendations into warm, age-calibrated,
parent-friendly prose. This is the only agent where creative LLM
generation is actively encouraged — it is what the parent actually reads.

Age-tone calibration (two bands for MVP):
  2–4   → Playful, very simple, short sentences, normalising framing.
  5–10  → Practical, slightly more informative, still warm and encouraging.

LLM usage: One call per pipeline run (temperature=0.7).
MCP tools:  None.
SDK:        google.genai (current SDK).
"""

from __future__ import annotations

import json
import logging

from agents._llm_client import call_llm
from agents.base import BaseAgent, SkillDefinition
from config import get_api_keys, settings
from schemas import ExplanationOutput, Recommendation
from security.guardrails import OutputGuardrail
from security.kill_switch import KillSwitch

logger = logging.getLogger(__name__)

SKILL = SkillDefinition(
    name="explain_to_parent",
    description=(
        "Rewrites structured recommendations into warm, age-calibrated, "
        "parent-friendly language. Two tone bands: toddler (2-4) and "
        "school-age (5-10)."
    ),
    input_schema={
        "recommendations": "list[Recommendation]",
        "child_age_years": "int",
    },
    output_schema={
        "summary":       "str",
        "tips":          "list[str]",
        "encouragement": "str",
    },
)

_TONE_YOUNG = """\
TONE: Warm, playful, and reassuring. The parent has a toddler (age 2-4).
- Use very short, simple sentences. Avoid all nutritional jargon.
- Frame foods as fun, colourful, and tasty — not as medicine or obligation.
- Make the parent feel like they are already doing great and just need one small win.
- Tips should be extremely easy: one-step actions for a busy parent of a young child."""

_TONE_OLDER = """\
TONE: Friendly, practical, and encouraging. The parent has a school-age child (age 5-10).
- You can use slightly more informative language but keep it warm and conversational.
- Tips should be concrete and realistic for a school lunchbox or family dinner.
- Acknowledge that kids this age have food preferences; suggest flexible options.
- Still encouraging — never guilt-inducing."""

_SYSTEM_PROMPT_TEMPLATE = """\
You are GrowWell, a friendly nutrition guide for parents of children.

{tone}

You will receive a list of food-based recommendations from a dietitian.
Turn them into a warm, readable message for the parent.

Output ONLY a valid JSON object matching this exact schema:
{{
  "summary":       "<2-3 sentences: acknowledge what went well, gently note what to add>",
  "tips":          ["<tip 1, max 20 words>", "<tip 2, max 20 words>", ...],
  "encouragement": "<one uplifting closing sentence — never guilt-trip the parent>"
}}

Rules:
- summary: Start positive. Mention what nutrients looked good before addressing gaps.
- tips: One clear, actionable tip per recommendation. Plain language. Max 20 words each.
- encouragement: Warm, genuine, brief.
- Output ONLY the JSON object. No markdown, no preamble.

Example:
Input: [CRITICAL] iron: Add lentils to dinner; [LOW] calcium: Try yoghurt as snack
Output:
{{
  "summary": "Today's meal was a lovely start! To round things out, iron and calcium could use a small boost.",
  "tips": [
    "Stir a spoonful of lentils into tonight's soup or pasta sauce.",
    "Swap tomorrow's juice for a small cup of milk or pop a yoghurt pot in as a snack."
  ],
  "encouragement": "Every small addition makes a real difference — you're already thinking about it."
}}
"""


class ExplanationAgent(BaseAgent):
    """
    Transforms structured recommendations into parent-facing prose.

    Tone adapts to the child's age: playful and simple for ages 2-4,
    practical and informative for ages 5-10. On any LLM failure the agent
    returns a plain-text fallback — the parent always sees something useful.
    """

    SKILL = SKILL

    async def run(  # type: ignore[override]
        self,
        recommendations: list[Recommendation],
        child_age_years: int,
        has_gaps: bool = False,
    ) -> ExplanationOutput:
        """
        Generate parent-friendly explanation from a list of recommendations.

        Args:
            recommendations: Prioritised Recommendation objects.
            child_age_years: Child's age — determines tone calibration.
            has_gaps:        True if there are active nutritional gaps.

        Returns:
            ExplanationOutput with summary, tips, and encouragement.
            Falls back to _safe_fallback() on any LLM failure.
        """
        self._log_start(rec_count=len(recommendations), age=child_age_years)

        if not recommendations:
            if has_gaps:
                return ExplanationOutput(
                    summary="We analyzed your child's meal and found some nutrient gaps to address.",
                    tips=["Review the dashboard below to see which nutrients could use a boost."],
                    encouragement="Adding small portions of nutrient-dense foods to their next meal is a great way to close these gaps.",
                )
            return ExplanationOutput(
                summary="Great news — this meal looks nutritionally well-balanced for your child's age!",
                tips=["Keep offering this kind of variety — you're doing brilliantly."],
                encouragement="Consistent, balanced meals like this one are exactly what growing children need.",
            )


        tone = _TONE_YOUNG if child_age_years <= 4 else _TONE_OLDER
        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(tone=tone)
        user_prompt = self._build_user_prompt(recommendations)

        result = await self._call_llm(system_prompt, user_prompt)
        if result is None:
            logger.warning("ExplanationAgent LLM failed — using safe fallback")
            result = self._safe_fallback(recommendations)

        self._log_done(f"tips={len(result.tips)}")
        return result

    async def _call_llm(
        self,
        system_prompt: str,
        user_prompt:   str,
    ) -> ExplanationOutput | None:
        """
        Call Gemini via the shared _llm_client helper.

        Security: kill switch guard, OutputGuardrail on raw response,
        circuit-breaker failure/success recording.

        Returns None on any failure so the caller can invoke the fallback.
        """
        if KillSwitch.llm_disabled():
            logger.warning("ExplanationAgent: LLM disabled — using safe fallback")
            return None

        try:
            api_key = get_api_keys().google_api_key
        except EnvironmentError as exc:
            logger.error(str(exc))
            return None

        raw = await call_llm(
            api_key=api_key,
            model_id=settings.models.for_agent("explanation"),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.7,
            max_output_tokens=768,
            caller="ExplanationAgent",
        )

        if raw is None:
            KillSwitch.record_failure()
            return None

        guard = OutputGuardrail.check(raw, "ExplanationAgent")
        if not guard.passed:
            logger.warning("ExplanationAgent output blocked: %s", guard.reason)
            KillSwitch.record_failure()
            return None

        try:
            data = json.loads(raw)
            result = ExplanationOutput(**data)
            KillSwitch.record_success()
            return result
        except (json.JSONDecodeError, Exception) as exc:
            KillSwitch.record_failure()
            logger.warning("ExplanationAgent parse error: %s", exc)
            return None

    def _build_user_prompt(self, recommendations: list[Recommendation]) -> str:
        """Format the recommendations list for the LLM user turn."""
        lines = ["Dietitian recommendations (prioritised, most urgent first):"]
        for rec in sorted(recommendations, key=lambda r: r.priority):
            lines.append(
                f"  [{rec.gap_status.value.upper()}] {rec.nutrient}: {rec.suggestion}"
            )
        return "\n".join(lines)

    @staticmethod
    def _safe_fallback(recommendations: list[Recommendation]) -> ExplanationOutput:
        """
        Minimal valid response when the LLM call fails entirely.

        Uses raw recommendation suggestions verbatim — plain but always useful.
        """
        sorted_recs = sorted(recommendations, key=lambda r: r.priority)
        tips = [rec.suggestion for rec in sorted_recs]
        critical = [r for r in sorted_recs if r.gap_status.value == "critical"]

        if not sorted_recs:
            return ExplanationOutput(
                summary="Everything looks good — no specific gaps to address today.",
                tips=[],
                encouragement="Every healthy choice you make for your child adds up — you're doing great.",
            )

        focus = critical[0].nutrient if critical else sorted_recs[0].nutrient
        return ExplanationOutput(
            summary=(
                f"We've analysed today's meal and found that {focus} could use "
                "a little boost. Here are some easy ways to help."
            ),
            tips=tips,
            encouragement="Every healthy choice you make for your child adds up — you're doing great.",
        )
