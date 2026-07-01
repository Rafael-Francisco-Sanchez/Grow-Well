"""
orchestrator.py — GrowWell Pipeline Orchestrator.

The Orchestrator is the ONLY component that:
  - Holds and mutates shared session state.
  - Instantiates agents and passes them the session service.
  - Owns the pipeline sequence and short-circuit logic.
  - Accumulates meal records into DailySession (Fix 4).

Pipeline stages (in order):
  1. MealParserAgent          — NL text → list[ParsedItem]
  2. PortionConverterAgent    — list[ParsedItem] → list[NormalizedItem]
  3. NutritionCalculatorAgent — list[NormalizedItem] → NutrientTotals
  4. RDAComparatorAgent       — NutrientTotals + age → list[GapResult]  (sync)
  5. RecommendationAgent      — list[GapResult] → list[Recommendation]
  6. ExplanationAgent         — list[Recommendation] → ExplanationOutput

Short-circuit conditions:
  - Stage 1 returns no items → early error.
  - Stage 2 returns all items unresolved → early error.
  - All gaps OK after Stage 4 → skip Stages 5–6.
"""

from __future__ import annotations

import logging

from google.adk.sessions import InMemorySessionService  # type: ignore[import]

from agents.explanation_agent import ExplanationAgent
from agents.meal_parser import MealParserAgent
from agents.nutrition_calculator import NutritionCalculatorAgent
from agents.portion_converter import PortionConverterAgent
from agents.rda_comparator import RDAComparatorAgent
from agents.recommendation_agent import RecommendationAgent
from config import configure_logging, settings
from schemas import (
    DailySession,
    ExplanationOutput,
    GrowWellResponse,
    MealRecord,
    NutrientStatus,
)
from security.guardrails import InputGuardrail, OutputGuardrail
from security.kill_switch import KillSwitch

configure_logging()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# In-process session store (keyed by session_id)
# Replace with Redis or a DB for production.
# ---------------------------------------------------------------------------

_SESSION_STORE: dict[str, DailySession] = {}


def create_shared_session() -> InMemorySessionService:
    """Create a fresh ADK InMemorySessionService for a single pipeline run."""
    return InMemorySessionService()


def get_or_create_daily_session(
    session_id: str | None,
    child_age_years: int,
) -> DailySession:
    """
    Return an existing DailySession by ID or create a new one.

    Args:
        session_id:      Existing session UUID from a prior /analyse call,
                         or None to start a new daily session.
        child_age_years: Child's age — stored on new sessions only.

    Returns:
        DailySession instance (always non-None).
    """
    if session_id and session_id in _SESSION_STORE:
        logger.debug("Resumed session: %s (%d meals)", session_id,
                     _SESSION_STORE[session_id].meal_count)
        return _SESSION_STORE[session_id]

    session = DailySession(child_age_years=child_age_years)
    _SESSION_STORE[session.session_id] = session
    logger.info("Created new daily session: %s", session.session_id)
    return session


def get_daily_session(session_id: str) -> DailySession | None:
    """Return an existing DailySession by ID, or None if not found."""
    return _SESSION_STORE.get(session_id)


def list_sessions() -> list[DailySession]:
    """Return all active DailySessions (for admin/debug use)."""
    return list(_SESSION_STORE.values())


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------


async def run_growwell_pipeline(
    user_input:      str,
    child_age_years: int,
    session_id:      str | None = None,
) -> GrowWellResponse:
    """
    Execute the full GrowWell agent pipeline for a single meal input.

    Args:
        user_input:       Raw NL meal description from the parent.
        child_age_years:  Child's age in whole years (2–10 inclusive).
        session_id:       Optional existing DailySession ID. When provided,
                          this meal's nutrients are accumulated into the
                          daily running total. A new session is created when
                          None or when the ID is not recognised.

    Returns:
        GrowWellResponse — always returned, never raises.
        Includes session_id and meal_id for client-side tracking.
    """
    logger.info(
        "Pipeline start | age=%d | session=%s | input_length=%d",
        child_age_years, session_id or "new", len(user_input),
    )

    # Fast input validation — before any agent is instantiated.
    if not 2 <= child_age_years <= 10:
        return GrowWellResponse(
            error=(
                f"Child age {child_age_years} is outside the supported range (2–10). "
                "GrowWell is designed for children aged 2 to 10 years."
            )
        )
    if not user_input.strip():
        return GrowWellResponse(
            error="Meal description is empty. Try: 'half a cup of oatmeal and a banana'."
        )

    # ── Kill switch check ────────────────────────────────────────────────────
    if KillSwitch.is_active():
        logger.warning("Pipeline blocked by kill switch / circuit breaker")
        return GrowWellResponse(error=KillSwitch.active_reason())

    # ── Session abuse prevention ─────────────────────────────────────────────
    # (checked early before any work is done)

    # ── Input guardrail ──────────────────────────────────────────────────────
    guard = InputGuardrail.check(user_input)
    if not guard.passed:
        logger.warning("Input guardrail blocked: %s", guard.reason)
        return GrowWellResponse(error=guard.reason)
    # Use the sanitised version for all downstream processing
    user_input = guard.cleaned

    pipeline_warnings: list[str] = []

    try:
        # ── Session & agent init ────────────────────────────────────────────
        adk_session   = create_shared_session()
        daily_session = get_or_create_daily_session(session_id, child_age_years)

        # ── Session meal limit ───────────────────────────────────────────────
        if KillSwitch.session_at_limit(daily_session.meal_count):
            return GrowWellResponse(
                session_id=daily_session.session_id,
                error=KillSwitch.session_limit_reason(),
            )

        meal_parser    = MealParserAgent(adk_session)
        port_converter = PortionConverterAgent(adk_session)
        nutrition_calc = NutritionCalculatorAgent(adk_session)
        rda_comparator = RDAComparatorAgent(adk_session)
        recommender    = RecommendationAgent(adk_session)
        explainer      = ExplanationAgent(adk_session)

        # ── Stage 1: Parse ──────────────────────────────────────────────────
        logger.info("Stage 1: MealParser")
        parsed = await meal_parser.run(
            text=user_input,
            locale=settings.pipeline.default_locale,
        )
        if not parsed.items:
            return GrowWellResponse(
                session_id=daily_session.session_id,
                error=(
                    "Could not identify any foods in your description. "
                    "Try: 'half a cup of oatmeal and a banana'."
                ),
            )

        low_conf = [i.name for i in parsed.items
                    if i.confidence < settings.pipeline.min_parser_confidence]
        if low_conf:
            pipeline_warnings.append(
                f"Low confidence parsing: {', '.join(low_conf)}. "
                "Check spelling or try simpler food names."
            )

        # ── Stage 2: Normalise portions ─────────────────────────────────────
        logger.info("Stage 2: PortionConverter | items=%d", len(parsed.items))
        normalized = await port_converter.run(items=parsed.items)

        if normalized.unresolved:
            pipeline_warnings.append(
                "Could not convert to grams (excluded): "
                f"{', '.join(normalized.unresolved)}."
            )
        if not normalized.items:
            return GrowWellResponse(
                session_id=daily_session.session_id,
                error=(
                    "None of the foods could be converted to gram weights. "
                    "Try common food names (e.g. 'oatmeal', 'chicken breast')."
                ),
                warnings=pipeline_warnings,
            )

        # ── Stage 3: Calculate nutrients ────────────────────────────────────
        logger.info("Stage 3: NutritionCalculator | items=%d", len(normalized.items))
        nutrients = await nutrition_calc.run(items=normalized.items)
        pipeline_warnings.extend(nutrients.warnings)

        # ── Stage 4: Compare to RDA (sync) ──────────────────────────────────
        logger.info("Stage 4: RDAComparator | age=%d", child_age_years)
        rda_output = rda_comparator.run(
            nutrients=nutrients,
            child_age_years=child_age_years,
        )

        # ── Accumulate into daily session ───────────────────────────────────
        meal_record = MealRecord(
            description=user_input,
            nutrients=nutrients,
            gaps=rda_output.gaps,
            warnings=pipeline_warnings.copy(),
        )
        daily_session.add_meal(meal_record)
        logger.info(
            "Session %s: meal #%d added | daily protein=%.1fg",
            daily_session.session_id,
            daily_session.meal_count,
            daily_session.daily_totals.protein_g,
        )

        # ── Short-circuit: all nutrients OK ─────────────────────────────────
        all_ok = all(g.status == NutrientStatus.OK for g in rda_output.gaps)
        if all_ok:
            logger.info("All nutrients OK — skipping Recommendation + Explanation")
            return GrowWellResponse(
                session_id=daily_session.session_id,
                meal_id=meal_record.meal_id,
                nutrients=nutrients,
                gaps=rda_output.gaps,
                summary=(
                    "Great news! This meal meets all tracked nutritional targets "
                    "for your child's age group."
                ),
                tips=["Keep up the great variety — balance is key!"],
                encouragement="You're doing a wonderful job feeding your child well.",
                warnings=pipeline_warnings,
            )

        # ── Stage 5: Generate recommendations ───────────────────────────────
        logger.info("Stage 5: RecommendationAgent | gaps=%d", len(rda_output.gaps))
        rec_output = await recommender.run(
            gaps=rda_output.gaps,
            meal_context=user_input,
        )

        # ── Stage 6: Explain ────────────────────────────────────────────────
        logger.info("Stage 6: ExplanationAgent | recs=%d", len(rec_output.recommendations))
        exp_output = await explainer.run(
            recommendations=rec_output.recommendations,
            child_age_years=child_age_years,
            has_gaps=True,
        )


        logger.info("Pipeline complete | session=%s", daily_session.session_id)
        return GrowWellResponse(
            session_id=daily_session.session_id,
            meal_id=meal_record.meal_id,
            nutrients=nutrients,
            gaps=rda_output.gaps,
            summary=exp_output.summary,
            tips=exp_output.tips,
            encouragement=exp_output.encouragement,
            warnings=pipeline_warnings,
        )

    except Exception as exc:  # noqa: BLE001
        logger.error("Pipeline error: %s", exc, exc_info=True)
        return GrowWellResponse(
            error=(
                "An unexpected error occurred while analysing the meal. "
                "Please try again or simplify the food description."
            ),
            warnings=pipeline_warnings,
        )


def run_pipeline_sync(
    user_input: str,
    child_age_years: int,
    session_id: str | None = None,
) -> GrowWellResponse:
    """Synchronous wrapper for console scripts and unit tests."""
    import asyncio
    return asyncio.run(
        run_growwell_pipeline(user_input, child_age_years, session_id)
    )
