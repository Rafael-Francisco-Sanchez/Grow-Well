"""
main.py — GrowWell entry point.

Surfaces:
  1. FastAPI app  — uvicorn main:app --reload
  2. Console demo — python main.py "oatmeal and banana" --age 5

API endpoints:
  POST /analyse                  — analyse one meal (optionally within a session)
  GET  /session/{session_id}     — retrieve full daily session with running totals
  GET  /session/{session_id}/gaps — daily gap analysis across all logged meals
  GET  /health                   — liveness probe
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import pathlib

from config import configure_logging
from orchestrator import (
    get_daily_session,
    run_growwell_pipeline,
)
from schemas import DailySession, GrowWellResponse

configure_logging()

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="GrowWell",
    description="AI-powered nutrition assistant for parents.",
    version="0.2.0",
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def get_ui() -> HTMLResponse:
    """Serve the static UI HTML file."""
    ui_path = pathlib.Path(__file__).parent / "static" / "index.html"
    if not ui_path.exists():
        raise HTTPException(status_code=404, detail="UI index.html not found.")
    return HTMLResponse(content=ui_path.read_text(encoding="utf-8"))



class AnalyseMealRequest(BaseModel):
    """Request body for POST /analyse."""
    meal_description: str = Field(
        ..., min_length=3,
        example="half a cup of oatmeal, a banana, and a glass of milk",
    )
    child_age_years: int  = Field(..., ge=2, le=10, example=5)
    session_id: str | None = Field(
        None,
        description=(
            "Optional. Pass the session_id returned from a previous /analyse call "
            "to accumulate nutrients across meals within one day."
        ),
    )


@app.post("/analyse", response_model=GrowWellResponse)
async def analyse_meal(request: AnalyseMealRequest) -> GrowWellResponse:
    """
    Analyse a single meal and return a nutritional gap analysis with recommendations.

    If session_id is provided, this meal is accumulated into the daily running
    total for that session. A new session is created when session_id is omitted.

    Returns HTTP 200 even on pipeline errors — check response.error in the client.
    Returns HTTP 422 on request schema validation failures.
    Returns HTTP 500 when the pipeline cannot recover.
    """
    response = await run_growwell_pipeline(
        user_input=request.meal_description,
        child_age_years=request.child_age_years,
        session_id=request.session_id,
    )
    if response.has_error:
        raise HTTPException(status_code=500, detail=response.error)
    return response


@app.get("/session/{session_id}", response_model=DailySession)
async def get_session(session_id: str) -> DailySession:
    """
    Retrieve the full DailySession including all logged meals and running totals.

    Use this to display a day's cumulative nutrient progress to the parent.
    """
    session = get_daily_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found. "
                   "Sessions are in-memory and reset on server restart.",
        )
    return session


@app.get("/session/{session_id}/gaps")
async def get_daily_gaps(session_id: str) -> dict:
    """
    Return the daily gap analysis across all meals logged in the session.

    Gaps are re-evaluated against the accumulated daily totals, giving a
    more complete picture than any single meal analysis.
    """
    session = get_daily_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    daily_gaps = session.daily_gaps
    icons = {"ok": "✅", "low": "🟡", "critical": "🔴"}

    return {
        "session_id":       session.session_id,
        "meal_count":       session.meal_count,
        "child_age_years":  session.child_age_years,
        "daily_totals": {
            "protein_g":     session.daily_totals.protein_g,
            "iron_mg":       session.daily_totals.iron_mg,
            "calcium_mg":    session.daily_totals.calcium_mg,
            "vitamin_d_mcg": session.daily_totals.vitamin_d_mcg,
            "fiber_g":       session.daily_totals.fiber_g,
        },
        "gaps": [
            {
                "nutrient": g.nutrient,
                "pct_met":  g.pct_met,
                "status":   g.status.value,
                "icon":     icons.get(g.status.value, "?"),
                "actual":   g.actual,
                "target":   g.target,
            }
            for g in daily_gaps
        ],
    }


@app.get("/health")
async def health() -> dict:
    """
    Liveness and readiness probe.

    Returns pipeline status, circuit breaker state, and tool registry health.
    Suitable for use as a Kubernetes readiness probe or uptime monitor.
    """
    from security.kill_switch import KillSwitch
    from tools.registry import ToolRegistry

    breaker = KillSwitch.breaker_status()
    pipeline_ok = not KillSwitch.is_active()

    return {
        "status":        "ok" if pipeline_ok else "degraded",
        "service":       "growwell",
        "version":       "0.2.0",
        "pipeline_live": pipeline_ok,
        "llm_enabled":   not KillSwitch.llm_disabled(),
        "circuit_breaker": breaker,
        "tools":         ToolRegistry.health(),
    }


@app.post("/admin/kill-switch")
async def set_kill_switch(active: bool, reason: str = "") -> dict:
    """
    Engage or disengage the hard kill switch.

    In production this endpoint must be protected by auth middleware.
    For the hackathon demo it is open but requires explicit POST.
    """
    from security.kill_switch import KillSwitch
    KillSwitch.toggle_kill_switch(active, reason)
    return {"kill_switch_active": active, "reason": reason}


@app.post("/admin/reset-breaker")
async def reset_circuit_breaker() -> dict:
    """Manually reset the circuit breaker (admin use)."""
    from security.kill_switch import KillSwitch
    KillSwitch.reset_breaker()
    return {"circuit_breaker": KillSwitch.breaker_status()}


# ---------------------------------------------------------------------------
# Console demo
# ---------------------------------------------------------------------------


def _run_console_demo(meal: str, age: int, session_id: str | None = None) -> str | None:
    """Pretty-print a GrowWellResponse to stdout. Returns session_id for chaining."""

    async def _run() -> GrowWellResponse:
        return await run_growwell_pipeline(meal, age, session_id)

    result = asyncio.run(_run())

    print("\n" + "=" * 65)
    print("  GrowWell — Meal Analysis")
    print("=" * 65)
    print(f"  Input   : {meal}")
    print(f"  Age     : {age} years")
    if result.session_id:
        print(f"  Session : {result.session_id}")
    if result.meal_id:
        print(f"  Meal ID : {result.meal_id}")
    print("=" * 65)

    if result.has_error:
        print(f"\n  ⚠  Error: {result.error}")
        sys.exit(1)

    if result.warnings:
        print("\n  ⚡ Warnings:")
        for w in result.warnings:
            print(f"     • {w}")

    if result.nutrients:
        n = result.nutrients
        print("\n  🥗 Nutrients (this meal):")
        print(f"     Protein   : {n.protein_g:.1f} g")
        print(f"     Iron      : {n.iron_mg:.2f} mg")
        print(f"     Calcium   : {n.calcium_mg:.1f} mg")
        print(f"     Vitamin D : {n.vitamin_d_mcg:.1f} mcg")
        print(f"     Fibre     : {n.fiber_g:.1f} g")

    if result.gaps:
        icons = {"ok": "✅", "low": "🟡", "critical": "🔴"}
        print("\n  📊 Gap vs daily RDA (this meal):")
        for gap in result.gaps:
            icon = icons.get(gap.status.value, "?")
            print(
                f"     {icon}  {gap.nutrient:<12s}"
                f"{gap.pct_met:5.1f}%  "
                f"({gap.actual:.1f} / {gap.target:.1f})"
            )

    if result.summary:
        print(f"\n  💬 {result.summary}")
    if result.tips:
        print("\n  💡 Tips:")
        for tip in result.tips:
            print(f"     • {tip}")
    if result.encouragement:
        print(f"\n  🌟 {result.encouragement}")

    print("=" * 65 + "\n")
    return result.session_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GrowWell console demo")
    parser.add_argument("meal", help="Meal description")
    parser.add_argument("--age",     type=int,  default=5,   help="Child's age in years, 2–10 inclusive")
    parser.add_argument("--session", type=str,  default=None, help="Existing session_id to accumulate into")
    args = parser.parse_args()
    _run_console_demo(args.meal, args.age, args.session)
