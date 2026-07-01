"""
tests/fixtures.py — Pre-validated demo meals for the console demo and manual QA.

All meals use children aged 2–10, the supported range for GrowWell.

Three reference meals covering:
  1. Iron-poor toddler breakfast (age 3)
  2. Calcium-poor school lunch   (age 8)
  3. Balanced dinner             (age 9)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DemoMeal:
    label:       str
    input_text:  str
    child_age:   int
    description: str
    expected_gap_hints: dict[str, str]   # nutrient → "critical"|"low"|"ok"


MEALS: list[DemoMeal] = [
    DemoMeal(
        label      = "Meal 1 — Iron-poor breakfast (toddler, age 3)",
        input_text = "half a cup of oatmeal with milk, a banana, and a glass of orange juice",
        child_age  = 3,
        description=(
            "Classic toddler breakfast. Oatmeal + OJ gives some iron but likely "
            "below the 7 mg/day RDA for the 2–4 band. Calcium from milk should "
            "be reasonable. Protein will be moderate. Vitamin D will be low."
        ),
        expected_gap_hints={
            "iron":      "low",      # OJ + oatmeal ≈ 2–3 mg vs 7 mg RDA
            "calcium":   "ok",       # milk covers a good portion of 700 mg
            "protein":   "low",      # ~6–8 g from oatmeal + milk vs 13 g RDA
            "vitamin_d": "critical", # no fortified foods → likely < 5 mcg
            "fiber":     "low",      # oatmeal + banana ≈ 5–7 g vs 19 g AI
        },
    ),
    DemoMeal(
        label      = "Meal 2 — Calcium-poor school lunch (age 8)",
        input_text = "two slices of whole wheat bread with peanut butter, an apple, and apple juice",
        child_age  = 8,
        description=(
            "Packed lunch with no dairy. Protein from peanut butter is decent. "
            "Iron from whole wheat bread is moderate. Calcium will be low "
            "with no dairy or fortified food. Vitamin D will be critical."
        ),
        expected_gap_hints={
            "protein":   "low",      # peanut butter gives ~8 g vs 19 g RDA
            "iron":      "low",      # whole wheat ≈ 2 mg vs 10 mg RDA
            "calcium":   "critical", # no dairy → likely < 200 mg vs 1000 mg RDA
            "vitamin_d": "critical", # no fortified foods or fish
            "fiber":     "low",      # whole wheat + apple ≈ 8 g vs 25 g AI
        },
    ),
    DemoMeal(
        label      = "Meal 3 — Well-balanced dinner (age 9)",
        input_text = (
            "a cup of cooked brown rice, a grilled chicken breast, "
            "a cup of steamed broccoli, and a glass of milk"
        ),
        child_age  = 9,
        description=(
            "Nutritionally strong dinner. Chicken covers protein well. "
            "Broccoli + milk cover calcium. Iron from chicken + broccoli "
            "is moderate. This meal should show minimal or no CRITICAL gaps."
        ),
        expected_gap_hints={
            "protein":   "ok",       # ~30–35 g from chicken vs 19 g RDA
            "iron":      "low",      # chicken + broccoli ≈ 3–4 mg vs 10 mg RDA
            "calcium":   "low",      # milk + broccoli ≈ 400 mg vs 1000 mg RDA
            "vitamin_d": "low",      # milk gives ~2–3 mcg vs 15 mcg AI
            "fiber":     "low",      # rice + broccoli ≈ 5 g vs 25 g AI
        },
    ),
]


# ---------------------------------------------------------------------------
# CLI runner — python -m tests.fixtures
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from orchestrator import run_growwell_pipeline

    async def run_all() -> None:
        for meal in MEALS:
            print(f"\n{'='*65}")
            print(f"  {meal.label}")
            print(f"  Age: {meal.child_age}  |  {meal.description}")
            print(f"{'='*65}")
            print(f"  Input: \"{meal.input_text}\"\n")

            result = await run_growwell_pipeline(meal.input_text, meal.child_age)

            if result.has_error:
                print(f"  ⚠  Pipeline error: {result.error}")
                continue

            if result.warnings:
                print("  ⚡ Warnings:")
                for w in result.warnings:
                    print(f"     • {w}")

            if result.nutrients:
                n = result.nutrients
                print("  🥗 Nutrients:")
                print(f"     Protein   : {n.protein_g:.1f} g")
                print(f"     Iron      : {n.iron_mg:.2f} mg")
                print(f"     Calcium   : {n.calcium_mg:.1f} mg")
                print(f"     Vitamin D : {n.vitamin_d_mcg:.1f} mcg")
                print(f"     Fibre     : {n.fiber_g:.1f} g")

            if result.gaps:
                icons = {"ok": "✅", "low": "🟡", "critical": "🔴"}
                print("\n  📊 Gap vs daily RDA:")
                for gap in result.gaps:
                    icon = icons.get(gap.status.value, "?")
                    expected = meal.expected_gap_hints.get(gap.nutrient, "?")
                    match = "✓" if gap.status.value == expected else f"⚠ expected {expected}"
                    print(
                        f"     {icon}  {gap.nutrient:<12s}"
                        f"{gap.pct_met:5.1f}%  "
                        f"({gap.actual:.1f}/{gap.target:.1f})  {match}"
                    )

            if result.summary:
                print(f"\n  💬 {result.summary}")
            if result.tips:
                print("\n  💡 Tips:")
                for tip in result.tips:
                    print(f"     • {tip}")
            if result.encouragement:
                print(f"\n  🌟 {result.encouragement}")

    asyncio.run(run_all())
