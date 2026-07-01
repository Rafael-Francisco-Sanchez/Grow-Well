"""
data/rda_table.py — Dietary Reference Intakes (DRI), NIH 2020 edition.

GrowWell supports children aged 2–10 inclusive.

Age bands (aligned with NIH DRI groupings within that range):
  2–4   years  → uses the 1–3  DRI group values (conservative: 3-year-old RDA)
  5–10  years  → uses the 4–8  DRI group values (5–8 covered exactly;
                 9–10 year olds get slightly lower targets than NIH's 9–13 band,
                 erring on the side of achievability for a meal-based tool)

Source: National Academies of Sciences, Engineering, and Medicine.
        Dietary Reference Intakes — Recommended Dietary Allowances and
        Adequate Intakes. 2020 update.
        https://www.ncbi.nlm.nih.gov/books/NBK56068/

MVP nutrients: protein (g/day), iron (mg/day), calcium (mg/day),
               vitamin_d (mcg/day), fiber (g/day).

Extending: add a field to DRIEntry, a column to RDA_TABLE, then mirror
the field name in NutrientTotals (schemas.py) and _NUTRIENT_MAP
(agents/rda_comparator.py). That is the complete change set.
"""

from __future__ import annotations

from typing import TypedDict

from schemas import AgeBand

# ---------------------------------------------------------------------------
# Age range constants — single source of truth used by all validators
# ---------------------------------------------------------------------------

AGE_MIN: int = 2
AGE_MAX: int = 10


class DRIEntry(TypedDict):
    """Nutrient targets for one age band. All values are daily RDAs/AIs."""
    protein_g:     float   # g/day   — RDA
    iron_mg:       float   # mg/day  — RDA
    calcium_mg:    float   # mg/day  — RDA
    vitamin_d_mcg: float   # mcg/day — AI (600 IU = 15 mcg for all children 1–13)
    fiber_g:       float   # g/day   — AI


SOURCE_VERSION: str = "NIH-DRI-2020"

RDA_TABLE: dict[str, DRIEntry] = {
    # Ages 2–4: use NIH 1–3 group values (conservative, appropriate for toddlers)
    AgeBand.BAND_2_4: {
        "protein_g":     13.0,
        "iron_mg":        7.0,
        "calcium_mg":   700.0,
        "vitamin_d_mcg": 15.0,   # AI: 600 IU = 15 mcg
        "fiber_g":       19.0,   # AI
    },
    # Ages 5–10: use NIH 4–8 group values
    # (9–10 year olds are slightly below the NIH 9–13 band; using 4–8 is
    # conservative and appropriate for a meal-based tracking tool)
    AgeBand.BAND_5_10: {
        "protein_g":     19.0,
        "iron_mg":       10.0,
        "calcium_mg":  1000.0,
        "vitamin_d_mcg": 15.0,
        "fiber_g":       25.0,
    },
}

# NutrientStatus thresholds (% of daily target met from this meal)
THRESHOLD_OK:  float = 80.0   # >= 80 % → OK
THRESHOLD_LOW: float = 40.0   # 40–79 % → LOW; below → CRITICAL


def resolve_age_band(child_age_years: int) -> AgeBand:
    """
    Map a child's age in years to the corresponding DRI age band.

    GrowWell supports ages 2–10 inclusive.

    Args:
        child_age_years: Age in whole years, must be 2–10 inclusive.

    Returns:
        Matching AgeBand enum value.

    Raises:
        ValueError: If age is outside the supported range (2–10).

    Examples:
        >>> resolve_age_band(3)
        <AgeBand.BAND_2_4: '2-4'>
        >>> resolve_age_band(7)
        <AgeBand.BAND_5_10: '5-10'>
    """
    if not AGE_MIN <= child_age_years <= AGE_MAX:
        raise ValueError(
            f"Child age {child_age_years} is outside the supported range "
            f"({AGE_MIN}–{AGE_MAX}). "
            "GrowWell is designed for children aged 2 to 10 years."
        )
    if child_age_years <= 4:
        return AgeBand.BAND_2_4
    else:
        return AgeBand.BAND_5_10


def get_rda(child_age_years: int) -> DRIEntry:
    """
    Convenience wrapper: resolve age → band → DRI entry.

    Args:
        child_age_years: Age in whole years (2–10).

    Returns:
        DRIEntry dict for the resolved age band.

    Raises:
        ValueError:  Age out of range (from resolve_age_band).
        KeyError:    Age band absent from RDA_TABLE (programming error).
    """
    band = resolve_age_band(child_age_years)
    if band not in RDA_TABLE:
        raise KeyError(
            f"Age band '{band}' missing from RDA_TABLE. "
            f"Check data/rda_table.py against {SOURCE_VERSION}."
        )
    return RDA_TABLE[band]
