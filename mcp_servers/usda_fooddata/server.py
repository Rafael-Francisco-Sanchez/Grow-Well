"""
mcp_servers/usda_fooddata/server.py — USDA FoodData Central MCP Server.

Exposes two async tools consumed directly by agents:

  get_nutrients_per_100g(food_name)       → NutritionCalculatorAgent
  get_portion_grams(food_name, qty, unit) → PortionConverterAgent

Resolution strategy (both tools):
  in-memory cache → offline portion_table.json → USDA REST API

Rate-limit resilience:
  HTTP 429 responses trigger exponential backoff (1s → 2s → 4s, max 3 attempts).
  USDA free tier: 3 500 req/hour — the offline cache absorbs most demo hits.

USDA FoodData Central API:
  Docs:  https://fdc.nal.usda.gov/api-guide.html
  Key:   USDA_API_KEY in .env  (free at fdc.nal.usda.gov)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_USDA_BASE_URL      = "https://api.nal.usda.gov/fdc/v1"
_PORTION_TABLE_PATH = Path(__file__).parent / "portion_table.json"
_TIMEOUT            = float(os.getenv("GROWWELL_USDA_TIMEOUT", "5.0"))
_MAX_RETRIES        = 3
_RETRY_BACKOFF_BASE = 1.0   # seconds; doubled each attempt (1s, 2s, 4s)

# Dataset priority — Foundation Foods are the most accurate/curated.
_DATA_TYPES = ["Foundation", "SR Legacy", "Survey (FNDDS)"]


# USDA numeric nutrient IDs for the GrowWell nutrients.
_NUTRIENT_ID_MAP: dict[int, str] = {
    1003: "protein_g",       # Protein
    1004: "fats_g",          # Total lipid (fat)
    1005: "carbohydrates_g", # Carbohydrate, by difference
    1079: "fiber_g",         # Fiber, total dietary
    1106: "vitamin_a_mcg",   # Vitamin A, RAE
    1175: "vitamin_b6_mg",   # Vitamin B-6
    1178: "vitamin_b12_mcg", # Vitamin B-12
    1162: "vitamin_c_mg",    # Vitamin C, total ascorbic acid
    1114: "vitamin_d_mcg",   # Vitamin D (D2 + D3)
    1109: "vitamin_e_mg",    # Vitamin E (alpha-tocopherol)
    1185: "vitamin_k_mcg",   # Vitamin K (phylloquinone)
    1087: "calcium_mg",      # Calcium, Ca
    1091: "magnesium_mg",    # Magnesium, Mg
    1093: "potassium_mg",    # Potassium, K
    1089: "iron_mg",         # Iron, Fe
    1095: "zinc_mg",         # Zinc, Zn
    1184: "iodine_mcg",      # Iodine, I (place holder)
}

# ---------------------------------------------------------------------------
# Module-level caches
# ---------------------------------------------------------------------------

_nutrient_cache: dict[str, dict[str, float]] = {}
_portion_table:  dict[str, Any]              = {}


def _load_portion_table() -> dict[str, Any]:
    """Load portion_table.json once; return cached copy on subsequent calls."""
    global _portion_table
    if _portion_table:
        return _portion_table
    if _PORTION_TABLE_PATH.exists():
        with _PORTION_TABLE_PATH.open() as fh:
            _portion_table = json.load(fh)
        _portion_table.pop("_meta", None)
        logger.info("Loaded offline portion table: %d foods", len(_portion_table))
    else:
        logger.warning("portion_table.json not found — all lookups will call USDA API")
    return _portion_table


def _get_api_key() -> str:
    """Read USDA_API_KEY from environment; raise clearly if absent."""
    key = os.getenv("USDA_API_KEY", "").strip()
    if not key:
        raise EnvironmentError(
            "USDA_API_KEY is not set. Register free at https://fdc.nal.usda.gov "
            "then add it to your .env file."
        )
    return key


# ---------------------------------------------------------------------------
# Retry helper
# ---------------------------------------------------------------------------

async def _get_with_retry(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any],
) -> httpx.Response:
    """
    GET *url* with *params*, retrying on HTTP 429 with exponential backoff.

    Args:
        client: Shared AsyncClient for the request.
        url:    Full URL to fetch.
        params: Query parameters dict.

    Returns:
        The successful httpx.Response.

    Raises:
        httpx.HTTPStatusError: After all retries exhausted, or on non-429 4xx/5xx.
        httpx.TimeoutException: If the request times out on every attempt.
    """
    for attempt in range(_MAX_RETRIES):
        response = await client.get(url, params=params)
        if response.status_code == 429:
            wait = _RETRY_BACKOFF_BASE * (2 ** attempt)
            logger.warning(
                "USDA API rate-limited (429) — retrying in %.0fs (attempt %d/%d)",
                wait, attempt + 1, _MAX_RETRIES,
            )
            await asyncio.sleep(wait)
            continue
        response.raise_for_status()
        return response

    # Final attempt — let raise_for_status propagate
    response = await client.get(url, params=params)
    response.raise_for_status()
    return response


# ---------------------------------------------------------------------------
# Public tool: get_nutrients_per_100g
# ---------------------------------------------------------------------------

async def get_nutrients_per_100g(food_name: str) -> dict[str, float] | None:
    """
    Return per-100g nutrient values for *food_name*.

    Nutrients returned: protein_g, iron_mg, calcium_mg, vitamin_d_mcg, fiber_g.

    Resolution order:
      1. In-memory cache (zero cost for repeated foods within a session).
      2. USDA FoodData Central REST API (Foundation Foods preferred).

    Args:
        food_name: Canonical food name (e.g. "banana", "chicken breast").

    Returns:
        Dict keyed by nutrient field names, or None if not found in USDA.

    Raises:
        EnvironmentError: USDA_API_KEY not configured.
        httpx.TimeoutException: API did not respond within _TIMEOUT seconds.
    """
    key = food_name.lower().strip()

    if key in _nutrient_cache:
        logger.debug("Nutrient cache hit: %s", key)
        return _nutrient_cache[key]

    api_key = _get_api_key()

    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        # Step 1 — find best matching food
        try:
            search_resp = await _get_with_retry(
                client,
                f"{_USDA_BASE_URL}/foods/search",
                params={
                    "query":    food_name,
                    "dataType": _DATA_TYPES,
                    "pageSize": 1,
                    "api_key":  api_key,
                },
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400:
                logger.warning(
                    "USDA search failed with 400 (likely due to parentheses in dataType). "
                    "Retrying for '%s' without Survey (FNDDS)...", food_name
                )
                search_resp = await _get_with_retry(
                    client,
                    f"{_USDA_BASE_URL}/foods/search",
                    params={
                        "query":    food_name,
                        "dataType": ["Foundation", "SR Legacy"],
                        "pageSize": 1,
                        "api_key":  api_key,
                    },
                )
            else:
                raise

        foods = search_resp.json().get("foods", [])
        if not foods:
            logger.info("USDA search: no results for '%s'", food_name)
            return None


        fdc_id = foods[0]["fdcId"]
        logger.debug("USDA search: '%s' → fdcId=%s", food_name, fdc_id)

        # Step 2 — fetch full nutrient detail
        detail_resp = await _get_with_retry(
            client,
            f"{_USDA_BASE_URL}/food/{fdc_id}",
            params={"api_key": api_key},
        )
        nutrients = _parse_nutrients(detail_resp.json())

    _nutrient_cache[key] = nutrients
    logger.info(
        "USDA nutrients '%s': protein=%.1fg iron=%.2fmg calcium=%.0fmg "
        "vit_d=%.1fmcg fiber=%.1fg",
        food_name,
        nutrients.get("protein_g", 0),
        nutrients.get("iron_mg", 0),
        nutrients.get("calcium_mg", 0),
        nutrients.get("vitamin_d_mcg", 0),
        nutrients.get("fiber_g", 0),
    )
    return nutrients


# ---------------------------------------------------------------------------
# Public tool: get_portion_grams
# ---------------------------------------------------------------------------

async def get_portion_grams(
    food_name: str,
    quantity:  float,
    unit:      str,
) -> float | None:
    """
    Return total gram weight for *quantity* *unit* of *food_name*.

    Resolution order:
      1. Offline portion_table.json (covers ~84 common foods, zero API cost).
      2. USDA FoodData Central foodPortions endpoint.

    Args:
        food_name: Canonical food name (e.g. "oatmeal").
        quantity:  Numeric amount (e.g. 0.5 for "half a cup").
        unit:      Unit string (e.g. "cup", "tablespoon", "slice").

    Returns:
        Total gram weight as a float, or None if no match found.
    """
    food_key = food_name.lower().strip()
    # Normalise plural units: "cups" → "cup", "slices" → "slice"
    unit_key = unit.lower().strip().rstrip("s")

    # 1. Offline table — covers the vast majority of demo inputs
    table      = _load_portion_table()
    food_entry = table.get(food_key, {})
    grams_per_unit: float | None = (
        food_entry.get(unit_key)
        or food_entry.get(unit.lower().strip())
    )
    if grams_per_unit is not None:
        total = round(grams_per_unit * quantity, 2)
        logger.debug("Portion table: %s %s %s → %.2fg", quantity, unit, food_name, total)
        return total

    # 2. USDA API — foodPortions array
    api_key = _get_api_key()
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            try:
                search_resp = await _get_with_retry(
                    client,
                    f"{_USDA_BASE_URL}/foods/search",
                    params={
                        "query":    food_name,
                        "dataType": _DATA_TYPES,
                        "pageSize": 1,
                        "api_key":  api_key,
                    },
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 400:
                    logger.warning(
                        "USDA portion search failed with 400 (likely due to parentheses in dataType). "
                        "Retrying for '%s' without Survey (FNDDS)...", food_name
                    )
                    search_resp = await _get_with_retry(
                        client,
                        f"{_USDA_BASE_URL}/foods/search",
                        params={
                            "query":    food_name,
                            "dataType": ["Foundation", "SR Legacy"],
                            "pageSize": 1,
                            "api_key":  api_key,
                        },
                    )
                else:
                    raise

            foods = search_resp.json().get("foods", [])
            if not foods:
                return None


            fdc_id = foods[0]["fdcId"]
            detail_resp = await _get_with_retry(
                client,
                f"{_USDA_BASE_URL}/food/{fdc_id}",
                params={"api_key": api_key},
            )
            return _match_portion(detail_resp.json(), quantity, unit_key)

    except (httpx.HTTPError, httpx.TimeoutException) as exc:
        logger.warning("USDA portion lookup failed for '%s': %s", food_name, exc)
        return None


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _parse_nutrients(food_detail: dict[str, Any]) -> dict[str, float]:
    """
    Extract MVP nutrients from a USDA /food/{fdcId} response.

    Handles both response shapes:
      - Detail endpoint: nutrient metadata nested under "nutrient" key
      - Search endpoint: flat, with "nutrientId" at top level
    Missing nutrients default to 0.0 rather than raising.
    """
    result: dict[str, float] = {v: 0.0 for v in _NUTRIENT_ID_MAP.values()}

    for entry in food_detail.get("foodNutrients", []):
        nutrient_meta = entry.get("nutrient") or entry
        nid    = nutrient_meta.get("id") or nutrient_meta.get("nutrientId")
        if nid in _NUTRIENT_ID_MAP:
            field  = _NUTRIENT_ID_MAP[nid]
            amount = entry.get("amount") or entry.get("value") or 0.0
            result[field] = float(amount)

    return result


def _match_portion(
    food_detail: dict[str, Any],
    quantity: float,
    unit_key: str,
) -> float | None:
    """
    Match a unit string against the foodPortions array in a USDA detail response.

    Does case-insensitive substring matching on portionDescription and
    measureUnit.name — pragmatic for MVP.

    Returns:
        Total gram weight (gramWeight × quantity), or None on no match.
    """
    for portion in food_detail.get("foodPortions", []):
        description = (
            portion.get("portionDescription", "")
            + " "
            + (portion.get("measureUnit") or {}).get("name", "")
        ).lower()

        if unit_key in description:
            gram_weight = float(portion.get("gramWeight", 0.0))
            if gram_weight > 0:
                total = round(gram_weight * quantity, 2)
                logger.debug(
                    "USDA portion '%s' → %.2fg × %.2f = %.2fg",
                    description.strip(), gram_weight, quantity, total,
                )
                return total

    return None


def get_nutrients_per_100g_sync(food_name: str) -> dict[str, float] | None:
    """Synchronous wrapper for pytest fixtures that don't run an event loop."""
    return asyncio.run(get_nutrients_per_100g(food_name))
