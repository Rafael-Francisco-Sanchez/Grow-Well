"""
tools/usda_tools.py — ADK-compatible tool wrappers for USDA FoodData Central.

Wraps the two MCP server functions as google.adk.tools.FunctionTool objects
so they can be registered with an ADK LlmAgent directly, in addition to
being called programmatically by the pipeline agents.

This separation means:
  - Agents that need USDA data import from here, not from the MCP server directly.
  - The ADK tool registry can discover and document these tools automatically.
  - Mocking in tests is straightforward (patch at this layer).

Tools exposed:
  TOOL_GET_NUTRIENTS   — get protein, iron, calcium, vitamin D, fiber per 100g
  TOOL_GET_PORTION     — get gram weight for a quantity + unit of a food
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tool schemas (JSON Schema style, for ADK tool registration)
# ---------------------------------------------------------------------------

NUTRIENTS_SCHEMA: dict[str, Any] = {
    "name": "get_nutrients_per_100g",
    "description": (
        "Look up the per-100g nutrient values (protein, iron, calcium, vitamin D, fiber) "
        "for a food item using USDA FoodData Central. "
        "Returns None if the food is not found. "
        "ALWAYS use this tool — never recall nutrient values from memory."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "food_name": {
                "type": "string",
                "description": "Canonical English food name in lowercase (e.g. 'banana', 'chicken breast').",
            }
        },
        "required": ["food_name"],
    },
}

PORTION_SCHEMA: dict[str, Any] = {
    "name": "get_portion_grams",
    "description": (
        "Convert a food quantity and unit to grams using USDA FoodData Central portion data. "
        "Returns None if no conversion is found. "
        "Use this before looking up nutrients to ensure gram-accurate calculations."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "food_name": {
                "type": "string",
                "description": "Canonical English food name in lowercase.",
            },
            "quantity": {
                "type": "number",
                "description": "Numeric amount (e.g. 0.5 for 'half a cup').",
            },
            "unit": {
                "type": "string",
                "description": "Unit of measure (e.g. 'cup', 'tablespoon', 'slice', 'piece').",
            },
        },
        "required": ["food_name", "quantity", "unit"],
    },
}


# ---------------------------------------------------------------------------
# Callable wrappers
# These are the functions registered as ADK tools.  They add:
#   - Structured logging with the tool name
#   - Exception isolation (errors become None, not exceptions)
#   - Type coercion for the quantity parameter
# ---------------------------------------------------------------------------


async def get_nutrients_per_100g(food_name: str) -> dict[str, float] | None:
    """
    ADK tool: return per-100g nutrient values for *food_name*.

    Delegates to the MCP server with exception isolation — a tool error
    returns None (excluded from calculations) rather than crashing the agent.

    Args:
        food_name: Canonical food name (lowercase).

    Returns:
        Dict with protein_g, iron_mg, calcium_mg, vitamin_d_mcg, fiber_g
        — or None if not found or on any error.
    """
    from mcp_servers.usda_fooddata.server import (
        get_nutrients_per_100g as _mcp_get_nutrients,
    )

    logger.debug("[tool] get_nutrients_per_100g('%s')", food_name)
    try:
        result = await _mcp_get_nutrients(food_name)
        if result is None:
            logger.info("[tool] No USDA data for '%s'", food_name)
        return result
    except Exception as exc:  # noqa: BLE001
        logger.error("[tool] get_nutrients_per_100g('%s') failed: %s", food_name, exc)
        return None


async def get_portion_grams(
    food_name: str,
    quantity: float,
    unit: str,
) -> float | None:
    """
    ADK tool: return gram weight for *quantity* *unit* of *food_name*.

    Args:
        food_name: Canonical food name (lowercase).
        quantity:  Numeric amount.
        unit:      Unit string (e.g. 'cup', 'tablespoon').

    Returns:
        Total gram weight as a float, or None if no conversion found.
    """
    from mcp_servers.usda_fooddata.server import (
        get_portion_grams as _mcp_get_portion,
    )

    logger.debug("[tool] get_portion_grams('%s', %.2f, '%s')", food_name, quantity, unit)
    try:
        # Coerce quantity in case ADK passes it as a string
        qty = float(quantity)
        result = await _mcp_get_portion(food_name, qty, unit)
        if result is None:
            logger.info(
                "[tool] No portion data for '%s' (%s %s)", food_name, quantity, unit
            )
        return result
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "[tool] get_portion_grams('%s', %s, '%s') failed: %s",
            food_name, quantity, unit, exc,
        )
        return None


# ---------------------------------------------------------------------------
# ADK FunctionTool objects
# Import these when building an ADK LlmAgent that needs USDA access.
# ---------------------------------------------------------------------------

def build_adk_tools() -> list[Any]:
    """
    Build and return ADK FunctionTool objects for both USDA tools.

    Returns a list ready to pass to google.adk.agents.LlmAgent(tools=...).

    Usage:
        from tools.usda_tools import build_adk_tools
        agent = LlmAgent(
            name="nutrition_agent",
            model="gemini-2.5-flash",
            tools=build_adk_tools(),
        )

    Returns:
        List of FunctionTool instances, or plain callables if ADK is not
        installed (graceful degradation for environments without ADK).
    """
    try:
        from google.adk.tools import FunctionTool  # type: ignore[import]
        return [
            FunctionTool(get_nutrients_per_100g),
            FunctionTool(get_portion_grams),
        ]
    except ImportError:
        logger.warning(
            "google.adk.tools not available — returning plain callables. "
            "Install google-adk to use ADK FunctionTool wrappers."
        )
        return [get_nutrients_per_100g, get_portion_grams]
