"""
tools/registry.py — GrowWell Tool Registry.

Centralises all tool registrations so:
  - Agents reference tools by name, not by import path.
  - Swapping a tool implementation (e.g. mock vs live) requires one change here.
  - The Orchestrator can introspect available tools for logging and health checks.

Usage:
    from tools.registry import ToolRegistry

    # Get a callable by name
    get_nutrients = ToolRegistry.get("get_nutrients_per_100g")
    result = await get_nutrients("banana")

    # Check availability
    if ToolRegistry.available("get_portion_grams"):
        ...

    # List all registered tools
    print(ToolRegistry.list_tools())
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


class ToolRegistry:
    """
    Singleton registry mapping tool names to async callable implementations.

    All tools are registered at module import time via _REGISTRY.
    Tests can call ToolRegistry.override() to inject mocks without patching
    individual import paths.
    """

    _registry: dict[str, Callable[..., Any]] = {}
    _overrides: dict[str, Callable[..., Any]] = {}

    @classmethod
    def get(cls, name: str) -> Callable[..., Any]:
        """
        Return the callable registered under *name*.

        Checks overrides first (for test injection), then the main registry.

        Args:
            name: Tool name as registered (e.g. 'get_nutrients_per_100g').

        Returns:
            Async callable that implements the tool.

        Raises:
            KeyError: If no tool with that name is registered.
        """
        if name in cls._overrides:
            logger.debug("[registry] Using override for tool '%s'", name)
            return cls._overrides[name]
        if name in cls._registry:
            return cls._registry[name]
        raise KeyError(
            f"Tool '{name}' is not registered. "
            f"Available tools: {cls.list_tools()}"
        )

    @classmethod
    def register(cls, name: str, fn: Callable[..., Any]) -> None:
        """
        Register a callable under *name*.

        Args:
            name: Unique tool identifier.
            fn:   Async callable implementing the tool.
        """
        if name in cls._registry:
            logger.warning("[registry] Overwriting existing tool '%s'", name)
        cls._registry[name] = fn
        logger.debug("[registry] Registered tool '%s'", name)

    @classmethod
    def override(cls, name: str, fn: Callable[..., Any]) -> None:
        """
        Register a temporary override (e.g. a mock for testing).

        Overrides take precedence over registered tools.
        Call clear_overrides() to remove all overrides after a test.

        Args:
            name: Tool name to override.
            fn:   Replacement callable.
        """
        cls._overrides[name] = fn
        logger.debug("[registry] Override set for tool '%s'", name)

    @classmethod
    def clear_overrides(cls) -> None:
        """Remove all test overrides and restore registered implementations."""
        cls._overrides.clear()
        logger.debug("[registry] All overrides cleared")

    @classmethod
    def available(cls, name: str) -> bool:
        """Return True if a tool with *name* is registered or overridden."""
        return name in cls._overrides or name in cls._registry

    @classmethod
    def list_tools(cls) -> list[str]:
        """Return a sorted list of all registered tool names."""
        return sorted(set(cls._registry) | set(cls._overrides))

    @classmethod
    def health(cls) -> dict[str, Any]:
        """
        Return a health-check dict for the GET /health endpoint.

        Includes tool names and whether each has an active override.
        """
        return {
            "registered_tools": sorted(cls._registry.keys()),
            "active_overrides": sorted(cls._overrides.keys()),
            "tool_count": len(cls._registry),
        }


# ---------------------------------------------------------------------------
# Default registrations — executed at import time
# ---------------------------------------------------------------------------

def _register_defaults() -> None:
    """Register the standard USDA tools. Called once at module import."""
    from tools.usda_tools import get_nutrients_per_100g, get_portion_grams

    ToolRegistry.register("get_nutrients_per_100g", get_nutrients_per_100g)
    ToolRegistry.register("get_portion_grams",      get_portion_grams)

    logger.debug("[registry] Default tools registered: %s", ToolRegistry.list_tools())


_register_defaults()
