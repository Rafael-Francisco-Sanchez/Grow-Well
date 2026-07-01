"""
agents/base.py — Shared protocol and base class for all GrowWell agents.

Every agent in the pipeline must:
  1. Declare a SKILL constant (AgentSkill) describing its contract.
  2. Subclass BaseAgent and implement the `run` coroutine.

The Orchestrator uses SKILL.name and SKILL.description for routing and
logging. It never inspects the schema dicts at runtime — those exist as
developer documentation only.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Protocol, runtime_checkable

from google.adk.sessions import InMemorySessionService  # type: ignore[import]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# AgentSkill — the declarative contract for each agent
# ---------------------------------------------------------------------------


@runtime_checkable
class AgentSkill(Protocol):
    """
    Structural protocol declaring a skill's identity and I/O contract.

    Implementing this protocol (via a module-level SKILL constant) is what
    makes a module recognisable as a GrowWell agent to the Orchestrator.
    The input_schema and output_schema are documentation-only dicts in the
    MVP; in a production system they would drive JSON Schema validation.
    """

    name: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


# ---------------------------------------------------------------------------
# Concrete SkillDefinition dataclass (used by each agent module)
# ---------------------------------------------------------------------------


class SkillDefinition:
    """
    Lightweight value object that satisfies the AgentSkill protocol.

    Usage in each agent module:
        SKILL = SkillDefinition(
            name="parse_meal_description",
            description="Extracts food items from NL input.",
            input_schema={"text": "str"},
            output_schema={"items": "list[ParsedItem]"},
        )
    """

    __slots__ = ("name", "description", "input_schema", "output_schema")

    def __init__(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        output_schema: dict[str, Any],
    ) -> None:
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.output_schema = output_schema

    def __repr__(self) -> str:
        return f"SkillDefinition(name={self.name!r})"


# ---------------------------------------------------------------------------
# BaseAgent — all pipeline agents inherit from this
# ---------------------------------------------------------------------------


class BaseAgent(ABC):
    """
    Abstract base for all GrowWell pipeline agents.

    Subclasses must:
      - Define a module-level SKILL = SkillDefinition(...)
      - Implement `async def run(self, ...)` with typed arguments and return.

    The `session` parameter is always read-only from the agent's perspective;
    only the Orchestrator mutates session state.
    """

    # Each subclass should shadow this with its module-level SKILL constant.
    SKILL: ClassVar[SkillDefinition]

    def __init__(self, session_service: InMemorySessionService) -> None:
        """
        Args:
            session_service: Shared session instance injected by the Orchestrator.
                             Agents read context from it but never write to it.
        """
        self._session = session_service
        self._log = logging.getLogger(self.__class__.__name__)

    @abstractmethod
    async def run(self, **kwargs: Any) -> Any:
        """
        Execute the agent's skill.

        Each subclass defines its own typed signature via an overloaded
        `run` method. The abstract signature here uses **kwargs so the
        ABC machinery doesn't enforce parameter names — each concrete
        agent's own type hints do that job.
        """
        ...

    def _log_start(self, **context: Any) -> None:
        """Structured log entry at the start of a run. Call from subclass run()."""
        self._log.info("Starting %s | context=%s", self.SKILL.name, context)

    def _log_done(self, result_summary: str) -> None:
        """Structured log entry on successful completion."""
        self._log.info("Completed %s | %s", self.SKILL.name, result_summary)
