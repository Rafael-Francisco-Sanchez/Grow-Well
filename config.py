"""
config.py — GrowWell centralised configuration.

All tuneable parameters live here. Agents and the Orchestrator import from
this module — never from os.environ directly.

Environment variables are loaded from .env via python-dotenv.
Copy .env.example to .env and fill in your keys before running.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv  # pip install python-dotenv

load_dotenv()  # reads .env in the project root; no-op if file is absent


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelConfig:
    """
    Gemini model IDs pinned per agent role.

    Design rationale:
      - gemini-2.5-flash: Meal Parser and Portion Converter — speed matters,
        structured extraction is well within Flash's capability.
      - gemini-2.5-pro:   Recommendation and Explanation — quality and nuance
        matter more here; these are the user-facing outputs.

    To swap all agents to Flash (e.g. for cost testing), set
    GROWWELL_MODEL_OVERRIDE in .env.
    """

    # Per-agent model selection
    meal_parser: str = field(
        default_factory=lambda: os.getenv("GROWWELL_MODEL_PARSER", "gemini-2.5-flash")
    )
    portion_converter: str = field(
        default_factory=lambda: os.getenv("GROWWELL_MODEL_CONVERTER", "gemini-2.5-flash")
    )
    recommendation: str = field(
        default_factory=lambda: os.getenv("GROWWELL_MODEL_RECOMMENDATION", "gemini-2.5-pro")
    )
    explanation: str = field(
        default_factory=lambda: os.getenv("GROWWELL_MODEL_EXPLANATION", "gemini-2.5-pro")
    )

    # Global override — if set, all agents use this model (useful for testing)
    override: str | None = field(
        default_factory=lambda: os.getenv("GROWWELL_MODEL_OVERRIDE")
    )

    def for_agent(self, agent_name: str) -> str:
        """Return the effective model ID for a given agent name."""
        if self.override:
            return self.override
        return getattr(self, agent_name, "gemini-2.5-flash")


# ---------------------------------------------------------------------------
# API keys
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class APIKeys:
    """External API credentials loaded from environment."""

    google_api_key: str = field(
        default_factory=lambda: _require_env("GOOGLE_API_KEY")
    )
    usda_api_key: str = field(
        default_factory=lambda: _require_env("USDA_API_KEY")
    )


# ---------------------------------------------------------------------------
# Pipeline behaviour
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PipelineConfig:
    """Tuneable parameters for the Orchestrator pipeline."""

    # Minimum parser confidence to include an item (below this → warning + skip)
    min_parser_confidence: float = float(
        os.getenv("GROWWELL_MIN_CONFIDENCE", "0.4")
    )

    # LLM temperature for creative agents (Recommendation, Explanation)
    creative_temperature: float = float(
        os.getenv("GROWWELL_CREATIVE_TEMP", "0.7")
    )

    # LLM temperature for extraction agents (Meal Parser, Portion Converter)
    extraction_temperature: float = float(
        os.getenv("GROWWELL_EXTRACTION_TEMP", "0.1")
    )

    # Max tokens for LLM responses — keep low to control latency
    max_tokens: int = int(os.getenv("GROWWELL_MAX_TOKENS", "1024"))

    # USDA API timeout in seconds
    usda_timeout_seconds: float = float(
        os.getenv("GROWWELL_USDA_TIMEOUT", "5.0")
    )

    # Locale for the Meal Parser
    default_locale: str = os.getenv("GROWWELL_LOCALE", "en-US")


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LogConfig:
    """Logging configuration."""

    level: str = os.getenv("GROWWELL_LOG_LEVEL", "INFO")
    format: str = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"


# ---------------------------------------------------------------------------
# Assembled settings object — import this in agents and orchestrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    """
    Top-level settings object. Import and use as:

        from config import settings
        model_id = settings.models.for_agent("meal_parser")
    """

    models: ModelConfig = field(default_factory=ModelConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    log: LogConfig = field(default_factory=LogConfig)
    # Note: APIKeys reads from env at construction time — instantiated lazily
    #       in get_api_keys() to avoid crashing on import if keys are missing.


# Singleton — one Settings object per process.
settings = Settings()


def get_api_keys() -> APIKeys:
    """
    Load and return API keys. Call this lazily (not at module import time)
    so that unit tests can set environment variables before keys are read.

    Raises:
        EnvironmentError: If a required key is missing from the environment.
    """
    return APIKeys()


def configure_logging() -> None:
    """
    Apply GrowWell logging configuration. Call once from main.py / orchestrator.py.

    When GROWWELL_LOG_JSON=true (recommended for production / demo recording),
    each log record is emitted as a compact JSON object on a single line:
        {"time": "...", "level": "INFO", "agent": "MealParserAgent", "msg": "..."}

    Plain text format is used otherwise (easier to read during development).
    """
    use_json = os.getenv("GROWWELL_LOG_JSON", "false").lower() == "true"

    if use_json:
        fmt = (
            '{"time":"%(asctime)s","level":"%(levelname)s",'
            '"agent":"%(name)s","msg":"%(message)s"}'
        )
    else:
        fmt = settings.log.format

    logging.basicConfig(
        level=getattr(logging, settings.log.level.upper(), logging.INFO),
        format=fmt,
        force=True,   # Override any root handler already configured (e.g. by ADK)
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _require_env(var_name: str) -> str:
    """
    Read a required environment variable.

    Raises:
        EnvironmentError: With a clear message if the variable is unset.
    """
    value = os.getenv(var_name)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{var_name}' is not set. "
            f"Copy .env.example to .env and fill in your credentials."
        )
    return value
