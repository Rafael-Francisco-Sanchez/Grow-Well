"""
security/kill_switch.py — GrowWell circuit breaker and kill switch.

Three independent mechanisms protect the pipeline:

  1. Hard kill switch  — GROWWELL_KILL_SWITCH=true in env or via toggle_kill_switch().
                         All pipeline runs immediately return a safe error.
                         Use for: emergency shutdown, maintenance, abuse response.

  2. LLM disable flag  — GROWWELL_DISABLE_LLM=true in env or via toggle_llm_disable().
                         LLM agents return empty output; deterministic agents run normally.
                         Use for: cost control, LLM provider outages, testing.

  3. Circuit breaker   — Auto-trips after N consecutive LLM failures within a window.
                         Resets automatically after RESET_AFTER_SECONDS.
                         Use for: protecting against LLM API degradation.

All state is in-process. For multi-worker deployments, replace with Redis flags.

Usage in orchestrator.py:
    from security.kill_switch import KillSwitch

    if KillSwitch.is_active():
        return GrowWellResponse(error=KillSwitch.active_reason())

    # Before each LLM call:
    if KillSwitch.llm_disabled():
        return []   # skip, trigger fallback

    # After a successful LLM call:
    KillSwitch.record_success()

    # After a failed LLM call:
    KillSwitch.record_failure()
"""

from __future__ import annotations

import logging
import os
import time
from threading import Lock

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Circuit breaker thresholds
# ---------------------------------------------------------------------------

# Trip the breaker after this many consecutive failures.
FAILURE_THRESHOLD: int = int(os.getenv("GROWWELL_CB_FAILURE_THRESHOLD", "5"))

# Automatically reset the breaker after this many seconds in the open state.
RESET_AFTER_SECONDS: float = float(os.getenv("GROWWELL_CB_RESET_SECONDS", "60.0"))

# Maximum meals per session (abuse prevention).
MAX_MEALS_PER_SESSION: int = int(os.getenv("GROWWELL_MAX_MEALS_PER_SESSION", "20"))


# ---------------------------------------------------------------------------
# Module-level state (protected by a threading lock for concurrent requests)
# ---------------------------------------------------------------------------

_lock = Lock()

# Hard kill switch — True means ALL pipeline runs are blocked.
_kill_switch_active: bool = os.getenv("GROWWELL_KILL_SWITCH", "false").lower() == "true"
_kill_switch_reason: str  = (
    "GrowWell is temporarily unavailable. Please try again later."
    if _kill_switch_active else ""
)

# LLM disable flag — True means LLM calls are skipped (deterministic agents run).
_llm_disabled: bool = os.getenv("GROWWELL_DISABLE_LLM", "false").lower() == "true"

# Circuit breaker state.
_consecutive_failures: int   = 0
_breaker_open_since:   float = 0.0   # epoch seconds; 0 means breaker is closed


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class KillSwitch:
    """
    Centralised safety controls for the GrowWell pipeline.

    All methods are class-level (no instantiation needed) and thread-safe.
    """

    # ── Hard kill switch ──────────────────────────────────────────────────

    @classmethod
    def is_active(cls) -> bool:
        """
        Return True if the hard kill switch is engaged OR the circuit
        breaker has tripped.  The orchestrator checks this at the top
        of every pipeline run.
        """
        with _lock:
            return _kill_switch_active or cls._breaker_is_open()

    @classmethod
    def active_reason(cls) -> str:
        """
        Return the human-readable reason the pipeline is blocked.
        Call only when is_active() is True.
        """
        with _lock:
            if _kill_switch_active:
                return _kill_switch_reason or "GrowWell is temporarily unavailable."
            if cls._breaker_is_open():
                remaining = int(
                    RESET_AFTER_SECONDS - (time.monotonic() - _breaker_open_since)
                )
                return (
                    f"GrowWell is temporarily pausing LLM calls after repeated errors. "
                    f"Please try again in {max(remaining, 1)} seconds."
                )
        return ""

    @classmethod
    def toggle_kill_switch(cls, active: bool, reason: str = "") -> None:
        """
        Programmatically engage or disengage the hard kill switch.

        Args:
            active: True to block all pipeline runs; False to re-enable.
            reason: Human-readable explanation shown to users when active=True.
        """
        global _kill_switch_active, _kill_switch_reason
        with _lock:
            _kill_switch_active = active
            _kill_switch_reason = reason if active else ""
        state = "ENGAGED" if active else "disengaged"
        logger.warning("Kill switch %s. Reason: %s", state, reason or "(none)")

    # ── LLM disable flag ──────────────────────────────────────────────────

    @classmethod
    def llm_disabled(cls) -> bool:
        """
        Return True if LLM calls should be skipped entirely.

        Returns True when any of the following apply:
          - The hard kill switch is engaged
          - The LLM disable flag is set
          - The circuit breaker has tripped

        Agents that check this should return their safe fallback output
        rather than calling the LLM.
        """
        with _lock:
            return _kill_switch_active or _llm_disabled or cls._breaker_is_open()

    @classmethod
    def toggle_llm_disable(cls, disabled: bool) -> None:
        """
        Enable or disable LLM calls across all agents.

        Args:
            disabled: True to skip all LLM calls; False to re-enable.
        """
        global _llm_disabled
        with _lock:
            _llm_disabled = disabled
        state = "DISABLED" if disabled else "enabled"
        logger.warning("LLM calls %s.", state)

    # ── Circuit breaker ───────────────────────────────────────────────────

    @classmethod
    def record_success(cls) -> None:
        """
        Record a successful LLM call. Resets the consecutive failure counter
        and closes the breaker if it was open.
        """
        global _consecutive_failures, _breaker_open_since
        with _lock:
            if _consecutive_failures > 0 or _breaker_open_since > 0:
                logger.info(
                    "Circuit breaker: success after %d failure(s) — resetting.",
                    _consecutive_failures,
                )
            _consecutive_failures = 0
            _breaker_open_since   = 0.0

    @classmethod
    def record_failure(cls) -> None:
        """
        Record a failed LLM call.  Trips the circuit breaker when
        consecutive failures reach FAILURE_THRESHOLD.
        """
        global _consecutive_failures, _breaker_open_since
        with _lock:
            _consecutive_failures += 1
            logger.warning(
                "Circuit breaker: failure %d/%d.",
                _consecutive_failures, FAILURE_THRESHOLD,
            )
            if _consecutive_failures >= FAILURE_THRESHOLD and _breaker_open_since == 0.0:
                _breaker_open_since = time.monotonic()
                logger.error(
                    "Circuit breaker TRIPPED after %d consecutive failures. "
                    "LLM calls suspended for %.0f seconds.",
                    _consecutive_failures, RESET_AFTER_SECONDS,
                )

    @classmethod
    def breaker_status(cls) -> dict:
        """
        Return a dict describing the current circuit breaker state.
        Exposed via GET /health for monitoring.
        """
        with _lock:
            open_ = cls._breaker_is_open()
            return {
                "breaker_open":         open_,
                "consecutive_failures": _consecutive_failures,
                "failure_threshold":    FAILURE_THRESHOLD,
                "reset_after_seconds":  RESET_AFTER_SECONDS,
                "seconds_until_reset":  (
                    max(0.0, RESET_AFTER_SECONDS - (time.monotonic() - _breaker_open_since))
                    if open_ else 0.0
                ),
            }

    @classmethod
    def reset_breaker(cls) -> None:
        """
        Manually reset the circuit breaker (admin/test use).
        Does not affect the hard kill switch or LLM disable flag.
        """
        global _consecutive_failures, _breaker_open_since
        with _lock:
            _consecutive_failures = 0
            _breaker_open_since   = 0.0
        logger.info("Circuit breaker manually reset.")

    # ── Session abuse prevention ──────────────────────────────────────────

    @classmethod
    def session_at_limit(cls, meal_count: int) -> bool:
        """
        Return True if the session has reached the maximum allowed meals.

        Args:
            meal_count: Current number of meals in the session.

        Returns:
            True if adding another meal should be blocked.
        """
        return meal_count >= MAX_MEALS_PER_SESSION

    @classmethod
    def session_limit_reason(cls) -> str:
        """User-safe message returned when the session meal limit is reached."""
        return (
            f"This session has reached the maximum of {MAX_MEALS_PER_SESSION} meals per day. "
            "Please start a new session tomorrow."
        )

    # ── Private helpers ───────────────────────────────────────────────────

    @classmethod
    def _breaker_is_open(cls) -> bool:
        """
        Return True if the circuit breaker is currently open (tripped).

        Automatically resets the breaker if RESET_AFTER_SECONDS have elapsed.
        Must be called with _lock held.
        """
        global _consecutive_failures, _breaker_open_since
        if _breaker_open_since == 0.0:
            return False
        elapsed = time.monotonic() - _breaker_open_since
        if elapsed >= RESET_AFTER_SECONDS:
            logger.info(
                "Circuit breaker auto-reset after %.0f seconds.", elapsed
            )
            _consecutive_failures = 0
            _breaker_open_since   = 0.0
            return False
        return True
