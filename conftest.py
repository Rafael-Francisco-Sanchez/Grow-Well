"""
conftest.py — Project-wide pytest configuration.

Responsibilities:
  1. Add the project root to sys.path so all test files can import
     agents, schemas, orchestrator etc. without a package install.
  2. Provide shared fixtures used across multiple test files.
  3. Set environment stubs so config.py never raises EnvironmentError
     when API keys are absent during unit tests.
"""
from __future__ import annotations

import os
import sys

# Ensure project root is importable from any pytest invocation directory.
sys.path.insert(0, os.path.dirname(__file__))

# Stub out API keys for all unit tests — agents that need real keys
# mock the LLM/HTTP calls directly rather than going through the network.
os.environ.setdefault("GOOGLE_API_KEY", "test-google-key")
os.environ.setdefault("USDA_API_KEY",   "test-usda-key")

# Security: ensure the kill switch and LLM-disable flags are OFF at test start
# so tests that toggle these clean up properly with fixtures
os.environ.setdefault("GROWWELL_KILL_SWITCH",    "false")
os.environ.setdefault("GROWWELL_DISABLE_LLM",    "false")
os.environ.setdefault("GROWWELL_LOG_JSON",        "false")
os.environ.setdefault("GROWWELL_LOG_LEVEL",       "WARNING")

import pytest
from unittest.mock import MagicMock

from google.adk.sessions import InMemorySessionService


@pytest.fixture
def session() -> InMemorySessionService:
    """A fresh ADK InMemorySessionService for each test."""
    return InMemorySessionService()


@pytest.fixture
def mock_session() -> MagicMock:
    """
    A MagicMock standing in for InMemorySessionService.
    Use this for agents whose tests don't exercise session reads/writes.
    """
    return MagicMock(spec=InMemorySessionService)
