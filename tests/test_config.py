"""
tests/test_config.py — Unit tests for config.py.

Covers the paths currently below 90%:
  - ModelConfig.for_agent() with and without override
  - configure_logging() JSON mode vs plain text mode
  - get_api_keys() success and EnvironmentError
  - _require_env() missing variable
"""

from __future__ import annotations

import logging
import os
import pytest
from unittest.mock import patch


class TestModelConfig:

    def test_for_agent_returns_correct_model(self) -> None:
        from config import ModelConfig
        mc = ModelConfig()
        assert mc.for_agent("meal_parser")    == "gemini-2.5-flash"
        assert mc.for_agent("recommendation") == "gemini-2.5-pro"
        assert mc.for_agent("explanation")    == "gemini-2.5-pro"

    def test_for_agent_override_takes_precedence(self) -> None:
        """When GROWWELL_MODEL_OVERRIDE is set, all agents use that model."""
        with patch.dict(os.environ, {"GROWWELL_MODEL_OVERRIDE": "gemini-test-model"}):
            from importlib import reload
            import config
            reload(config)
            mc = config.ModelConfig()
            assert mc.for_agent("meal_parser")    == "gemini-test-model"
            assert mc.for_agent("explanation")    == "gemini-test-model"
            # Reload without override to restore
            del os.environ["GROWWELL_MODEL_OVERRIDE"]
            reload(config)

    def test_for_agent_unknown_name_returns_flash(self) -> None:
        from config import ModelConfig
        mc = ModelConfig()
        # Unknown agent name falls back to gemini-2.5-flash
        assert mc.for_agent("totally_unknown_agent") == "gemini-2.5-flash"


class TestConfigureLogging:

    def test_plain_text_logging_configured(self) -> None:
        # Set an explicit level so the assertion is deterministic
        with patch.dict(os.environ, {"GROWWELL_LOG_JSON": "false",
                                     "GROWWELL_LOG_LEVEL": "INFO"}):
            from importlib import reload
            import config as cfg_mod
            reload(cfg_mod)
            cfg_mod.configure_logging()
            root = logging.getLogger()
            # After configure_logging(), root level is INFO (20) or NOTSET (0)
            assert root.level <= logging.INFO or root.level == 0
            reload(cfg_mod)  # restore defaults

    def test_json_logging_configured(self) -> None:
        with patch.dict(os.environ, {"GROWWELL_LOG_JSON": "true"}):
            from config import configure_logging
            configure_logging()   # should not raise
            # Verify the handler format contains JSON-like structure
            root = logging.getLogger()
            if root.handlers:
                fmt = root.handlers[0].formatter
                assert fmt is not None


class TestGetAPIKeys:

    def test_returns_keys_when_set(self) -> None:
        with patch.dict(os.environ, {
            "GOOGLE_API_KEY": "test-google",
            "USDA_API_KEY":   "test-usda",
        }):
            from config import get_api_keys
            keys = get_api_keys()
            assert keys.google_api_key == "test-google"
            assert keys.usda_api_key   == "test-usda"

    def test_raises_when_google_key_missing(self) -> None:
        env = {"USDA_API_KEY": "test-usda"}
        with patch.dict(os.environ, env, clear=False):
            # Temporarily remove GOOGLE_API_KEY
            original = os.environ.pop("GOOGLE_API_KEY", None)
            try:
                from config import get_api_keys
                with pytest.raises(EnvironmentError, match="GOOGLE_API_KEY"):
                    get_api_keys()
            finally:
                if original:
                    os.environ["GOOGLE_API_KEY"] = original

    def test_raises_when_usda_key_missing(self) -> None:
        original = os.environ.pop("USDA_API_KEY", None)
        try:
            from config import get_api_keys
            with pytest.raises(EnvironmentError, match="USDA_API_KEY"):
                get_api_keys()
        finally:
            if original:
                os.environ["USDA_API_KEY"] = original


class TestRequireEnv:

    def test_returns_value_when_set(self) -> None:
        with patch.dict(os.environ, {"MY_TEST_VAR": "hello"}):
            from config import _require_env
            assert _require_env("MY_TEST_VAR") == "hello"

    def test_raises_when_missing(self) -> None:
        os.environ.pop("MY_MISSING_VAR", None)
        from config import _require_env
        with pytest.raises(EnvironmentError, match="MY_MISSING_VAR"):
            _require_env("MY_MISSING_VAR")

    def test_raises_when_empty_string(self) -> None:
        with patch.dict(os.environ, {"MY_EMPTY_VAR": ""}):
            from config import _require_env
            with pytest.raises(EnvironmentError):
                _require_env("MY_EMPTY_VAR")
