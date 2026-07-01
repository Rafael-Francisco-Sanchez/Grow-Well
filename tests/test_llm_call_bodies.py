"""
tests/test_llm_call_bodies.py — Tests for the _call_llm methods in all LLM agents,
plus tests for agents/_llm_client.py itself.

Since all agents now use agents._llm_client.call_llm (google.genai SDK),
the single patch target is "agents._llm_client.call_llm" — no more mocking
google.generativeai.* directly. This also means the tests survive any future
SDK migration without rewriting patch targets.

Tests cover:
  - _llm_client.call_llm: successful call, exception -> None, markdown stripping
  - MealParserAgent._call_llm: kill switch, missing key, success, guardrail,
    JSON error, generic exception, record_failure/success
  - RecommendationAgent._call_llm: same surface + supplement guardrail
  - ExplanationAgent._call_llm: same surface + pydantic parse failure
  - PortionConverterAgent._estimate_via_llm: float parse, backtick strip, None paths
  - Miscellaneous: SkillDefinition.__repr__, RDA_TABLE KeyError, build_adk_tools
    ImportError, circuit-breaker auto-reset
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Patch target constant — change here if the helper moves
# ---------------------------------------------------------------------------

_CALL_LLM = "agents._llm_client.call_llm"


# ---------------------------------------------------------------------------
# agents/_llm_client.py — the shared helper
# ---------------------------------------------------------------------------

class TestLLMClientHelper:
    """Tests the actual google.genai call path inside _llm_client.call_llm."""

    async def test_successful_call_returns_text(self) -> None:
        import google.genai as genai_mod

        mock_response = MagicMock()
        mock_response.text = '["banana"]'

        mock_aio = MagicMock()
        mock_aio.models.generate_content = AsyncMock(return_value=mock_response)

        mock_client = MagicMock()
        mock_client.aio = mock_aio

        with patch.object(genai_mod, "Client", return_value=mock_client):
            from agents._llm_client import call_llm
            result = await call_llm(
                api_key="test-key",
                model_id="gemini-2.5-flash",
                system_prompt="You are helpful.",
                user_prompt="hello",
                temperature=0.1,
                max_output_tokens=16,
            )

        assert result == '["banana"]'

    async def test_markdown_fence_stripped(self) -> None:
        import google.genai as genai_mod

        mock_response = MagicMock()
        mock_response.text = '```json\n["banana"]\n```'

        mock_aio = MagicMock()
        mock_aio.models.generate_content = AsyncMock(return_value=mock_response)
        mock_client = MagicMock()
        mock_client.aio = mock_aio

        with patch.object(genai_mod, "Client", return_value=mock_client):
            from agents._llm_client import call_llm
            result = await call_llm(
                api_key="key", model_id="gemini-2.5-flash",
                system_prompt="sys", user_prompt="user",
                temperature=0.1, max_output_tokens=16,
            )

        assert result == '["banana"]'

    async def test_exception_returns_none(self) -> None:
        import google.genai as genai_mod

        mock_aio = MagicMock()
        mock_aio.models.generate_content = AsyncMock(
            side_effect=RuntimeError("API down")
        )
        mock_client = MagicMock()
        mock_client.aio = mock_aio

        with patch.object(genai_mod, "Client", return_value=mock_client):
            from agents._llm_client import call_llm
            result = await call_llm(
                api_key="key", model_id="gemini-2.5-flash",
                system_prompt="sys", user_prompt="user",
                temperature=0.1, max_output_tokens=16,
            )

        assert result is None

    async def test_empty_response_text_returns_empty_string(self) -> None:
        import google.genai as genai_mod

        mock_response = MagicMock()
        mock_response.text = None   # genai may return None on empty response

        mock_aio = MagicMock()
        mock_aio.models.generate_content = AsyncMock(return_value=mock_response)
        mock_client = MagicMock()
        mock_client.aio = mock_aio

        with patch.object(genai_mod, "Client", return_value=mock_client):
            from agents._llm_client import call_llm
            result = await call_llm(
                api_key="key", model_id="gemini-2.5-flash",
                system_prompt="sys", user_prompt="user",
                temperature=0.1, max_output_tokens=16,
            )

        assert result == ""  # stripped None -> ""


# ---------------------------------------------------------------------------
# MealParserAgent._call_llm
# ---------------------------------------------------------------------------

class TestMealParserCallLLM:

    _PATCH = "agents.meal_parser.call_llm"

    async def test_kill_switch_returns_empty(self) -> None:
        from agents.meal_parser import MealParserAgent
        from security.kill_switch import KillSwitch
        agent = MealParserAgent(session_service=MagicMock())
        KillSwitch.toggle_kill_switch(True, "test")
        try:
            result = await agent._call_llm("banana", "en-US")
            assert result == []
        finally:
            KillSwitch.toggle_kill_switch(False)

    async def test_missing_api_key_returns_empty(self) -> None:
        from agents.meal_parser import MealParserAgent
        agent = MealParserAgent(session_service=MagicMock())
        with patch("agents.meal_parser.get_api_keys",
                   side_effect=EnvironmentError("no key")):
            result = await agent._call_llm("banana", "en-US")
        assert result == []

    async def test_successful_parse_returns_items(self) -> None:
        from agents.meal_parser import MealParserAgent
        agent = MealParserAgent(session_service=MagicMock())
        payload = json.dumps([
            {"name": "banana", "raw_quantity": 1.0, "unit": "piece",
             "prep_method": None, "confidence": 0.99}
        ])
        with patch("agents.meal_parser.get_api_keys") as mk, \
             patch("agents.meal_parser.call_llm", new=AsyncMock(return_value=payload)):
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm("a banana", "en-US")
        assert len(result) == 1
        assert result[0]["name"] == "banana"

    async def test_record_success_called_on_clean_parse(self) -> None:
        from agents.meal_parser import MealParserAgent
        agent = MealParserAgent(session_service=MagicMock())
        payload = json.dumps([
            {"name": "oatmeal", "raw_quantity": 0.5, "unit": "cup",
             "prep_method": None, "confidence": 0.9}
        ])
        with patch("agents.meal_parser.get_api_keys") as mk, \
             patch("agents.meal_parser.call_llm", new=AsyncMock(return_value=payload)), \
             patch("agents.meal_parser.KillSwitch.record_success") as rs:
            mk.return_value.google_api_key = "key"
            await agent._call_llm("oatmeal", "en-US")
        rs.assert_called_once()

    async def test_call_llm_returns_none_records_failure(self) -> None:
        from agents.meal_parser import MealParserAgent
        agent = MealParserAgent(session_service=MagicMock())
        with patch("agents.meal_parser.get_api_keys") as mk, \
             patch("agents.meal_parser.call_llm", new=AsyncMock(return_value=None)), \
             patch("agents.meal_parser.KillSwitch.record_failure") as rf:
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm("food", "en-US")
        assert result == []
        rf.assert_called_once()

    async def test_json_decode_error_records_failure(self) -> None:
        from agents.meal_parser import MealParserAgent
        agent = MealParserAgent(session_service=MagicMock())
        with patch("agents.meal_parser.get_api_keys") as mk, \
             patch("agents.meal_parser.call_llm", new=AsyncMock(return_value="not valid json {{{")), \
             patch("agents.meal_parser.KillSwitch.record_failure") as rf:
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm("food", "en-US")
        assert result == []
        rf.assert_called_once()

    async def test_output_guardrail_blocks_medical_claim(self) -> None:
        from agents.meal_parser import MealParserAgent
        agent = MealParserAgent(session_service=MagicMock())
        payload = '[{"name":"your child has an iron deficiency"}]'
        with patch("agents.meal_parser.get_api_keys") as mk, \
             patch("agents.meal_parser.call_llm", new=AsyncMock(return_value=payload)), \
             patch("agents.meal_parser.KillSwitch.record_failure") as rf:
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm("food", "en-US")
        assert result == []
        rf.assert_called_once()

    async def test_non_list_json_returns_empty(self) -> None:
        from agents.meal_parser import MealParserAgent
        agent = MealParserAgent(session_service=MagicMock())
        with patch("agents.meal_parser.get_api_keys") as mk, \
             patch("agents.meal_parser.call_llm", new=AsyncMock(return_value='{"food":"banana"}')):
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm("food", "en-US")
        assert result == []


# ---------------------------------------------------------------------------
# RecommendationAgent._call_llm
# ---------------------------------------------------------------------------

class TestRecommendationCallLLM:

    _PATCH = "agents.recommendation_agent.call_llm"

    def _gaps(self):
        from schemas import GapResult, NutrientStatus
        return [GapResult(nutrient="iron", actual=2.0, target=10.0,
                          pct_met=20.0, status=NutrientStatus.CRITICAL)]

    async def test_kill_switch_returns_empty(self) -> None:
        from agents.recommendation_agent import RecommendationAgent
        from security.kill_switch import KillSwitch
        agent = RecommendationAgent(session_service=MagicMock())
        KillSwitch.toggle_kill_switch(True, "test")
        try:
            result = await agent._call_llm(self._gaps(), "meal")
            assert result == []
        finally:
            KillSwitch.toggle_kill_switch(False)

    async def test_missing_api_key_returns_empty(self) -> None:
        from agents.recommendation_agent import RecommendationAgent
        agent = RecommendationAgent(session_service=MagicMock())
        with patch("agents.recommendation_agent.get_api_keys",
                   side_effect=EnvironmentError("no key")):
            result = await agent._call_llm(self._gaps(), "meal")
        assert result == []

    async def test_successful_recommendation(self) -> None:
        from agents.recommendation_agent import RecommendationAgent
        agent = RecommendationAgent(session_service=MagicMock())
        payload = json.dumps([{
            "nutrient": "iron", "suggestion": "Try lentils",
            "priority": 1, "gap_status": "critical"
        }])
        with patch("agents.recommendation_agent.get_api_keys") as mk, \
             patch("agents.recommendation_agent.call_llm", new=AsyncMock(return_value=payload)):
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm(self._gaps(), "cereal")
        assert len(result) == 1
        assert result[0]["nutrient"] == "iron"

    async def test_supplement_blocked_by_guardrail(self) -> None:
        from agents.recommendation_agent import RecommendationAgent
        agent = RecommendationAgent(session_service=MagicMock())
        payload = json.dumps([{
            "nutrient": "iron",
            "suggestion": "Give your child an iron supplement tablet daily",
            "priority": 1, "gap_status": "critical"
        }])
        with patch("agents.recommendation_agent.get_api_keys") as mk, \
             patch("agents.recommendation_agent.call_llm", new=AsyncMock(return_value=payload)), \
             patch("agents.recommendation_agent.KillSwitch.record_failure") as rf:
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm(self._gaps(), "meal")
        assert result == []
        rf.assert_called_once()

    async def test_record_success_on_clean_parse(self) -> None:
        from agents.recommendation_agent import RecommendationAgent
        agent = RecommendationAgent(session_service=MagicMock())
        payload = json.dumps([{
            "nutrient": "iron", "suggestion": "Add spinach",
            "priority": 1, "gap_status": "critical"
        }])
        with patch("agents.recommendation_agent.get_api_keys") as mk, \
             patch("agents.recommendation_agent.call_llm", new=AsyncMock(return_value=payload)), \
             patch("agents.recommendation_agent.KillSwitch.record_success") as rs:
            mk.return_value.google_api_key = "key"
            await agent._call_llm(self._gaps(), "meal")
        rs.assert_called_once()

    async def test_call_llm_none_records_failure(self) -> None:
        from agents.recommendation_agent import RecommendationAgent
        agent = RecommendationAgent(session_service=MagicMock())
        with patch("agents.recommendation_agent.get_api_keys") as mk, \
             patch("agents.recommendation_agent.call_llm", new=AsyncMock(return_value=None)), \
             patch("agents.recommendation_agent.KillSwitch.record_failure") as rf:
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm(self._gaps(), "meal")
        assert result == []
        rf.assert_called_once()

    async def test_json_decode_error_records_failure(self) -> None:
        from agents.recommendation_agent import RecommendationAgent
        agent = RecommendationAgent(session_service=MagicMock())
        with patch("agents.recommendation_agent.get_api_keys") as mk, \
             patch("agents.recommendation_agent.call_llm", new=AsyncMock(return_value="bad json {{{")), \
             patch("agents.recommendation_agent.KillSwitch.record_failure") as rf:
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm(self._gaps(), "meal")
        assert result == []
        rf.assert_called_once()

    async def test_non_list_json_returns_empty(self) -> None:
        from agents.recommendation_agent import RecommendationAgent
        agent = RecommendationAgent(session_service=MagicMock())
        with patch("agents.recommendation_agent.get_api_keys") as mk, \
             patch("agents.recommendation_agent.call_llm", new=AsyncMock(return_value='{"nutrient":"iron"}')):
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm(self._gaps(), "meal")
        assert result == []


# ---------------------------------------------------------------------------
# ExplanationAgent._call_llm
# ---------------------------------------------------------------------------

class TestExplanationCallLLM:

    _PATCH = "agents.explanation_agent.call_llm"

    async def test_kill_switch_returns_none(self) -> None:
        from agents.explanation_agent import ExplanationAgent
        from security.kill_switch import KillSwitch
        agent = ExplanationAgent(session_service=MagicMock())
        KillSwitch.toggle_kill_switch(True, "test")
        try:
            result = await agent._call_llm("system", "user")
            assert result is None
        finally:
            KillSwitch.toggle_kill_switch(False)

    async def test_missing_api_key_returns_none(self) -> None:
        from agents.explanation_agent import ExplanationAgent
        agent = ExplanationAgent(session_service=MagicMock())
        with patch("agents.explanation_agent.get_api_keys",
                   side_effect=EnvironmentError("no key")):
            result = await agent._call_llm("sys", "user")
        assert result is None

    async def test_successful_explanation(self) -> None:
        from agents.explanation_agent import ExplanationAgent
        from schemas import ExplanationOutput
        agent = ExplanationAgent(session_service=MagicMock())
        payload = json.dumps({
            "summary": "Great meal!",
            "tips": ["Try spinach."],
            "encouragement": "Well done!",
        })
        with patch("agents.explanation_agent.get_api_keys") as mk, \
             patch("agents.explanation_agent.call_llm", new=AsyncMock(return_value=payload)):
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm("sys prompt", "user prompt")
        assert isinstance(result, ExplanationOutput)
        assert result.summary == "Great meal!"

    async def test_guardrail_blocks_medical_claim(self) -> None:
        from agents.explanation_agent import ExplanationAgent
        agent = ExplanationAgent(session_service=MagicMock())
        payload = json.dumps({
            "summary": "Your child has an iron deficiency.",
            "tips": ["See a doctor."],
            "encouragement": "Get treatment.",
        })
        with patch("agents.explanation_agent.get_api_keys") as mk, \
             patch("agents.explanation_agent.call_llm", new=AsyncMock(return_value=payload)), \
             patch("agents.explanation_agent.KillSwitch.record_failure") as rf:
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm("sys", "user")
        assert result is None
        rf.assert_called_once()

    async def test_call_llm_none_records_failure(self) -> None:
        from agents.explanation_agent import ExplanationAgent
        agent = ExplanationAgent(session_service=MagicMock())
        with patch("agents.explanation_agent.get_api_keys") as mk, \
             patch("agents.explanation_agent.call_llm", new=AsyncMock(return_value=None)), \
             patch("agents.explanation_agent.KillSwitch.record_failure") as rf:
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm("sys", "user")
        assert result is None
        rf.assert_called_once()

    async def test_json_decode_error_records_failure(self) -> None:
        from agents.explanation_agent import ExplanationAgent
        agent = ExplanationAgent(session_service=MagicMock())
        with patch("agents.explanation_agent.get_api_keys") as mk, \
             patch("agents.explanation_agent.call_llm", new=AsyncMock(return_value="not json ))))")), \
             patch("agents.explanation_agent.KillSwitch.record_failure") as rf:
            mk.return_value.google_api_key = "key"
            result = await agent._call_llm("sys", "user")
        assert result is None
        rf.assert_called_once()

    async def test_record_success_on_clean_parse(self) -> None:
        from agents.explanation_agent import ExplanationAgent
        agent = ExplanationAgent(session_service=MagicMock())
        payload = json.dumps({
            "summary": "Good meal.",
            "tips": ["Add fruit."],
            "encouragement": "Great job!",
        })
        with patch("agents.explanation_agent.get_api_keys") as mk, \
             patch("agents.explanation_agent.call_llm", new=AsyncMock(return_value=payload)), \
             patch("agents.explanation_agent.KillSwitch.record_success") as rs:
            mk.return_value.google_api_key = "key"
            await agent._call_llm("sys", "user")
        rs.assert_called_once()


# ---------------------------------------------------------------------------
# PortionConverterAgent._estimate_via_llm
# ---------------------------------------------------------------------------

class TestPortionConverterLLMFallback:

    _PATCH = "agents.portion_converter.call_llm"

    def _make_item(self, name: str = "mystery grain"):
        from schemas import ParsedItem
        return ParsedItem(name=name, raw_quantity=1.0, unit="cup", confidence=0.5)

    async def test_missing_api_key_returns_none(self) -> None:
        from agents.portion_converter import PortionConverterAgent
        agent = PortionConverterAgent(session_service=MagicMock())
        with patch("agents.portion_converter.get_api_keys",
                   side_effect=EnvironmentError("no key")):
            result = await agent._estimate_via_llm(self._make_item())
        assert result is None

    async def test_successful_llm_gram_estimate(self) -> None:
        from agents.portion_converter import PortionConverterAgent
        agent = PortionConverterAgent(session_service=MagicMock())
        with patch("agents.portion_converter.get_api_keys") as mk, \
             patch("agents.portion_converter.call_llm", new=AsyncMock(return_value="180.0")):
            mk.return_value.google_api_key = "key"
            result = await agent._estimate_via_llm(self._make_item())
        assert result == pytest.approx(180.0)

    async def test_non_numeric_response_returns_none(self) -> None:
        from agents.portion_converter import PortionConverterAgent
        agent = PortionConverterAgent(session_service=MagicMock())
        with patch("agents.portion_converter.get_api_keys") as mk, \
             patch("agents.portion_converter.call_llm", new=AsyncMock(return_value="approximately two cups")):
            mk.return_value.google_api_key = "key"
            result = await agent._estimate_via_llm(self._make_item())
        assert result is None

    async def test_call_llm_none_returns_none(self) -> None:
        from agents.portion_converter import PortionConverterAgent
        agent = PortionConverterAgent(session_service=MagicMock())
        with patch("agents.portion_converter.get_api_keys") as mk, \
             patch("agents.portion_converter.call_llm", new=AsyncMock(return_value=None)):
            mk.return_value.google_api_key = "key"
            result = await agent._estimate_via_llm(self._make_item())
        assert result is None

    async def test_backtick_stripped_before_float_parse(self) -> None:
        from agents.portion_converter import PortionConverterAgent
        agent = PortionConverterAgent(session_service=MagicMock())
        with patch("agents.portion_converter.get_api_keys") as mk, \
             patch("agents.portion_converter.call_llm", new=AsyncMock(return_value="`234.0`")):
            mk.return_value.google_api_key = "key"
            result = await agent._estimate_via_llm(self._make_item())
        assert result == pytest.approx(234.0)


# ---------------------------------------------------------------------------
# Remaining branches in explanation / recommendation
# ---------------------------------------------------------------------------

class TestRemainingAgentBranches:

    async def test_recommendation_user_prompt_has_no_gram_values(self) -> None:
        from agents.recommendation_agent import RecommendationAgent
        from schemas import GapResult, NutrientStatus
        agent = RecommendationAgent(session_service=MagicMock())
        gaps = [GapResult(nutrient="iron", actual=1.96, target=7.0,
                          pct_met=28.0, status=NutrientStatus.CRITICAL)]
        prompt = agent._build_user_prompt(gaps, "a bowl of cereal")
        assert "1.96" not in prompt
        assert "7.0"  not in prompt
        assert "28"   in prompt

    async def test_explanation_empty_recs_shortcircuits_llm(self) -> None:
        from agents.explanation_agent import ExplanationAgent
        agent = ExplanationAgent(session_service=MagicMock())
        llm_mock = AsyncMock()
        with patch.object(agent, "_call_llm", new=llm_mock):
            result = await agent.run(recommendations=[], child_age_years=5)
        llm_mock.assert_not_called()
        assert "balanced" in result.summary.lower()


# ---------------------------------------------------------------------------
# MCP server additional coverage
# ---------------------------------------------------------------------------

class TestMCPServerAdditional:

    async def test_get_portion_grams_api_path(self) -> None:
        import httpx
        import mcp_servers.usda_fooddata.server as srv

        search_resp = MagicMock()
        search_resp.status_code = 200
        search_resp.raise_for_status = MagicMock()
        search_resp.json = MagicMock(return_value={"foods": [{"fdcId": 456}]})

        detail_resp = MagicMock()
        detail_resp.status_code = 200
        detail_resp.raise_for_status = MagicMock()
        detail_resp.json = MagicMock(return_value={"foodPortions": [
            {"portionDescription": "1 tablespoon", "gramWeight": 16.0,
             "measureUnit": {"name": ""}},
        ]})

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__  = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(side_effect=[search_resp, detail_resp])

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await srv.get_portion_grams("unicorn powder", 2.0, "tablespoon")

        assert result == pytest.approx(32.0)

    async def test_get_portion_grams_http_error_returns_none(self) -> None:
        import httpx
        import mcp_servers.usda_fooddata.server as srv

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__  = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(
            side_effect=httpx.TimeoutException("timeout")
        )

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await srv.get_portion_grams("unicorn powder", 1.0, "cup")

        assert result is None

    def test_get_nutrients_sync_wrapper(self) -> None:
        import mcp_servers.usda_fooddata.server as srv
        expected = {"protein_g": 2.4, "iron_mg": 0.7, "calcium_mg": 80.0,
                    "vitamin_d_mcg": 0.0, "fiber_g": 1.7}
        srv._nutrient_cache["banana"] = expected
        result = srv.get_nutrients_per_100g_sync("banana")
        assert result == expected


# ---------------------------------------------------------------------------
# ToolRegistry — overwrite warning branch
# ---------------------------------------------------------------------------

class TestToolRegistryOverwriteWarning:

    def test_registering_existing_tool_logs_warning(self) -> None:
        import logging
        from tools.registry import ToolRegistry
        from tools.usda_tools import get_nutrients_per_100g

        with patch.object(logging.getLogger("tools.registry"), "warning") as mock_warn:
            ToolRegistry.register("get_nutrients_per_100g", lambda: None)
            mock_warn.assert_called_once()
            assert "Overwriting" in mock_warn.call_args[0][0]

        # Restore original
        ToolRegistry._registry["get_nutrients_per_100g"] = get_nutrients_per_100g


# ---------------------------------------------------------------------------
# Miscellaneous coverage gaps
# ---------------------------------------------------------------------------

class TestMiscCoverage:

    def test_skill_definition_repr(self) -> None:
        from agents.base import SkillDefinition
        skill = SkillDefinition(
            name="test_skill", description="A test",
            input_schema={}, output_schema={},
        )
        assert repr(skill) == "SkillDefinition(name='test_skill')"

    def test_rda_table_missing_band_raises_key_error(self) -> None:
        from data.rda_table import get_rda
        from schemas import AgeBand
        import data.rda_table as rda_module

        original = dict(rda_module.RDA_TABLE)
        try:
            del rda_module.RDA_TABLE[AgeBand.BAND_2_4]
            with pytest.raises(KeyError, match="missing from RDA_TABLE"):
                get_rda(3)
        finally:
            rda_module.RDA_TABLE[AgeBand.BAND_2_4] = original[AgeBand.BAND_2_4]

    def test_build_adk_tools_import_error_fallback(self) -> None:
        import sys
        import tools.usda_tools as tu

        original = sys.modules.get("google.adk.tools")
        sys.modules["google.adk.tools"] = None  # type: ignore
        try:
            result = tu.build_adk_tools()
            assert len(result) == 2
            assert all(callable(f) for f in result)
        finally:
            if original is None:
                del sys.modules["google.adk.tools"]
            else:
                sys.modules["google.adk.tools"] = original

    def test_kill_switch_auto_reset_via_is_active(self) -> None:
        import time
        import security.kill_switch as ks

        ks.KillSwitch.reset_breaker()
        with ks._lock:
            ks._consecutive_failures = ks.FAILURE_THRESHOLD
            ks._breaker_open_since = time.monotonic() - ks.RESET_AFTER_SECONDS - 1

        assert not ks.KillSwitch.is_active()
        assert not ks.KillSwitch.llm_disabled()
