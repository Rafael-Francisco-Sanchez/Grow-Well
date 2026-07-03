"""
tests/test_mcp_server.py — Unit tests for mcp_servers/usda_fooddata/server.py.

All HTTP calls are mocked with httpx.  Tests cover:
  - _load_portion_table: happy path, missing file, caching
  - _get_api_key: present, missing
  - _get_with_retry: 200 passthrough, 429 retry, exhausted retries
  - _parse_nutrients: both USDA response shapes, missing nutrients default to 0.0
  - _match_portion: match found, no match, zero gram weight skipped
  - get_nutrients_per_100g: cache hit, API hit, no results
  - get_portion_grams: offline table hit, API hit, miss
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch, mock_open

import httpx
import pytest


# Reset module-level caches before each test to avoid cross-test pollution
@pytest.fixture(autouse=True)
def reset_caches():
    import mcp_servers.usda_fooddata.server as srv
    srv._nutrient_cache.clear()
    srv._portion_table.clear()
    yield
    srv._nutrient_cache.clear()
    srv._portion_table.clear()


# ---------------------------------------------------------------------------
# _load_portion_table
# ---------------------------------------------------------------------------

class TestLoadPortionTable:

    def test_loads_real_table(self) -> None:
        from mcp_servers.usda_fooddata.server import _load_portion_table
        table = _load_portion_table()
        assert isinstance(table, dict)
        assert "banana" in table
        assert "_meta" not in table   # should be stripped

    def test_cached_on_second_call(self) -> None:
        from mcp_servers.usda_fooddata.server import _load_portion_table
        t1 = _load_portion_table()
        t2 = _load_portion_table()
        assert t1 is t2   # same object — cache hit

    def test_missing_file_returns_empty_dict(self) -> None:
        import mcp_servers.usda_fooddata.server as srv
        with patch.object(srv, "_PORTION_TABLE_PATH", Path("/nonexistent/path.json")):
            table = srv._load_portion_table()
        assert table == {}


# ---------------------------------------------------------------------------
# _get_api_key
# ---------------------------------------------------------------------------

class TestGetApiKey:

    def test_returns_key_when_set(self) -> None:
        from mcp_servers.usda_fooddata.server import _get_api_key
        with patch.dict(os.environ, {"USDA_API_KEY": "test-key-123"}):
            assert _get_api_key() == "test-key-123"

    def test_raises_when_missing(self) -> None:
        from mcp_servers.usda_fooddata.server import _get_api_key
        original = os.environ.pop("USDA_API_KEY", None)
        try:
            with pytest.raises(EnvironmentError, match="USDA_API_KEY"):
                _get_api_key()
        finally:
            if original:
                os.environ["USDA_API_KEY"] = original

    def test_raises_when_empty(self) -> None:
        from mcp_servers.usda_fooddata.server import _get_api_key
        with patch.dict(os.environ, {"USDA_API_KEY": ""}):
            with pytest.raises(EnvironmentError):
                _get_api_key()

    def test_strips_whitespace(self) -> None:
        from mcp_servers.usda_fooddata.server import _get_api_key
        with patch.dict(os.environ, {"USDA_API_KEY": "  abc123  "}):
            assert _get_api_key() == "abc123"


# ---------------------------------------------------------------------------
# _get_with_retry
# ---------------------------------------------------------------------------

class TestGetWithRetry:

    async def test_200_returned_immediately(self) -> None:
        from mcp_servers.usda_fooddata.server import _get_with_retry

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()

        mock_client = MagicMock()
        mock_client.get = AsyncMock(return_value=mock_resp)

        result = await _get_with_retry(mock_client, "http://example.com", {})
        assert result is mock_resp
        assert mock_client.get.call_count == 1

    async def test_429_retried_then_succeeds(self) -> None:
        from mcp_servers.usda_fooddata.server import _get_with_retry
        import mcp_servers.usda_fooddata.server as srv

        rate_limited = MagicMock()
        rate_limited.status_code = 429

        success = MagicMock()
        success.status_code = 200
        success.raise_for_status = MagicMock()

        mock_client = MagicMock()
        mock_client.get = AsyncMock(side_effect=[rate_limited, success])

        with patch.object(srv.asyncio, "sleep", new=AsyncMock()):
            result = await _get_with_retry(mock_client, "http://example.com", {})

        assert result is success
        assert mock_client.get.call_count == 2

    async def test_all_retries_exhausted_raises(self) -> None:
        from mcp_servers.usda_fooddata.server import _get_with_retry, _MAX_RETRIES
        import mcp_servers.usda_fooddata.server as srv

        rate_limited = MagicMock()
        rate_limited.status_code = 429

        error_resp = MagicMock()
        error_resp.status_code = 429
        error_resp.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError("429", request=MagicMock(), response=error_resp)
        )

        mock_client = MagicMock()
        mock_client.get = AsyncMock(
            side_effect=[rate_limited] * _MAX_RETRIES + [error_resp]
        )

        with patch.object(srv.asyncio, "sleep", new=AsyncMock()):
            with pytest.raises(httpx.HTTPStatusError):
                await _get_with_retry(mock_client, "http://example.com", {})


# ---------------------------------------------------------------------------
# _parse_nutrients
# ---------------------------------------------------------------------------

class TestParseNutrients:

    def test_parses_detail_endpoint_shape(self) -> None:
        """Detail endpoint: nutrient metadata nested under 'nutrient' key."""
        from mcp_servers.usda_fooddata.server import _parse_nutrients

        food_detail = {"foodNutrients": [
            {"nutrient": {"id": 1003, "name": "Protein"},  "amount": 2.4},
            {"nutrient": {"id": 1089, "name": "Iron"},     "amount": 0.7},
            {"nutrient": {"id": 1087, "name": "Calcium"},  "amount": 80.0},
            {"nutrient": {"id": 1114, "name": "Vitamin D"},"amount": 1.2},
            {"nutrient": {"id": 1079, "name": "Fiber"},    "amount": 3.1},
        ]}
        result = _parse_nutrients(food_detail)
        assert result["protein_g"]     == pytest.approx(2.4)
        assert result["iron_mg"]       == pytest.approx(0.7)
        assert result["calcium_mg"]    == pytest.approx(80.0)
        assert result["vitamin_d_mcg"] == pytest.approx(1.2)
        assert result["fiber_g"]       == pytest.approx(3.1)

    def test_parses_flat_shape(self) -> None:
        """Search endpoint: nutrientId at top level."""
        from mcp_servers.usda_fooddata.server import _parse_nutrients

        food_detail = {"foodNutrients": [
            {"nutrientId": 1003, "value": 10.0},
            {"nutrientId": 1089, "value": 2.0},
            {"nutrientId": 1087, "value": 500.0},
        ]}
        result = _parse_nutrients(food_detail)
        assert result["protein_g"]  == pytest.approx(10.0)
        assert result["iron_mg"]    == pytest.approx(2.0)
        assert result["calcium_mg"] == pytest.approx(500.0)

    def test_missing_nutrient_defaults_to_zero(self) -> None:
        from mcp_servers.usda_fooddata.server import _parse_nutrients
        result = _parse_nutrients({"foodNutrients": []})
        assert result["protein_g"]     == 0.0
        assert result["iron_mg"]       == 0.0
        assert result["calcium_mg"]    == 0.0
        assert result["vitamin_d_mcg"] == 0.0
        assert result["fiber_g"]       == 0.0

    def test_unknown_nutrient_ids_ignored(self) -> None:
        from mcp_servers.usda_fooddata.server import _parse_nutrients
        food_detail = {"foodNutrients": [
            {"nutrient": {"id": 9999, "name": "Unknown"}, "amount": 999.0},
            {"nutrient": {"id": 1003, "name": "Protein"}, "amount": 5.0},
        ]}
        result = _parse_nutrients(food_detail)
        assert result["protein_g"] == pytest.approx(5.0)
        assert len(result) == 17   # only the 17 GrowWell nutrients


# ---------------------------------------------------------------------------
# _match_portion
# ---------------------------------------------------------------------------

class TestMatchPortion:

    def test_matches_unit_in_description(self) -> None:
        from mcp_servers.usda_fooddata.server import _match_portion
        food_detail = {"foodPortions": [
            {"portionDescription": "1 cup", "gramWeight": 234.0,
             "measureUnit": {"name": ""}},
        ]}
        result = _match_portion(food_detail, 0.5, "cup")
        assert result == pytest.approx(117.0)

    def test_matches_unit_in_measure_unit_name(self) -> None:
        from mcp_servers.usda_fooddata.server import _match_portion
        food_detail = {"foodPortions": [
            {"portionDescription": "1 serving", "gramWeight": 100.0,
             "measureUnit": {"name": "tablespoon"}},
        ]}
        result = _match_portion(food_detail, 2.0, "tablespoon")
        assert result == pytest.approx(200.0)

    def test_no_match_returns_none(self) -> None:
        from mcp_servers.usda_fooddata.server import _match_portion
        food_detail = {"foodPortions": [
            {"portionDescription": "1 cup", "gramWeight": 200.0,
             "measureUnit": {"name": ""}},
        ]}
        result = _match_portion(food_detail, 1.0, "slice")
        assert result is None

    def test_zero_gram_weight_skipped(self) -> None:
        from mcp_servers.usda_fooddata.server import _match_portion
        food_detail = {"foodPortions": [
            {"portionDescription": "1 cup", "gramWeight": 0.0,
             "measureUnit": {"name": ""}},
            {"portionDescription": "1 cup cooked", "gramWeight": 234.0,
             "measureUnit": {"name": ""}},
        ]}
        result = _match_portion(food_detail, 1.0, "cup")
        assert result == pytest.approx(234.0)

    def test_empty_portions_returns_none(self) -> None:
        from mcp_servers.usda_fooddata.server import _match_portion
        result = _match_portion({"foodPortions": []}, 1.0, "cup")
        assert result is None


# ---------------------------------------------------------------------------
# get_nutrients_per_100g (integration with mocks)
# ---------------------------------------------------------------------------

class TestGetNutrientsIntegration:

    async def test_cache_hit_skips_api(self) -> None:
        import mcp_servers.usda_fooddata.server as srv
        cached = {"protein_g": 5.0, "iron_mg": 1.0, "calcium_mg": 300.0,
                  "vitamin_d_mcg": 0.0, "fiber_g": 2.0}
        srv._nutrient_cache["banana"] = cached

        with patch("httpx.AsyncClient") as mock_http:
            result = await srv.get_nutrients_per_100g("banana")

        mock_http.assert_not_called()
        assert result is cached

    async def test_api_called_on_cache_miss(self) -> None:
        import mcp_servers.usda_fooddata.server as srv

        search_resp = MagicMock()
        search_resp.status_code = 200
        search_resp.raise_for_status = MagicMock()
        search_resp.json = MagicMock(return_value={"foods": [{"fdcId": 123}]})

        detail_resp = MagicMock()
        detail_resp.status_code = 200
        detail_resp.raise_for_status = MagicMock()
        detail_resp.json = MagicMock(return_value={"foodNutrients": [
            {"nutrient": {"id": 1003}, "amount": 2.4},
            {"nutrient": {"id": 1089}, "amount": 0.7},
            {"nutrient": {"id": 1087}, "amount": 80.0},
        ]})

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__  = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(side_effect=[search_resp, detail_resp])

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await srv.get_nutrients_per_100g("oatmeal")

        assert result is not None
        assert result["protein_g"] == pytest.approx(2.4)
        # Should now be cached
        assert "oatmeal" in srv._nutrient_cache

    async def test_no_search_results_returns_none(self) -> None:
        import mcp_servers.usda_fooddata.server as srv

        search_resp = MagicMock()
        search_resp.status_code = 200
        search_resp.raise_for_status = MagicMock()
        search_resp.json = MagicMock(return_value={"foods": []})

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__  = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=search_resp)

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await srv.get_nutrients_per_100g("unobtainium")

        assert result is None


# ---------------------------------------------------------------------------
# get_portion_grams — offline table path
# ---------------------------------------------------------------------------

class TestGetPortionGramsOffline:

    async def test_offline_table_hit(self) -> None:
        from mcp_servers.usda_fooddata.server import get_portion_grams
        # banana is in portion_table.json with piece=118.0
        result = await get_portion_grams("banana", 1.0, "piece")
        assert result == pytest.approx(118.0)

    async def test_offline_table_half_cup_oatmeal(self) -> None:
        from mcp_servers.usda_fooddata.server import get_portion_grams
        result = await get_portion_grams("oatmeal", 0.5, "cup")
        assert result == pytest.approx(117.0)   # 0.5 * 234.0

    async def test_plural_unit_normalised(self) -> None:
        from mcp_servers.usda_fooddata.server import get_portion_grams
        # "cups" should normalise to "cup"
        result = await get_portion_grams("oatmeal", 1.0, "cups")
        assert result == pytest.approx(234.0)


class TestGetWithRetryFinalAttempt:
    """Covers server.py lines 129-131 — final attempt after _MAX_RETRIES 429s."""

    async def test_final_attempt_raises_on_429(self) -> None:
        from mcp_servers.usda_fooddata.server import _get_with_retry, _MAX_RETRIES
        import mcp_servers.usda_fooddata.server as srv
        import httpx

        rate_limited = MagicMock()
        rate_limited.status_code = 429

        final = MagicMock()
        final.status_code = 429
        final.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError(
                "429 Too Many Requests",
                request=MagicMock(),
                response=final,
            )
        )

        mock_client = MagicMock()
        mock_client.get = AsyncMock(
            side_effect=[rate_limited] * _MAX_RETRIES + [final]
        )

        with patch.object(srv.asyncio, "sleep", new=AsyncMock()):
            with pytest.raises(httpx.HTTPStatusError):
                await _get_with_retry(mock_client, "http://example.com", {})

    async def test_final_attempt_succeeds_returns_response(self) -> None:
        """Line 130: return response — final attempt succeeds after _MAX_RETRIES 429s."""
        from mcp_servers.usda_fooddata.server import _get_with_retry, _MAX_RETRIES
        import mcp_servers.usda_fooddata.server as srv

        rate_limited = MagicMock()
        rate_limited.status_code = 429

        success = MagicMock()
        success.status_code = 200
        success.raise_for_status = MagicMock()  # does not raise

        mock_client = MagicMock()
        # All retries hit 429, but the FINAL (extra) call succeeds
        mock_client.get = AsyncMock(
            side_effect=[rate_limited] * _MAX_RETRIES + [success]
        )

        with patch.object(srv.asyncio, "sleep", new=AsyncMock()):
            result = await _get_with_retry(mock_client, "http://example.com", {})

        assert result is success


class TestGetPortionGramsAPINoFoods:
    """Covers server.py line 263 — API returns empty foods list."""

    async def test_api_no_search_results_returns_none(self) -> None:
        import mcp_servers.usda_fooddata.server as srv

        search_resp = MagicMock()
        search_resp.status_code = 200
        search_resp.raise_for_status = MagicMock()
        search_resp.json = MagicMock(return_value={"foods": []})  # no results

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__  = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=search_resp)

        with patch("httpx.AsyncClient", return_value=mock_client):
            # "alien spice" is not in offline table, falls through to API
            result = await srv.get_portion_grams("alien spice", 1.0, "cup")

        assert result is None
