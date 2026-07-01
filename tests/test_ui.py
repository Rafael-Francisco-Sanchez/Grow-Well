"""
tests/test_ui.py — Unit tests for the Web UI serving route.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from main import app


def test_get_ui_serves_html() -> None:
    """Test that GET / returns the index.html page."""
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "GrowWell" in response.text
    assert "Log Child's Meal" in response.text


def test_get_ui_not_found(tmp_path, monkeypatch) -> None:
    """Test the error case where static/index.html does not exist."""
    import main
    import pathlib

    # Temporarily point the static path to a non-existent file
    fake_path = tmp_path / "does_not_exist.html"
    
    # We patch the pathlib.Path in main.py to mock the existence check
    def mock_exists(self):
        return False
        
    monkeypatch.setattr(pathlib.Path, "exists", mock_exists)

    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 404
    assert response.json() == {"detail": "UI index.html not found."}
