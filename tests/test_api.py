from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@patch("app.main.get_provider")
def test_route_forced_category_uses_correct_provider(mock_get_provider):
    mock_provider = AsyncMock()
    mock_provider.generate.return_value = "42"
    mock_provider.model = "test-model"
    mock_get_provider.return_value = mock_provider

    resp = client.post(
        "/route",
        json={"query": "What is 6 * 7?", "force_category": "reasoning"},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["response"] == "42"
    assert body["routing"]["category"] == "reasoning"
    assert body["routing"]["classification_method"] == "forced"
    mock_get_provider.assert_called_once_with("groq", model="llama-3.3-70b-versatile")


def test_route_unknown_forced_category_returns_400():
    resp = client.post("/route", json={"query": "hi", "force_category": "astrology"})
    assert resp.status_code == 400


@patch("app.main.get_provider")
def test_route_provider_failure_returns_502(mock_get_provider):
    from app.providers.base import ProviderError

    mock_provider = AsyncMock()
    mock_provider.generate.side_effect = ProviderError("no key")
    mock_get_provider.return_value = mock_provider

    resp = client.post(
        "/route",
        json={"query": "Write a function to sort a list", "force_category": "coding"},
    )
    assert resp.status_code == 502
