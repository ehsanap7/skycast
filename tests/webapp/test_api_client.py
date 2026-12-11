"""Tests for the web app's API client."""

from datetime import date
from typing import Any

import httpx
import pytest

from skycast.errors import ServiceError
from skycast.webapp import client

BODY = {
    "city": "sample",
    "target": "temp_max_d1",
    "target_date": "2026-11-29",
    "value": 5.25,
    "feature_date": "2026-11-28",
    "model_version": "v1",
    "predicted_at": "2026-11-29T08:30:00Z",
}


def _answer(monkeypatch: pytest.MonkeyPatch, status: int, body: Any) -> list[str]:
    """Make httpx.get answer with a fixed response and record the URLs asked for."""
    urls: list[str] = []

    def fake_get(url: str, **_kwargs: Any) -> httpx.Response:
        urls.append(url)
        return httpx.Response(status, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(client.httpx, "get", fake_get)
    return urls


def test_forecast_is_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A good answer becomes a typed view."""
    urls = _answer(monkeypatch, 200, BODY)

    view = client.fetch_forecast("http://api", "sample")

    assert urls == ["http://api/forecast/sample"]
    assert view.value == 5.25
    assert view.target_date == date(2026, 11, 29)
    assert view.model_version == "v1"


def test_api_message_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 503 shows the API's own explanation."""
    _answer(monkeypatch, 503, {"detail": "Forecast is not available yet"})

    with pytest.raises(ServiceError, match="not available yet"):
        client.fetch_forecast("http://api", "sample")


def test_unexpected_body_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """A body without the expected fields is a service error."""
    _answer(monkeypatch, 200, {"city": "sample"})

    with pytest.raises(ServiceError, match="unexpected forecast"):
        client.fetch_forecast("http://api", "sample")


def test_unreachable_api_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """A connection failure names the API address."""

    def refuse(url: str, **_kwargs: Any) -> httpx.Response:
        raise httpx.ConnectError("refused", request=httpx.Request("GET", url))

    monkeypatch.setattr(client.httpx, "get", refuse)

    with pytest.raises(ServiceError, match="Cannot reach the forecast API at http://api"):
        client.fetch_forecast("http://api", "sample")


def test_api_url_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The address is configurable and a trailing slash is dropped."""
    monkeypatch.setenv(client.API_URL_ENV, "http://skycast-api:8000/")

    assert client.api_url() == "http://skycast-api:8000"


@pytest.mark.parametrize(
    ("target", "text"),
    [
        ("temp_max_d1", "High, 1 day ahead"),
        ("temp_min_d3", "Low, 3 days ahead"),
        ("humidity", "humidity"),
    ],
)
def test_targets_are_described_in_words(target: str, text: str) -> None:
    """Target names become readable labels."""
    assert client.describe_target(target) == text
