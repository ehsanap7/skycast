"""Tests for the real-time forecast API."""

from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from skycast import cli
from skycast.api.app import create_app
from skycast.config import load_settings
from skycast.data.storage import LocalStore

RegisterModel = Callable[..., None]
WriteLatest = Callable[..., None]


@pytest.fixture
def city() -> str:
    """Return the first configured city."""
    return load_settings().cities[0].slug


def _client(store: LocalStore) -> TestClient:
    """Build a test client around a store."""
    return TestClient(create_app(load_settings(), store))


def test_health_answers_ok(tmp_path: Path) -> None:
    """The health check works without a model."""
    response = _client(LocalStore(tmp_path)).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_forecast_returns_value_and_lineage(
    tmp_path: Path,
    city: str,
    register_sample_model: RegisterModel,
    write_sample_latest: WriteLatest,
) -> None:
    """A configured city gets the model's forecast and what produced it."""
    store = LocalStore(tmp_path)
    register_sample_model(store, city)
    write_sample_latest(store, city, a=1.0, b=2.0)

    response = _client(store).get(f"/forecast/{city}")

    body = response.json()
    assert response.status_code == 200
    assert body["value"] == pytest.approx(5.0)
    assert body["target"] == "temp_max_d1"
    assert body["target_date"] == "2026-11-29"
    assert body["feature_date"] == "2026-11-28"
    assert body["model_version"] == "v1"
    assert "features" not in body


def test_unknown_city_is_not_found(tmp_path: Path) -> None:
    """Only configured cities can be forecast."""
    response = _client(LocalStore(tmp_path)).get("/forecast/atlantis")

    assert response.status_code == 404


def test_missing_model_is_unavailable(tmp_path: Path, city: str) -> None:
    """Without a registered model the API answers 503, not 500."""
    response = _client(LocalStore(tmp_path)).get(f"/forecast/{city}")

    assert response.status_code == 503
    assert response.json() == {"detail": "Forecast is not available yet"}


def test_serve_command_runs_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    """The serve command hands the app to uvicorn with the chosen address."""
    calls: list[dict[str, object]] = []
    uvicorn = cli._load_optional_module("uvicorn")
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(cli, "build_store", lambda _storage: None)

    exit_code = cli.main(["serve", "--port", "9000"])

    assert exit_code == 0
    assert calls == [{"host": "127.0.0.1", "port": 9000}]


def test_missing_extra_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing optional package names the extra to install."""

    def missing(name: str) -> None:
        raise ModuleNotFoundError(f"No module named {name!r}", name="fastapi.routing")

    monkeypatch.setattr(cli.importlib, "import_module", missing)

    with pytest.raises(cli.ConfigError, match="uv sync --extra serving"):
        cli._load_optional_module("skycast.api.app")
