"""Save trained models with a model card, and load the latest one back."""

import io
import json
import logging
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import joblib
import sklearn
from sklearn.linear_model import LinearRegression

from skycast.config import ModelSettings
from skycast.data.gold_reader import StoredGold
from skycast.data.storage import DatasetStore
from skycast.errors import StorageError
from skycast.model.training import TrainingResult

logger = logging.getLogger(__name__)

MODELS_FOLDER = "models"
MODEL_FILE = "model.joblib"
CARD_FILE = "model_card.json"
LATEST_FILE = "latest.json"
VERSION_FORMAT = "%Y%m%dT%H%M%SZ"
GOLD_LINEAGE_KEYS: tuple[str, ...] = (
    "contract_version",
    "start_date",
    "end_date",
    "source_sha256",
    "batches_sha256",
    "silver_sha256",
)


@dataclass(frozen=True, slots=True)
class RegisteredModel:
    """A model loaded from the registry together with its card."""

    model: LinearRegression
    card: Mapping[str, Any]


def city_prefix(city_slug: str) -> str:
    """Return the registry folder for a city."""
    return f"{MODELS_FOLDER}/city={city_slug}"


def new_version(trained_at: datetime) -> str:
    """Name a model version after its UTC training time."""
    return trained_at.strftime(VERSION_FORMAT)


def git_commit() -> str:
    """Return the current git commit, or 'unknown' outside a git checkout."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except OSError, subprocess.CalledProcessError:
        return "unknown"
    return completed.stdout.strip()


def _gold_lineage(gold: StoredGold) -> dict[str, Any]:
    """Pick the gold fields that identify the training data."""
    picked = {key: gold.metadata[key] for key in GOLD_LINEAGE_KEYS if key in gold.metadata}
    return {"data_sha256": gold.data_sha256, **picked}


def build_card(
    result: TrainingResult,
    settings: ModelSettings,
    gold: StoredGold,
    city_slug: str,
    trained_at: datetime,
) -> dict[str, Any]:
    """Describe what a model is, how it scored, and what produced it."""
    return {
        "version": new_version(trained_at),
        "city": city_slug,
        "trained_at": trained_at.isoformat(),
        "target": settings.target,
        "test_start": settings.test_start.isoformat(),
        "model_type": type(result.model).__name__,
        "sklearn_version": sklearn.__version__,
        "feature_columns": list(gold.dataset.feature_columns),
        "scores": {"model_mae": result.model_mae, "persistence_mae": result.persistence_mae},
        "rows": {"train": result.train_rows, "test": result.test_rows},
        "gold": _gold_lineage(gold),
        "git_commit": git_commit(),
    }


def _to_bytes(model: LinearRegression) -> bytes:
    """Serialize a model with joblib."""
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    return buffer.getvalue()


def _json_bytes(content: Mapping[str, Any]) -> bytes:
    """Encode a mapping as readable JSON."""
    return (json.dumps(content, indent=2) + "\n").encode()


def register_model(store: DatasetStore, result: TrainingResult, card: Mapping[str, Any]) -> str:
    """Save a model and its card, then point latest at it."""
    prefix = city_prefix(card["city"])
    version = card["version"]
    store.create_bytes(f"{prefix}/{version}/{MODEL_FILE}", _to_bytes(result.model))
    store.create_bytes(f"{prefix}/{version}/{CARD_FILE}", _json_bytes(card))
    store.write_bytes(f"{prefix}/{LATEST_FILE}", _json_bytes({"version": version}))
    logger.info("Registered model %s for %s", version, card["city"])
    return version


def _read_json(store: DatasetStore, key: str) -> dict[str, Any]:
    """Read a stored JSON object."""
    try:
        content = json.loads(store.read_bytes(key))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise StorageError(f"{key} is not valid JSON: {err}") from err
    if not isinstance(content, dict):
        raise StorageError(f"{key} must hold a JSON object")
    return content


def latest_version(store: DatasetStore, city_slug: str) -> str:
    """Return the version that latest points at."""
    key = f"{city_prefix(city_slug)}/{LATEST_FILE}"
    version = _read_json(store, key).get("version")
    if not isinstance(version, str):
        raise StorageError(f"{key} does not name a version")
    return version


def load_latest(store: DatasetStore, city_slug: str) -> RegisteredModel:
    """Load the latest registered model and its card from our own store."""
    folder = f"{city_prefix(city_slug)}/{latest_version(store, city_slug)}"
    card = _read_json(store, f"{folder}/{CARD_FILE}")
    model = joblib.load(io.BytesIO(store.read_bytes(f"{folder}/{MODEL_FILE}")))
    return RegisteredModel(model=model, card=card)
