"""Read gold for models and check it against its contract."""

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from skycast.data.contracts import (
    CITY_COLUMN,
    DATE_COLUMN,
    GOLD_CONTRACT_VERSION,
    GOLD_DATA_FILE,
    GOLD_METADATA_FILE,
)
from skycast.data.gold import GoldDataset
from skycast.data.parquet import read_parquet_bytes
from skycast.data.storage import DatasetStore, Layer, dataset_key
from skycast.errors import ContractError

logger = logging.getLogger(__name__)

REQUIRED_METADATA: tuple[str, ...] = (
    "contract_version",
    "city",
    "rows",
    "feature_columns",
    "target_columns",
)


@dataclass(frozen=True, slots=True)
class StoredGold:
    """Gold rows plus the metadata that describes how they were made."""

    dataset: GoldDataset
    metadata: Mapping[str, Any]
    data_sha256: str


def _parse_metadata(content: bytes, key: str) -> dict[str, Any]:
    """Turn metadata bytes into a dict that has every required field."""
    try:
        metadata = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ContractError(f"Gold metadata {key} is not valid JSON: {err}") from err
    if not isinstance(metadata, dict):
        raise ContractError(f"Gold metadata {key} must be a JSON object")
    missing = [name for name in REQUIRED_METADATA if name not in metadata]
    if missing:
        raise ContractError(f"Gold metadata {key} is missing: {', '.join(missing)}")
    return metadata


def _major(version: str) -> int:
    """Read the major number of a version like 1.2.3."""
    try:
        return int(version.split(".")[0])
    except (AttributeError, ValueError) as err:
        raise ContractError(f"Invalid gold contract version: {version!r}") from err


def _check_version(found: str) -> None:
    """Accept only the major contract version this code understands."""
    if _major(found) != _major(GOLD_CONTRACT_VERSION):
        raise ContractError(f"Gold contract {found} is not compatible with {GOLD_CONTRACT_VERSION}")


def _check_city(found: str, city_slug: str) -> None:
    """Make sure the metadata belongs to the requested city."""
    if found != city_slug:
        raise ContractError(f"Gold metadata is for {found!r}, expected {city_slug!r}")


def _check_columns(frame: pd.DataFrame, features: list[str], targets: list[str]) -> None:
    """Require exactly the key, feature, and target columns the metadata lists."""
    expected = {CITY_COLUMN, DATE_COLUMN, *features, *targets}
    actual = set(frame.columns)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ContractError(f"Gold columns differ: missing {missing}, unexpected {unexpected}")


def _check_rows(frame: pd.DataFrame, expected: int) -> None:
    """Make sure data and metadata come from the same write."""
    if len(frame) != expected:
        raise ContractError(f"Gold has {len(frame)} rows, metadata says {expected}")


def _validate(frame: pd.DataFrame, metadata: dict[str, Any], city_slug: str) -> None:
    """Run every contract check on gold data and its metadata."""
    _check_version(metadata["contract_version"])
    _check_city(metadata["city"], city_slug)
    _check_columns(frame, metadata["feature_columns"], metadata["target_columns"])
    _check_rows(frame, metadata["rows"])


def read_gold(store: DatasetStore, city_slug: str) -> StoredGold:
    """Load gold for a city, raising ContractError if it breaks the contract."""
    metadata_key = dataset_key(Layer.GOLD, city_slug, GOLD_METADATA_FILE)
    data_key = dataset_key(Layer.GOLD, city_slug, GOLD_DATA_FILE)
    metadata = _parse_metadata(store.read_bytes(metadata_key), metadata_key)
    content = store.read_bytes(data_key)
    frame = read_parquet_bytes(content, data_key)
    _validate(frame, metadata, city_slug)
    logger.info("Read %d gold rows for %s", len(frame), city_slug)
    dataset = GoldDataset(
        frame=frame,
        feature_columns=tuple(metadata["feature_columns"]),
        target_columns=tuple(metadata["target_columns"]),
    )
    digest = hashlib.sha256(content).hexdigest()
    return StoredGold(dataset=dataset, metadata=metadata, data_sha256=digest)
