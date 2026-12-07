"""Tests for reading gold against its contract."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from skycast.data.contracts import GOLD_CONTRACT_VERSION
from skycast.data.gold_reader import read_gold
from skycast.data.parquet import to_parquet_bytes
from skycast.data.storage import LocalStore
from skycast.errors import ContractError, StorageError

CITY = "sample"
FEATURES = ["temp_max", "temp_min"]
TARGETS = ["temp_max_d1", "temp_min_d1"]
DATA_KEY = f"gold/city={CITY}/training.parquet"
METADATA_KEY = f"gold/city={CITY}/metadata.json"


def _frame() -> pd.DataFrame:
    """Build three small gold rows."""
    return pd.DataFrame(
        {
            "city": CITY,
            "date": pd.date_range("2024-01-01", periods=3, freq="D"),
            "temp_max": [1.0, 2.0, 3.0],
            "temp_min": [-1.0, -2.0, -3.0],
            "temp_max_d1": [2.0, 3.0, 4.0],
            "temp_min_d1": [-2.0, -3.0, -4.0],
        }
    )


def _metadata(**changes: Any) -> dict[str, Any]:
    """Build metadata that matches the small frame, with optional changes."""
    metadata = {
        "contract_version": GOLD_CONTRACT_VERSION,
        "city": CITY,
        "rows": 3,
        "silver_sha256": "abc",
        "feature_columns": FEATURES,
        "target_columns": TARGETS,
    }
    return metadata | changes


def _store(tmp_path: Path, frame: pd.DataFrame, metadata: dict[str, Any]) -> LocalStore:
    """Write gold data and metadata to a local store."""
    store = LocalStore(tmp_path)
    store.write_bytes(DATA_KEY, to_parquet_bytes(frame))
    store.write_bytes(METADATA_KEY, json.dumps(metadata).encode())
    return store


def test_reads_gold_with_roles_and_metadata(tmp_path: Path) -> None:
    """Valid gold comes back with its column roles and lineage."""
    gold = read_gold(_store(tmp_path, _frame(), _metadata()), CITY)

    assert len(gold.dataset.frame) == 3
    assert gold.dataset.feature_columns == tuple(FEATURES)
    assert gold.dataset.target_columns == tuple(TARGETS)
    assert gold.metadata["silver_sha256"] == "abc"


def test_reports_the_hash_of_the_data_it_read(tmp_path: Path) -> None:
    """The returned hash fingerprints the exact gold bytes."""
    store = _store(tmp_path, _frame(), _metadata())

    expected = hashlib.sha256(store.read_bytes(DATA_KEY)).hexdigest()
    assert read_gold(store, CITY).data_sha256 == expected


def test_newer_minor_version_is_accepted(tmp_path: Path) -> None:
    """An additive contract change still reads."""
    major = GOLD_CONTRACT_VERSION.split(".")[0]
    store = _store(tmp_path, _frame(), _metadata(contract_version=f"{major}.9.0"))

    assert len(read_gold(store, CITY).dataset.frame) == 3


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"contract_version": "99.0.0"}, "not compatible"),
        ({"contract_version": "next"}, "Invalid gold contract version"),
        ({"city": "other"}, "expected 'sample'"),
        ({"rows": 4}, "metadata says 4"),
        ({"feature_columns": [*FEATURES, "pressure_mean"]}, "missing ['pressure_mean']"),
        ({"target_columns": ["temp_max_d1"]}, "unexpected ['temp_min_d1']"),
    ],
)
def test_contract_mismatch_is_rejected(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    """Each kind of mismatch stops the read with a clear message."""
    store = _store(tmp_path, _frame(), _metadata(**changes))

    with pytest.raises(ContractError) as caught:
        read_gold(store, CITY)

    assert message in str(caught.value)


def test_extra_data_column_is_rejected(tmp_path: Path) -> None:
    """A column the metadata does not list is not used silently."""
    frame = _frame().assign(stray=0.0)

    with pytest.raises(ContractError, match="unexpected"):
        read_gold(_store(tmp_path, frame, _metadata()), CITY)


def test_missing_metadata_field_is_rejected(tmp_path: Path) -> None:
    """Metadata without column roles cannot describe the data."""
    metadata = _metadata()
    del metadata["target_columns"]

    with pytest.raises(ContractError, match="missing: target_columns"):
        read_gold(_store(tmp_path, _frame(), metadata), CITY)


def test_invalid_metadata_json_is_rejected(tmp_path: Path) -> None:
    """A broken metadata file gives a contract error."""
    store = _store(tmp_path, _frame(), _metadata())
    store.write_bytes(METADATA_KEY, b"{not json")

    with pytest.raises(ContractError, match="not valid JSON"):
        read_gold(store, CITY)


def test_metadata_must_be_an_object(tmp_path: Path) -> None:
    """A JSON list is not metadata."""
    store = _store(tmp_path, _frame(), _metadata())
    store.write_bytes(METADATA_KEY, b"[]")

    with pytest.raises(ContractError, match="JSON object"):
        read_gold(store, CITY)


def test_missing_gold_is_a_storage_error(tmp_path: Path) -> None:
    """No gold at all is a storage problem, not a contract problem."""
    with pytest.raises(StorageError):
        read_gold(LocalStore(tmp_path), CITY)
