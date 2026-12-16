"""Compare stored forecasts with observed weather and decide whether to alert."""

import json
import logging
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

from skycast.config import City, GoldSettings, ModelSettings, MonitoringSettings, Settings
from skycast.data.daily import build_daily
from skycast.data.silver import read_silver
from skycast.data.storage import DatasetStore, build_store
from skycast.errors import StorageError
from skycast.model.training import parse_target
from skycast.prediction.forecast import forecasts_prefix

logger = logging.getLogger(__name__)

MONITORING_FOLDER = "monitoring"
REPORT_FILE = "report.json"
TARGET_DATE = "target_date"
FORECAST = "forecast"
OBSERVED = "observed"


@dataclass(frozen=True, slots=True)
class MonitoringReport:
    """How accurate recent forecasts were, and whether that needs action."""

    city: str
    target: str
    forecasts: int
    window_start: date | None
    window_end: date | None
    mae: float | None
    max_mae: float
    enough_data: bool
    alert: bool

    def to_record(self) -> dict[str, Any]:
        """Turn the report into JSON-ready values."""
        record = asdict(self)
        for name in ("window_start", "window_end"):
            record[name] = record[name].isoformat() if record[name] else None
        return record


def _forecast_row(store: DatasetStore, key: str) -> dict[str, Any]:
    """Read the target day and value of one stored forecast."""
    try:
        record = json.loads(store.read_bytes(key))
        return {TARGET_DATE: date.fromisoformat(record["target_date"]), FORECAST: record["value"]}
    except (UnicodeDecodeError, ValueError, KeyError, TypeError) as err:
        raise StorageError(f"Forecast {key} cannot be read: {err}") from err


def load_forecasts(store: DatasetStore, city_slug: str, target: str) -> pd.DataFrame:
    """Load every stored forecast for a city and target."""
    keys = store.list_keys(forecasts_prefix(city_slug, target))
    rows = [_forecast_row(store, key) for key in keys if key.endswith(".json")]
    return pd.DataFrame(rows, columns=[TARGET_DATE, FORECAST])


def observed_values(
    silver: pd.DataFrame, city: City, settings: GoldSettings, variable: str
) -> pd.Series:
    """Return the observed daily value of a variable, for complete days only."""
    daily = build_daily(silver, city.timezone, settings.max_fill_hours)[variable].dropna()
    return pd.Series(daily.to_numpy(), index=daily.index.date, name=OBSERVED)


def compare(forecasts: pd.DataFrame, observed: pd.Series) -> pd.DataFrame:
    """Pair each forecast with what was observed on its target day."""
    paired = forecasts.join(observed, on=TARGET_DATE, how="inner")
    return paired.sort_values(TARGET_DATE).reset_index(drop=True)


def _latest_window(paired: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Keep the pairs from the last window of days that have observations."""
    if paired.empty:
        return paired
    start = paired[TARGET_DATE].max() - timedelta(days=window_days - 1)
    return paired.loc[paired[TARGET_DATE] >= start]


def evaluate(
    paired: pd.DataFrame, city_slug: str, target: str, settings: MonitoringSettings
) -> MonitoringReport:
    """Score the latest window and alert only when there is enough data."""
    window = _latest_window(paired, settings.window_days)
    count = len(window)
    mae = float((window[FORECAST] - window[OBSERVED]).abs().mean()) if count else None
    enough = count >= settings.min_forecasts
    return MonitoringReport(
        city=city_slug,
        target=target,
        forecasts=count,
        window_start=window[TARGET_DATE].min() if count else None,
        window_end=window[TARGET_DATE].max() if count else None,
        mae=mae,
        max_mae=settings.max_mae,
        enough_data=enough,
        alert=enough and mae is not None and mae > settings.max_mae,
    )


def report_key(city_slug: str, target: str) -> str:
    """Return where the latest monitoring report is stored."""
    return f"{MONITORING_FOLDER}/city={city_slug}/{target}/{REPORT_FILE}"


def save_report(store: DatasetStore, report: MonitoringReport) -> str:
    """Store the report, replacing the previous one."""
    key = report_key(report.city, report.target)
    store.write_bytes(key, (json.dumps(report.to_record(), indent=2) + "\n").encode())
    return key


def _log(report: MonitoringReport) -> None:
    """Log the outcome, as a warning when it is an alert."""
    level = logging.WARNING if report.alert else logging.INFO
    prefix = "ALERT: " if report.alert else ""
    logger.log(
        level,
        "%s%s MAE %s over %d forecasts (limit %.2f)",
        prefix, report.target, report.mae, report.forecasts, report.max_mae,
    )  # fmt: skip


def run_monitoring(
    settings: Settings, model_settings: ModelSettings, monitoring: MonitoringSettings
) -> MonitoringReport:
    """Check the active city's recent forecasts and store the report."""
    store = build_store(settings.storage)
    city = settings.active_city
    variable, _ = parse_target(model_settings.target)
    forecasts = load_forecasts(store, city.slug, model_settings.target)
    observed = observed_values(read_silver(store, city), city, settings.gold, variable)
    report = evaluate(compare(forecasts, observed), city.slug, model_settings.target, monitoring)
    save_report(store, report)
    _log(report)
    return report
