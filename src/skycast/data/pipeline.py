"""Run the data layers from bronze to gold."""

from dataclasses import dataclass
from datetime import date

from skycast.config import Settings
from skycast.data.batch_reader import load_batches
from skycast.data.bronze import load_bronze
from skycast.data.contracts import DATE_COLUMN, GOLD_DATA_FILE
from skycast.data.gold import build_gold, write_gold
from skycast.data.latest import build_latest, write_latest
from skycast.data.silver import build_silver, read_silver, write_silver
from skycast.data.storage import Layer, build_store, dataset_key


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    """What a pipeline run produced."""

    bronze_rows: int
    silver_rows: int
    gold_rows: int
    gold_key: str
    latest_date: date


def run_data_pipeline(settings: Settings) -> PipelineSummary:
    """Build silver and gold for the active city."""
    store = build_store(settings.storage)
    city = settings.active_city
    bronze = load_bronze(store, city)
    silver = build_silver(bronze, city, load_batches(store, city))
    write_silver(store, city, silver)
    stored_silver = read_silver(store, city)
    gold = build_gold(stored_silver, city, settings.gold, settings.horizon_days)
    write_gold(store, city, gold, settings.gold, settings.horizon_days)
    latest = build_latest(stored_silver, city, settings.gold)
    write_latest(store, city, latest)
    return PipelineSummary(
        bronze_rows=silver.report.source_rows,
        silver_rows=len(silver.frame),
        gold_rows=len(gold.frame),
        gold_key=dataset_key(Layer.GOLD, city.slug, GOLD_DATA_FILE),
        latest_date=latest[DATE_COLUMN].iloc[0].date(),
    )
