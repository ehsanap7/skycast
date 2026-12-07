"""Model jobs that read gold from the configured store."""

from dataclasses import dataclass
from datetime import UTC, datetime

from skycast.config import ModelSettings, Settings
from skycast.data.gold_reader import read_gold
from skycast.data.storage import build_store
from skycast.model.registry import build_card, register_model
from skycast.model.training import TrainingResult, train_and_evaluate


@dataclass(frozen=True, slots=True)
class TrainingRun:
    """The training result and the registered version, if any."""

    result: TrainingResult
    version: str | None


def train_from_store(settings: Settings, model_settings: ModelSettings) -> TrainingRun:
    """Train on gold and register the model only if it beats persistence."""
    store = build_store(settings.storage)
    city_slug = settings.active_city.slug
    gold = read_gold(store, city_slug)
    result = train_and_evaluate(gold.dataset, model_settings)
    if not result.beats_persistence:
        return TrainingRun(result=result, version=None)
    card = build_card(result, model_settings, gold, city_slug, datetime.now(UTC))
    return TrainingRun(result=result, version=register_model(store, result, card))
