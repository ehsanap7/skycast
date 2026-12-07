"""Model jobs that read gold from the configured store."""

from skycast.config import ModelSettings, Settings
from skycast.data.gold_reader import read_gold
from skycast.data.storage import build_store
from skycast.model.training import TrainingResult, train_and_evaluate


def train_from_store(settings: Settings, model_settings: ModelSettings) -> TrainingResult:
    """Read gold for the active city, then train and evaluate the model."""
    gold = read_gold(build_store(settings.storage), settings.active_city.slug)
    return train_and_evaluate(gold.dataset, model_settings)
