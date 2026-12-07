"""Train a first model for one target and compare it with persistence."""

import logging
import re
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from skycast.config import ModelSettings
from skycast.data.contracts import DATE_COLUMN
from skycast.data.gold import GoldDataset
from skycast.errors import ConfigError

logger = logging.getLogger(__name__)

TARGET_PATTERN = re.compile(r"(?P<variable>.+)_d(?P<days>[1-9][0-9]*)")


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """A trained model and how it scored against persistence on the test rows."""

    model: LinearRegression
    model_mae: float
    persistence_mae: float
    train_rows: int
    test_rows: int

    @property
    def beats_persistence(self) -> bool:
        """Tell whether the model has a lower error than persistence."""
        return self.model_mae < self.persistence_mae


def parse_target(target: str) -> tuple[str, int]:
    """Split a target like temp_max_d1 into its variable and days ahead."""
    match = TARGET_PATTERN.fullmatch(target)
    if match is None:
        raise ConfigError(f"Not a forecast target: {target!r}")
    return match["variable"], int(match["days"])


def time_split(
    frame: pd.DataFrame, test_start: date, purge_days: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on rows whose target is known before the test period, test on the rest."""
    train_end = pd.Timestamp(test_start - timedelta(days=purge_days))
    train = frame.loc[frame[DATE_COLUMN] < train_end]
    test = frame.loc[frame[DATE_COLUMN] >= pd.Timestamp(test_start)]
    if train.empty or test.empty:
        raise ConfigError(f"test_start {test_start} leaves no training or no test rows")
    return train, test


def fit_model(train: pd.DataFrame, features: list[str], target: str) -> LinearRegression:
    """Fit a linear model on the training rows."""
    return LinearRegression().fit(train[features], train[target])


def _check_target(gold: GoldDataset, target: str) -> None:
    """Make sure the configured target exists in gold."""
    if target not in gold.target_columns:
        raise ConfigError(f"Target {target!r} is not a gold target column")


def train_and_evaluate(gold: GoldDataset, settings: ModelSettings) -> TrainingResult:
    """Train on earlier rows and score the model and persistence on the test rows."""
    _check_target(gold, settings.target)
    variable, days_ahead = parse_target(settings.target)
    train, test = time_split(gold.frame, settings.test_start, days_ahead)
    features = list(gold.feature_columns)
    model = fit_model(train, features, settings.target)
    truth = test[settings.target]
    result = TrainingResult(
        model=model,
        model_mae=float(mean_absolute_error(truth, model.predict(test[features]))),
        persistence_mae=float(mean_absolute_error(truth, test[variable])),
        train_rows=len(train),
        test_rows=len(test),
    )
    logger.info("Model MAE %.3f, persistence MAE %.3f", result.model_mae, result.persistence_mae)
    return result
