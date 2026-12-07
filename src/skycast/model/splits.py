"""Time-based folds that keep every training label before the scored period."""

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from skycast.config import EvaluationSettings
from skycast.data.contracts import DATE_COLUMN
from skycast.errors import EvaluationError


@dataclass(frozen=True, slots=True)
class Fold:
    """Train on rows before a cutoff, then score a later period."""

    label: str
    train_end: date
    score_start: date
    score_end: date


def _fold(label: str, score_start: date, score_end: date, purge_days: int) -> Fold:
    """Build a fold whose training rows have targets only before the scored period."""
    train_end = score_start - timedelta(days=purge_days)
    return Fold(label, train_end, score_start, score_end)


def backtest_folds(settings: EvaluationSettings, purge_days: int) -> tuple[Fold, ...]:
    """Build one expanding-window fold per backtest year."""
    last_safe_day = settings.test_start - timedelta(days=purge_days + 1)
    return tuple(
        _fold(str(year), date(year, 1, 1), min(date(year, 12, 31), last_safe_day), purge_days)
        for year in settings.backtest_years
    )


def holdout_fold(settings: EvaluationSettings, purge_days: int) -> Fold:
    """Build the final fold that scores the held-out test period."""
    return _fold("test", settings.test_start, settings.test_end, purge_days)


def split(frame: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cut gold rows into training and scored rows for a fold."""
    dates = frame[DATE_COLUMN]
    train = frame.loc[dates < pd.Timestamp(fold.train_end)]
    in_period = dates.between(pd.Timestamp(fold.score_start), pd.Timestamp(fold.score_end))
    scored = frame.loc[in_period]
    if train.empty or scored.empty:
        raise EvaluationError(f"Fold {fold.label} has no training or no scored rows")
    return train, scored
