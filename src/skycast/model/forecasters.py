"""Interchangeable forecasters, starting with the baselines every model must beat."""

import re
from collections.abc import Callable
from typing import Protocol

import numpy as np
import pandas as pd

from skycast.data.contracts import DATE_COLUMN
from skycast.errors import EvaluationError

TARGET_PATTERN = re.compile(r"(?P<variable>.+)_d(?P<day>[1-9][0-9]*)")
DAYS_IN_YEAR = 365
FEB_28 = 59

type ForecasterFactory = Callable[[], Forecaster]


class Forecaster(Protocol):
    """Learns from training rows and predicts every target column."""

    def fit(self, train: pd.DataFrame, target_columns: tuple[str, ...]) -> None:
        """Learn from training rows."""
        ...

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Predict the target columns for each row."""
        ...


def parse_target(column: str) -> tuple[str, int]:
    """Split a target like temp_max_d3 into its variable and days ahead."""
    match = TARGET_PATTERN.fullmatch(column)
    if match is None:
        raise EvaluationError(f"Not a forecast target column: {column!r}")
    return match["variable"], int(match["day"])


def horizon_of(target_columns: tuple[str, ...]) -> int:
    """Find how many days ahead the furthest target looks."""
    return max(parse_target(column)[1] for column in target_columns)


class PersistenceForecaster:
    """Predicts that every future day looks like today."""

    def __init__(self) -> None:
        """Start without targets."""
        self._targets: tuple[str, ...] = ()

    def fit(self, train: pd.DataFrame, target_columns: tuple[str, ...]) -> None:
        """Remember which targets to predict; nothing is learned."""
        self._targets = target_columns

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Copy today's value into every horizon."""
        return pd.DataFrame(
            {target: frame[parse_target(target)[0]] for target in self._targets},
            index=frame.index,
        )


def season_day(dates: pd.Series) -> pd.Series:
    """Number each date 1 to 365, with Feb 29 sharing Feb 28's day."""
    day = dates.dt.day_of_year
    shift = (dates.dt.is_leap_year & (day > FEB_28)).astype(int)
    return day - shift


def _circular_smooth(by_day: pd.Series, window: int) -> pd.Series:
    """Average each day of year with its neighbours, wrapping from Dec 31 to Jan 1."""
    values = by_day.reindex(range(1, DAYS_IN_YEAR + 1)).to_numpy()
    padded = np.concatenate([values[-window:], values, values[:window]]) if window else values
    smoothed = pd.Series(padded).rolling(2 * window + 1, center=True, min_periods=1).mean()
    result = smoothed.iloc[window : window + DAYS_IN_YEAR].to_numpy()
    return pd.Series(result, index=range(1, DAYS_IN_YEAR + 1))


class SeasonalAverageForecaster:
    """Predicts the usual value for the target's day of year, learned from training rows."""

    def __init__(self, window_days: int) -> None:
        """Set how many days on each side are averaged."""
        self._window = window_days
        self._targets: tuple[str, ...] = ()
        self._normals: dict[str, pd.Series] = {}

    def _normal(self, train: pd.DataFrame, variable: str) -> pd.Series:
        """Build the smoothed day-of-year average of one variable."""
        by_day = train.groupby(season_day(train[DATE_COLUMN]))[variable].mean()
        normal = _circular_smooth(by_day, self._window)
        if normal.isna().any():
            raise EvaluationError(f"Training rows do not cover every day of year for {variable}")
        return normal

    def fit(self, train: pd.DataFrame, target_columns: tuple[str, ...]) -> None:
        """Learn the seasonal normal of each target variable."""
        self._targets = target_columns
        variables = {parse_target(target)[0] for target in target_columns}
        self._normals = {variable: self._normal(train, variable) for variable in variables}

    def _predict_one(self, frame: pd.DataFrame, target: str) -> pd.Series:
        """Look up the normal for the day a target refers to."""
        variable, day = parse_target(target)
        target_day = season_day(frame[DATE_COLUMN] + pd.Timedelta(days=day))
        return target_day.map(self._normals[variable])

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Predict the seasonal normal for every target."""
        return pd.DataFrame(
            {target: self._predict_one(frame, target) for target in self._targets},
            index=frame.index,
        )


def baseline_factories(seasonal_window_days: int) -> dict[str, ForecasterFactory]:
    """Name the baselines and how to build a fresh one for each fold."""
    return {
        "persistence": PersistenceForecaster,
        "seasonal": lambda: SeasonalAverageForecaster(seasonal_window_days),
    }
