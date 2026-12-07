"""Shared fixtures for model tests."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from skycast.config import EvaluationSettings
from skycast.data.gold import GoldDataset

HORIZON = 3
VARIABLES = ("temp_max", "temp_min")


def make_gold(start: str = "2016-01-01", end: str = "2020-12-31") -> GoldDataset:
    """Build daily gold rows with a seasonal cycle and future targets."""
    dates = pd.date_range(start, end, freq="D")
    season = 10 * np.sin(2 * np.pi * (dates.day_of_year - 100) / 365.25)
    frame = pd.DataFrame({"city": "sample", "date": dates})
    frame["temp_max"] = season + 5 + np.arange(len(dates)) % 3
    frame["temp_min"] = season - 5
    targets = {
        f"{variable}_d{day}": frame[variable].shift(-day)
        for variable in VARIABLES
        for day in range(1, HORIZON + 1)
    }
    frame = pd.concat([frame, pd.DataFrame(targets)], axis=1).dropna().reset_index(drop=True)
    return GoldDataset(frame, VARIABLES, tuple(targets))


@pytest.fixture
def gold() -> GoldDataset:
    """Provide five years of synthetic gold."""
    return make_gold()


@pytest.fixture
def evaluation() -> EvaluationSettings:
    """Provide a backtest over 2018 and 2019 with a 2020 test period."""
    return EvaluationSettings(
        backtest_years=(2018, 2019),
        test_start=date(2020, 1, 1),
        test_end=date(2020, 12, 31),
        seasonal_window_days=7,
    )
