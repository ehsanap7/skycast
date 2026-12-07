"""Tests for the baseline forecasters."""

import pandas as pd
import pytest

from skycast.data.gold import GoldDataset
from skycast.errors import EvaluationError
from skycast.model.forecasters import (
    PersistenceForecaster,
    SeasonalAverageForecaster,
    baseline_factories,
    horizon_of,
    parse_target,
    season_day,
)


def test_parse_target_splits_variable_and_day() -> None:
    """Target names carry the variable and how many days ahead."""
    assert parse_target("temp_max_d3") == ("temp_max", 3)
    assert horizon_of(("temp_max_d1", "temp_min_d7")) == 7


@pytest.mark.parametrize("column", ["temp_max", "temp_max_d0", "temp_max_dx"])
def test_parse_target_rejects_other_columns(column: str) -> None:
    """Columns that are not targets are refused."""
    with pytest.raises(EvaluationError, match="Not a forecast target"):
        parse_target(column)


def test_persistence_repeats_today(gold: GoldDataset) -> None:
    """Every horizon predicts today's value."""
    forecaster = PersistenceForecaster()
    forecaster.fit(gold.frame, gold.target_columns)

    predicted = forecaster.predict(gold.frame.head(3))

    assert list(predicted.columns) == list(gold.target_columns)
    assert predicted["temp_max_d3"].tolist() == gold.frame["temp_max"].head(3).tolist()
    assert predicted["temp_min_d1"].tolist() == gold.frame["temp_min"].head(3).tolist()


def test_seasonal_predicts_the_normal_of_the_target_day() -> None:
    """The prediction is the training average for the day the target refers to (Mar 3 = 62)."""
    dates = pd.date_range("2018-01-01", "2019-12-31", freq="D")
    train = pd.DataFrame({"date": dates, "temp_max": dates.day_of_year.astype(float)})
    forecaster = SeasonalAverageForecaster(window_days=0)
    forecaster.fit(train, ("temp_max_d2",))

    rows = pd.DataFrame({"date": pd.to_datetime(["2020-03-01"])})

    assert forecaster.predict(rows)["temp_max_d2"].iloc[0] == 62.0


def test_seasonal_smoothing_wraps_around_new_year() -> None:
    """Dec 31 is averaged with early January, not only with December."""
    dates = pd.date_range("2018-01-01", "2018-12-31", freq="D")
    values = [100.0 if day.month == 1 else 0.0 for day in dates]
    train = pd.DataFrame({"date": dates, "temp_max": values})
    forecaster = SeasonalAverageForecaster(window_days=1)
    forecaster.fit(train, ("temp_max_d1",))

    rows = pd.DataFrame({"date": pd.to_datetime(["2018-12-30"])})

    assert forecaster.predict(rows)["temp_max_d1"].iloc[0] > 0


def test_seasonal_uses_training_rows_only() -> None:
    """Values outside the training rows never change the normal."""
    dates = pd.date_range("2018-01-01", "2018-12-31", freq="D")
    train = pd.DataFrame({"date": dates, "temp_max": 1.0})
    forecaster = SeasonalAverageForecaster(window_days=7)
    forecaster.fit(train, ("temp_max_d1",))

    later = pd.DataFrame({"date": pd.to_datetime(["2019-06-01"]), "temp_max": [99.0]})

    assert forecaster.predict(later)["temp_max_d1"].iloc[0] == 1.0


def test_season_day_lines_up_leap_and_normal_years() -> None:
    """Mar 1 is the same season day in every year, and Feb 29 shares Feb 28."""
    dates = pd.Series(pd.to_datetime(["2019-03-01", "2020-03-01", "2020-02-29", "2020-12-31"]))

    assert season_day(dates).tolist() == [60, 60, 59, 365]


def test_seasonal_needs_every_day_of_year() -> None:
    """Too little training history is reported instead of guessed."""
    dates = pd.date_range("2018-01-01", "2018-01-31", freq="D")
    train = pd.DataFrame({"date": dates, "temp_max": 1.0})

    with pytest.raises(EvaluationError, match="every day of year"):
        SeasonalAverageForecaster(window_days=7).fit(train, ("temp_max_d1",))


def test_baseline_factories_build_fresh_forecasters() -> None:
    """Each call gives a new forecaster, so folds never share learned state."""
    factories = baseline_factories(seasonal_window_days=7)

    assert set(factories) == {"persistence", "seasonal"}
    assert factories["seasonal"]() is not factories["seasonal"]()
