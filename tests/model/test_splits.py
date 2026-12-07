"""Tests for time-based folds."""

from datetime import date, timedelta

import pytest

from skycast.config import EvaluationSettings
from skycast.data.gold import GoldDataset
from skycast.errors import EvaluationError
from skycast.model.splits import Fold, backtest_folds, holdout_fold, split

PURGE = 3


def test_backtest_has_one_fold_per_year(evaluation: EvaluationSettings) -> None:
    """Each backtest year is scored once, from Jan 1."""
    folds = backtest_folds(evaluation, PURGE)

    assert [fold.label for fold in folds] == ["2018", "2019"]
    assert folds[0].score_start == date(2018, 1, 1)
    assert folds[0].score_end == date(2018, 12, 31)


def test_last_backtest_year_stops_before_test_labels(evaluation: EvaluationSettings) -> None:
    """Scored rows in the last year never have targets inside the test period."""
    last = backtest_folds(evaluation, PURGE)[-1]

    assert last.score_end + timedelta(days=PURGE) < evaluation.test_start


def test_training_labels_end_before_scored_period(
    gold: GoldDataset, evaluation: EvaluationSettings
) -> None:
    """The last training row's furthest target falls before the scored period."""
    for fold in (*backtest_folds(evaluation, PURGE), holdout_fold(evaluation, PURGE)):
        train, scored = split(gold.frame, fold)
        last_label_day = train["date"].max() + timedelta(days=PURGE)

        assert last_label_day.date() < fold.score_start
        assert scored["date"].min().date() == fold.score_start


def test_windows_expand_year_by_year(gold: GoldDataset, evaluation: EvaluationSettings) -> None:
    """Later folds train on everything earlier folds trained on, and more."""
    first, second = (split(gold.frame, fold)[0] for fold in backtest_folds(evaluation, PURGE))

    assert first["date"].min() == second["date"].min()
    assert len(second) > len(first)


def test_holdout_fold_scores_the_test_period(evaluation: EvaluationSettings) -> None:
    """The final fold covers exactly the configured test dates."""
    fold = holdout_fold(evaluation, PURGE)

    assert (fold.score_start, fold.score_end) == (evaluation.test_start, evaluation.test_end)
    assert fold.train_end == date(2019, 12, 29)


def test_fold_without_data_is_rejected(gold: GoldDataset) -> None:
    """A fold outside the data cannot be scored."""
    fold = Fold("2030", date(2029, 12, 29), date(2030, 1, 1), date(2030, 12, 31))

    with pytest.raises(EvaluationError, match="2030"):
        split(gold.frame, fold)
