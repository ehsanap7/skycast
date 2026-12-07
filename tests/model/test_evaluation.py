"""Tests for metrics and backtests."""

import pandas as pd
import pytest

from skycast.cli import main
from skycast.config import EvaluationSettings
from skycast.data.gold import GoldDataset
from skycast.data.gold_reader import StoredGold
from skycast.model import pipeline
from skycast.model.evaluation import comparison_table, run_backtest
from skycast.model.forecasters import PersistenceForecaster, SeasonalAverageForecaster
from skycast.model.metrics import overall_mae, score_targets
from skycast.model.splits import backtest_folds


def test_score_targets_gives_mae_and_rmse() -> None:
    """Errors of 1 and 3 give MAE 2 and RMSE sqrt(5)."""
    truth = pd.DataFrame({"temp_max_d1": [0.0, 0.0]})
    predicted = pd.DataFrame({"temp_max_d1": [1.0, -3.0]})

    scores = score_targets(truth, predicted)

    assert scores.loc["temp_max_d1", "mae"] == 2.0
    assert scores.loc["temp_max_d1", "rmse"] == pytest.approx(5**0.5)
    assert overall_mae(scores) == 2.0


def test_backtest_scores_every_fold_and_target(
    gold: GoldDataset, evaluation: EvaluationSettings
) -> None:
    """The report holds one row per fold and target."""
    folds = backtest_folds(evaluation, 3)

    report = run_backtest("persistence", PersistenceForecaster, gold, folds)

    assert len(report.fold_scores) == len(folds) * len(gold.target_columns)
    assert list(report.by_fold().index) == ["2018", "2019"]
    assert list(report.by_target().index) == list(gold.target_columns)


def test_each_fold_gets_a_fresh_forecaster(
    gold: GoldDataset, evaluation: EvaluationSettings
) -> None:
    """Folds never reuse a forecaster trained on another fold."""
    built: list[PersistenceForecaster] = []

    def make() -> PersistenceForecaster:
        built.append(PersistenceForecaster())
        return built[-1]

    run_backtest("persistence", make, gold, backtest_folds(evaluation, 3))

    assert len(built) == 2


def test_seasonal_beats_persistence_on_a_pure_cycle(
    gold: GoldDataset, evaluation: EvaluationSettings
) -> None:
    """On data that is mostly season, the seasonal baseline wins further ahead."""
    folds = backtest_folds(evaluation, 3)
    persistence = run_backtest("persistence", PersistenceForecaster, gold, folds)
    seasonal = run_backtest("seasonal", lambda: SeasonalAverageForecaster(7), gold, folds)

    table = comparison_table([persistence, seasonal])

    assert seasonal.overall_mae() < persistence.overall_mae()
    assert list(table.columns.get_level_values(0).unique()) == ["persistence", "seasonal"]


def test_baselines_command_prints_scores(
    gold: GoldDataset,
    evaluation: EvaluationSettings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command shows each baseline and the one to beat."""
    stored = StoredGold(dataset=gold, metadata={})
    monkeypatch.setattr(pipeline, "read_gold", lambda _store, _city: stored)
    monkeypatch.setattr(pipeline, "build_store", lambda _storage: None)
    monkeypatch.setattr("skycast.cli.load_evaluation_settings", lambda _dir: evaluation)

    exit_code = main(["model", "baselines"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Backtest folds: 2018, 2019" in output
    assert "temp_min_d3" in output
    assert "Baseline to beat: seasonal" in output
