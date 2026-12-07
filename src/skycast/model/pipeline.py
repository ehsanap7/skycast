"""Model jobs that read gold from the configured store."""

from skycast.config import EvaluationSettings, Settings
from skycast.data.gold_reader import read_gold
from skycast.data.storage import build_store
from skycast.model.evaluation import BacktestReport, run_backtest
from skycast.model.forecasters import baseline_factories, horizon_of
from skycast.model.splits import backtest_folds


def backtest_baselines(settings: Settings, evaluation: EvaluationSettings) -> list[BacktestReport]:
    """Score every baseline on the backtest folds; the test period is not touched."""
    gold = read_gold(build_store(settings.storage), settings.active_city.slug).dataset
    folds = backtest_folds(evaluation, horizon_of(gold.target_columns))
    factories = baseline_factories(evaluation.seasonal_window_days)
    return [run_backtest(name, make, gold, folds) for name, make in factories.items()]
