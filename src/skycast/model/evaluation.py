"""Score forecasters over time-based folds."""

import logging
from dataclasses import dataclass

import pandas as pd

from skycast.data.gold import GoldDataset
from skycast.model.forecasters import ForecasterFactory
from skycast.model.metrics import MAE, overall_mae, score_targets
from skycast.model.splits import Fold, split

logger = logging.getLogger(__name__)

FOLD_LEVEL = "fold"
TARGET_LEVEL = "target"


@dataclass(frozen=True, slots=True)
class BacktestReport:
    """Scores of one forecaster for every fold and target."""

    name: str
    fold_scores: pd.DataFrame

    def by_target(self) -> pd.DataFrame:
        """Average each target's scores over all folds."""
        return self.fold_scores.groupby(level=TARGET_LEVEL, sort=False).mean()

    def by_fold(self) -> pd.Series:
        """Give the overall MAE of each fold, to show how stable the score is."""
        return self.fold_scores[MAE].groupby(level=FOLD_LEVEL, sort=False).mean()

    def overall_mae(self) -> float:
        """Average MAE over all targets and folds."""
        return overall_mae(self.by_target())


def score_fold(make: ForecasterFactory, gold: GoldDataset, fold: Fold) -> pd.DataFrame:
    """Train a fresh forecaster on a fold and score it on the fold's period."""
    train, scored = split(gold.frame, fold)
    forecaster = make()
    forecaster.fit(train, gold.target_columns)
    truth = scored[list(gold.target_columns)]
    return score_targets(truth, forecaster.predict(scored))


def run_backtest(
    name: str, make: ForecasterFactory, gold: GoldDataset, folds: tuple[Fold, ...]
) -> BacktestReport:
    """Score a forecaster on every fold."""
    scores = {fold.label: score_fold(make, gold, fold) for fold in folds}
    fold_scores = pd.concat(scores, names=[FOLD_LEVEL, TARGET_LEVEL])
    report = BacktestReport(name, fold_scores)
    logger.info("Backtest %s: overall MAE %.3f", name, report.overall_mae())
    return report


def comparison_table(reports: list[BacktestReport]) -> pd.DataFrame:
    """Put several forecasters' per-target scores side by side."""
    return pd.concat({report.name: report.by_target() for report in reports}, axis=1)
