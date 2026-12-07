"""Error metrics for forecasts, per target column."""

import numpy as np
import pandas as pd

MAE = "mae"
RMSE = "rmse"


def score_targets(truth: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    """Return MAE and RMSE for each target column."""
    errors = predicted[truth.columns] - truth
    return pd.DataFrame({MAE: errors.abs().mean(), RMSE: np.sqrt((errors**2).mean())})


def overall_mae(scores: pd.DataFrame) -> float:
    """Average MAE over all targets, the single number models are ranked by."""
    return float(scores[MAE].mean())
