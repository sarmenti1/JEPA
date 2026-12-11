import warnings
from typing import Dict, Sequence, Union
from pathlib import Path

import numpy as np
import pandas as pd


class UndefinedMetricWarning(UserWarning):
    pass


def _apply_nan_pair_filter(observed: np.ndarray, predicted: np.ndarray):
    mask = (~np.isnan(observed)) & (~np.isnan(predicted))
    return observed[mask], predicted[mask]


def _rmse_numpy(observed: np.ndarray, predicted: np.ndarray):
    diff = observed - predicted
    return np.sqrt(np.mean(diff * diff))


def _mae_numpy(observed: np.ndarray, predicted: np.ndarray):
    return np.mean(np.abs(observed - predicted))


def _r2_numpy_like_sklearn(observed: np.ndarray, predicted: np.ndarray):
    n = observed.size
    if n < 2:
        warnings.warn(
            "R^2 score is not well-defined with less than two samples.",
            UndefinedMetricWarning,
        )
        return float("nan")

    y_mean = np.mean(observed)
    sse = np.sum((observed - predicted) ** 2)
    sst = np.sum((observed - y_mean) ** 2)

    if sst == 0:
        return 1.0 if sse == 0 else 0.0

    return float(1.0 - (sse / sst))


def calculate_metrics(observed, predicted) -> Dict[str, float]:

    observed = np.asarray(observed)
    predicted = np.asarray(predicted)

    obs, pred = _apply_nan_pair_filter(observed, predicted)

    if obs.size == 0:
        raise ValueError(
            f"Found array with 0 sample(s) (shape={obs.shape}) while a minimum of 1 is required."
        )

    rmse = _rmse_numpy(obs, pred)

    metrics = {
        "RMSE": rmse,
        "R^2": _r2_numpy_like_sklearn(obs, pred),
        "MAE": _mae_numpy(obs, pred),
        "MAPE": (np.abs((obs - pred) / obs).mean()) * 100,
        "NRMSE": rmse / (np.max(obs) - np.min(obs)),
        "RRMSE": rmse / obs.mean(),
    }
    return metrics


def save_results(
    observed,
    predicted,
    uid_list: Sequence[str],
    output_dir: Union[str, Path],
) -> None:

    metrics = calculate_metrics(observed, predicted)

    sample_df = pd.DataFrame(
        {
            "ID": list(uid_list),
            "Observed": list(observed),
            "Predicted": list(predicted),
        }
    )

    metric_df = pd.DataFrame(
        {
            "ID": list(metrics.keys()),
            "Observed": ["N/A"] * len(metrics),
            "Predicted": list(metrics.values()),
        }
    )

    results_df = pd.concat([sample_df, metric_df], ignore_index=True)
    results_df.to_csv(output_dir, index=False)
