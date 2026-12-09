"""Temporal (out-of-time) and spatial (unseen-city) validation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold


@dataclass(frozen=True)
class FoldSplit:
    """Named train/validation index split."""

    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray


def get_main_oot_split(df: pd.DataFrame) -> FoldSplit:
    """Two-month out-of-time holdout: train Jan–Aug 2025, validate Sep–Oct 2025."""
    dates = df["date"].astype(str)
    tr_mask = dates < "2025-09-01"
    va_mask = (dates >= "2025-09-01") & (dates <= "2025-10-31")
    return FoldSplit(
        name="oot_sep_oct",
        train_idx=np.flatnonzero(tr_mask.to_numpy()),
        val_idx=np.flatnonzero(va_mask.to_numpy()),
    )


def get_expanding_oot_folds(df: pd.DataFrame) -> list[FoldSplit]:
    """Expanding monthly out-of-time folds across June–October 2025."""
    months = df["date"].astype(str).str[:7]
    cutoffs = ["2025-06", "2025-07", "2025-08", "2025-09", "2025-10"]
    folds: list[FoldSplit] = []
    for val_month in cutoffs:
        tr_idx = np.flatnonzero((months < val_month).to_numpy())
        va_idx = np.flatnonzero((months == val_month).to_numpy())
        folds.append(FoldSplit(name=f"oot_{val_month}", train_idx=tr_idx, val_idx=va_idx))
    return folds


def get_unseen_city_folds(df: pd.DataFrame, n_splits: int = 5) -> list[FoldSplit]:
    """Spatial group folds holding out pickup-city clusters to mimic unseen val cities."""
    gkf = GroupKFold(n_splits=n_splits)
    folds: list[FoldSplit] = []
    for fold_id, (tr_idx, va_idx) in enumerate(gkf.split(df, groups=df["pickup"])):
        held_cities = set(df.iloc[va_idx]["pickup"].unique())
        # Exclude rows whose delivery is also in held_cities from training so held cities are truly unseen
        tr_cities_ok = ~df.iloc[tr_idx]["delivery"].isin(held_cities).to_numpy()
        folds.append(
            FoldSplit(
                name=f"unseen_city_fold_{fold_id + 1}",
                train_idx=tr_idx[tr_cities_ok],
                val_idx=va_idx,
            )
        )
    return folds


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clean_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute regression metrics on all rows and optionally on clean non-corrupted rows."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    metrics: dict[str, float] = {
        "n": int(len(y_true)),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "mape": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100.0), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 6),
    }
    if clean_mask is not None and np.any(clean_mask):
        yt_c = y_true[clean_mask]
        yp_c = y_pred[clean_mask]
        metrics.update(
            {
                "clean_n": int(len(yt_c)),
                "clean_rmse": round(float(root_mean_squared_error(yt_c, yp_c)), 4),
                "clean_mae": round(float(mean_absolute_error(yt_c, yp_c)), 4),
                "clean_mape": round(float(mean_absolute_percentage_error(yt_c, yp_c) * 100.0), 4),
                "clean_r2": round(float(r2_score(yt_c, yp_c)), 6),
            }
        )
    return metrics
