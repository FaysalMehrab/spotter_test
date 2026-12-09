"""Model training, OOT/unseen-city cross-validation, and ablations."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.cleaning import CleaningArtifacts, clean_loads, fit_cleaning_artifacts, identify_clean_target_mask
from src.config import ARTIFACTS_DIR, RANDOM_SEED, REPORTS_DIR, TRAIN_PATH, resolve_data_path
from src.features import build_feature_matrix
from src.validation import (
    FoldSplit,
    compute_metrics,
    get_expanding_oot_folds,
    get_main_oot_split,
    get_unseen_city_folds,
)


@dataclass
class TrainedBundle:
    """Persisted model and feature configuration."""

    model: Any
    cleaning_artifacts: CleaningArtifacts
    feature_columns: list[str]
    include_market_index: bool
    include_quote_signal: bool
    target_mode: str


def _make_lgbm(objective: str = "regression", num_leaves: int = 63, min_child_samples: int = 40, n_estimators: int = 600) -> lgb.LGBMRegressor:
    params: dict[str, Any] = {
        "objective": objective,
        "learning_rate": 0.04,
        "n_estimators": n_estimators,
        "num_leaves": num_leaves,
        "min_child_samples": min_child_samples,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "verbose": -1,
    }
    if objective == "huber":
        params["alpha"] = 0.25
    return lgb.LGBMRegressor(**params)


def _evaluate_split(
    raw_df: pd.DataFrame,
    split: FoldSplit,
    model_kind: str,
    target_mode: str = "rpm",
    filter_train_outliers: bool = True,
    include_quote_signal: bool = False,
    include_market_index: bool = True,
    objective: str = "regression",
    num_leaves: int = 63,
    min_child_samples: int = 40,
    n_estimators: int = 600,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, pd.Series | None]:
    """Fit on split.train_idx and evaluate on split.val_idx with zero leakage."""
    raw_tr = raw_df.iloc[split.train_idx].copy()
    raw_va = raw_df.iloc[split.val_idx].copy()

    artifacts = fit_cleaning_artifacts(raw_tr)
    clean_tr = clean_loads(raw_tr, artifacts)
    clean_va = clean_loads(raw_va, artifacts)

    if filter_train_outliers:
        tr_keep = identify_clean_target_mask(clean_tr).to_numpy()
        clean_tr = clean_tr.loc[tr_keep].copy()

    va_clean_mask = identify_clean_target_mask(clean_va).to_numpy()

    X_tr = build_feature_matrix(
        clean_tr,
        include_quote_signal=include_quote_signal,
        include_market_index=include_market_index,
    )
    X_va = build_feature_matrix(
        clean_va,
        include_quote_signal=include_quote_signal,
        include_market_index=include_market_index,
    )

    if target_mode == "rpm":
        y_tr = (clean_tr["posted_rate"] / clean_tr["distance"]).to_numpy(dtype=float)
    elif target_mode == "rate":
        y_tr = clean_tr["posted_rate"].to_numpy(dtype=float)
    else:
        raise ValueError(f"Unsupported target_mode: {target_mode}")

    if model_kind == "ridge":
        model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=20.0))])
        model.fit(X_tr, y_tr)
    elif model_kind == "lgbm":
        model = _make_lgbm(
            objective=objective,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            n_estimators=n_estimators,
        )
        model.fit(X_tr, y_tr)
    else:
        raise ValueError(f"Unsupported model_kind: {model_kind}")

    raw_pred = model.predict(X_va)
    pred_rate = raw_pred * clean_va["distance"].to_numpy(dtype=float) if target_mode == "rpm" else raw_pred
    pred_rate = np.clip(pred_rate, 1.0, None)
    y_true_rate = clean_va["posted_rate"].to_numpy(dtype=float)
    metrics = compute_metrics(y_true_rate, pred_rate, clean_mask=va_clean_mask)

    fi = None
    if model_kind == "lgbm":
        fi = pd.Series(model.feature_importances_, index=X_tr.columns).sort_values(ascending=False)
    return metrics, y_true_rate, pred_rate, fi


def run_cv_and_train(train_df: pd.DataFrame) -> dict[str, Any]:
    """Run all temporal/spatial CV benchmarks, ablations, and refit final models."""
    main_split = get_main_oot_split(train_df)
    expanding_folds = get_expanding_oot_folds(train_df)
    city_folds = get_unseen_city_folds(train_df, n_splits=5)

    # 1. Main 2-month OOT holdout benchmark (Jan-Aug -> Sep-Oct)
    configs = {
        "ridge_rpm_clean": dict(model_kind="ridge", target_mode="rpm", filter_train_outliers=True),
        "lgbm_direct_rate_clean": dict(model_kind="lgbm", target_mode="rate", filter_train_outliers=True, objective="regression"),
        "lgbm_rpm_l2_raw": dict(model_kind="lgbm", target_mode="rpm", filter_train_outliers=False, objective="regression"),
        "lgbm_rpm_huber_raw": dict(model_kind="lgbm", target_mode="rpm", filter_train_outliers=False, objective="huber"),
        "lgbm_rpm_l2_clean": dict(model_kind="lgbm", target_mode="rpm", filter_train_outliers=True, objective="regression"),
        "lgbm_rpm_huber_clean": dict(model_kind="lgbm", target_mode="rpm", filter_train_outliers=True, objective="huber"),
        "lgbm_rpm_with_quote_signal": dict(
            model_kind="lgbm", target_mode="rpm", filter_train_outliers=True, objective="regression", include_quote_signal=True
        ),
        "lgbm_rpm_no_market_index": dict(
            model_kind="lgbm", target_mode="rpm", filter_train_outliers=True, objective="regression", include_market_index=False
        ),
    }

    main_results: dict[str, dict[str, float]] = {}
    for name, cfg in configs.items():
        m, _, _, _ = _evaluate_split(train_df, main_split, **cfg)
        main_results[name] = m
        print(
            f"[Main OOT Sep-Oct] {name:28s} | RMSE={m['rmse']:7.2f} MAE={m['mae']:6.2f} "
            f"| Clean RMSE={m['clean_rmse']:6.2f} Clean MAE={m['clean_mae']:6.2f} Clean R2={m['clean_r2']:.4f}"
        )

    # 2. Tune LightGBM depth/trees slightly on clean RPM OOT holdout
    tuning_results: list[dict[str, Any]] = []
    for num_leaves in (31, 63, 95):
        for n_est in (400, 700, 1000):
            m, _, _, _ = _evaluate_split(
                train_df,
                main_split,
                model_kind="lgbm",
                target_mode="rpm",
                filter_train_outliers=True,
                objective="regression",
                num_leaves=num_leaves,
                min_child_samples=40,
                n_estimators=n_est,
            )
            tuning_results.append({"num_leaves": num_leaves, "n_estimators": n_est, **m})
    best_cfg = min(tuning_results, key=lambda d: d["clean_rmse"])
    print(
        f"[Best LGBM Config] num_leaves={best_cfg['num_leaves']} n_estimators={best_cfg['n_estimators']} "
        f"-> Clean RMSE={best_cfg['clean_rmse']:.2f}, Clean MAE={best_cfg['clean_mae']:.2f}"
    )

    # 3. Expanding monthly OOT folds: clean (no quote_signal) vs with quote_signal vs Ridge vs no_market_index
    expanding_summary: dict[str, list[dict[str, Any]]] = {
        "lgbm_clean": [],
        "lgbm_with_quote_signal": [],
        "lgbm_no_market_index": [],
        "ridge_baseline": [],
    }
    for fold in expanding_folds:
        m_clean, _, _, _ = _evaluate_split(
            train_df,
            fold,
            model_kind="lgbm",
            target_mode="rpm",
            filter_train_outliers=True,
            num_leaves=best_cfg["num_leaves"],
            n_estimators=best_cfg["n_estimators"],
        )
        m_qs, _, _, _ = _evaluate_split(
            train_df,
            fold,
            model_kind="lgbm",
            target_mode="rpm",
            filter_train_outliers=True,
            include_quote_signal=True,
            num_leaves=best_cfg["num_leaves"],
            n_estimators=best_cfg["n_estimators"],
        )
        m_nomi, _, _, _ = _evaluate_split(
            train_df,
            fold,
            model_kind="lgbm",
            target_mode="rpm",
            filter_train_outliers=True,
            include_market_index=False,
            num_leaves=best_cfg["num_leaves"],
            n_estimators=best_cfg["n_estimators"],
        )
        m_ridge, _, _, _ = _evaluate_split(
            train_df,
            fold,
            model_kind="ridge",
            target_mode="rpm",
            filter_train_outliers=True,
        )
        expanding_summary["lgbm_clean"].append({"fold": fold.name, **m_clean})
        expanding_summary["lgbm_with_quote_signal"].append({"fold": fold.name, **m_qs})
        expanding_summary["lgbm_no_market_index"].append({"fold": fold.name, **m_nomi})
        expanding_summary["ridge_baseline"].append({"fold": fold.name, **m_ridge})
        print(
            f"[Expanding {fold.name}] LGBM Clean RMSE={m_clean['clean_rmse']:6.2f} "
            f"| +quote_signal Clean RMSE={m_qs['clean_rmse']:6.2f} "
            f"| No-MI Clean RMSE={m_nomi['clean_rmse']:6.2f} "
            f"| Ridge Clean RMSE={m_ridge['clean_rmse']:6.2f}"
        )

    # 4. Unseen-city GroupKFold check
    unseen_city_summary: list[dict[str, Any]] = []
    for fold in city_folds:
        m_uc, _, _, _ = _evaluate_split(
            train_df,
            fold,
            model_kind="lgbm",
            target_mode="rpm",
            filter_train_outliers=True,
            num_leaves=best_cfg["num_leaves"],
            n_estimators=best_cfg["n_estimators"],
        )
        unseen_city_summary.append({"fold": fold.name, **m_uc})
    mean_uc_rmse = float(np.mean([r["clean_rmse"] for r in unseen_city_summary]))
    mean_uc_r2 = float(np.mean([r["clean_r2"] for r in unseen_city_summary]))
    print(f"[Unseen-City 5-Fold] Mean Clean RMSE={mean_uc_rmse:.2f}, Mean Clean R2={mean_uc_r2:.4f}")

    # 5. Feature importance from Main OOT LightGBM
    _, _, _, fi = _evaluate_split(
        train_df,
        main_split,
        model_kind="lgbm",
        target_mode="rpm",
        filter_train_outliers=True,
        num_leaves=best_cfg["num_leaves"],
        n_estimators=best_cfg["n_estimators"],
    )
    top_features = fi.head(15).round(1).to_dict() if fi is not None else {}

    # 6. Refit final production bundles on all 48,000 rows (with and without market_index)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    full_artifacts = fit_cleaning_artifacts(train_df)
    clean_full = clean_loads(train_df, full_artifacts)
    keep_full = identify_clean_target_mask(clean_full).to_numpy()
    clean_full = clean_full.loc[keep_full].copy()
    y_full = (clean_full["posted_rate"] / clean_full["distance"]).to_numpy(dtype=float)

    for include_mi, out_name in [(True, "final_model_with_mi.pkl"), (False, "final_model_no_mi.pkl")]:
        X_full = build_feature_matrix(clean_full, include_quote_signal=False, include_market_index=include_mi)
        model = _make_lgbm(
            objective="regression",
            num_leaves=best_cfg["num_leaves"],
            min_child_samples=40,
            n_estimators=best_cfg["n_estimators"],
        )
        model.fit(X_full, y_full)
        bundle = TrainedBundle(
            model=model,
            cleaning_artifacts=full_artifacts,
            feature_columns=list(X_full.columns),
            include_market_index=include_mi,
            include_quote_signal=False,
            target_mode="rpm",
        )
        with open(ARTIFACTS_DIR / out_name, "wb") as fh:
            pickle.dump(bundle, fh)
        print(f"Saved model bundle to {ARTIFACTS_DIR / out_name}")

    results = {
        "main_oot_sep_oct": main_results,
        "best_lgbm_config": best_cfg,
        "tuning_grid": tuning_results,
        "expanding_oot_folds": expanding_summary,
        "unseen_city_folds": unseen_city_summary,
        "unseen_city_mean_clean_rmse": round(mean_uc_rmse, 4),
        "unseen_city_mean_clean_r2": round(mean_uc_r2, 6),
        "top_feature_importances": top_features,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "cv_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    train_df = pd.read_csv(resolve_data_path(TRAIN_PATH, "train_test.csv"))
    run_cv_and_train(train_df)


if __name__ == "__main__":
    main()
