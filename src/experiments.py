"""Compact model-selection experiment: market_index handling, training window, model family.

Selection score = 0.5 * mean clean MAE over monthly OOT folds (Jun..Oct)
                + 0.5 * clean MAE on the Sep-Oct two-month holdout.
Clean MAE excludes the ~1.4% corrupted validation targets (evaluation only; never used for training labels
except through the training-fold-only outlier mask).
"""

from __future__ import annotations

import itertools
import json
from typing import Any

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.cleaning import clean_loads, fit_cleaning_artifacts, identify_clean_target_mask
from src.config import RANDOM_SEED, REPORTS_DIR, TRAIN_PATH, VAL_PATH, resolve_data_path
from src.features import build_feature_matrix
from src.validation import FoldSplit, get_unseen_city_folds

MI_MODES = ("none", "raw", "rel")
WINDOWS = ("all", "3m")
MODELS = ("loglin", "lgbm")
EXTRA_MODELS = ("ridge", "hgb", "rf", "et", "xgb", "cat", "hybrid", "ensemble")
ENSEMBLE_MEMBERS = ("lgbm", "xgb", "cat", "hybrid")  # compared at mi=none, window=all


def daily_mi_rel(*frames: pd.DataFrame, span: int = 28) -> pd.Series:
    """Daily market_index minus its trailing mean. Uses only past+current days; market_index is a model input."""
    allf = pd.concat([f[["date", "market_index"]] for f in frames], ignore_index=True)
    daily = allf.groupby("date")["market_index"].mean().sort_index()
    daily.index = pd.to_datetime(daily.index)
    rel = daily - daily.rolling(span, min_periods=7).mean()
    rel.index = rel.index.strftime("%Y-%m-%d")
    return rel.fillna(0.0)


def _month_folds(df: pd.DataFrame) -> list[FoldSplit]:
    m = df["date"].str[:7]
    folds = []
    for vm in ("2025-06", "2025-07", "2025-08", "2025-09", "2025-10"):
        folds.append(FoldSplit(vm, np.flatnonzero((m < vm).to_numpy()), np.flatnonzero((m == vm).to_numpy())))
    so = FoldSplit("sep_oct", np.flatnonzero((m < "2025-09").to_numpy()), np.flatnonzero((m >= "2025-09").to_numpy()))
    return folds + [so]


def _loglin_design(clean: pd.DataFrame, mi_mode: str) -> pd.DataFrame:
    ld = np.log(clean["distance"].clip(lower=1.0))
    X = pd.DataFrame(
        {"c": 1.0, "ld": ld, "ld2": ld**2, "ld3": ld**3, "inv": 1.0 / clean["distance"].clip(lower=1.0), "w": clean["weight"] / 1e4},
        index=clean.index,
    )
    for eq in ("Flatbed", "Reefer"):
        z = (clean["equipment"] == eq).astype(float)
        X[eq] = z
        X[eq + "_ld"] = z * ld
    if mi_mode == "raw":
        X["mi"] = clean["market_index"]
    elif mi_mode == "rel":
        X["mi"] = clean["mi_rel"]
    return X


def fit_predict(
    raw_tr: pd.DataFrame,
    raw_te: pd.DataFrame,
    mi_rel_map: pd.Series,
    model: str,
    mi_mode: str,
    window: str,
    include_quote_signal: bool = False,
    n_estimators: int = 300,
    return_model: bool = False,
):
    """Fit on raw_tr (training-fold-only statistics) and predict posted_rate for raw_te."""
    if model == "ensemble":  # simple average of the boosted models
        outs = [fit_predict(raw_tr, raw_te, mi_rel_map, m, mi_mode, window, include_quote_signal, n_estimators) for m in ENSEMBLE_MEMBERS]
        return np.mean([o[0] for o in outs], axis=0), outs[0][1]
    if window == "3m":
        last = pd.to_datetime(raw_tr["date"]).max()
        raw_tr = raw_tr[pd.to_datetime(raw_tr["date"]) > last - pd.Timedelta(days=92)]
    art = fit_cleaning_artifacts(raw_tr)
    ctr, cte = clean_loads(raw_tr, art), clean_loads(raw_te, art)
    ctr = ctr[identify_clean_target_mask(ctr).to_numpy()]
    for f in (ctr, cte):
        f["mi_rel"] = f["date_str"].map(mi_rel_map).fillna(0.0)
    y = (ctr["posted_rate"] / ctr["distance"]).to_numpy()

    if model == "loglin":
        Xtr, Xte = _loglin_design(ctr, mi_mode), _loglin_design(cte, mi_mode)
        beta = np.linalg.lstsq(Xtr.to_numpy(), np.log(y), rcond=None)[0]
        smear = float(np.mean(np.exp(np.log(y) - Xtr.to_numpy() @ beta)))
        rpm = np.exp(Xte.to_numpy() @ beta) * smear
    else:
        def mk(c: pd.DataFrame) -> pd.DataFrame:
            X = build_feature_matrix(c, include_quote_signal=include_quote_signal, include_market_index=False)
            if mi_mode == "raw":
                X["market_index"] = c["market_index"].to_numpy()
            elif mi_mode == "rel":
                X["mi_rel"] = c["mi_rel"].to_numpy()
            return X

        Xtr, Xte = mk(ctr), mk(cte)
        if model == "lgbm":
            mdl = lgb.LGBMRegressor(
                n_estimators=n_estimators, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.85,
                subsample_freq=1, colsample_bytree=0.85, reg_lambda=2.0, random_state=RANDOM_SEED, n_jobs=4, verbose=-1,
            )
        elif model == "hgb":
            mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=2.0, random_state=RANDOM_SEED)
        elif model == "rf":
            mdl = RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.5, n_jobs=4, random_state=RANDOM_SEED)
        elif model == "et":
            mdl = ExtraTreesRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.7, n_jobs=4, random_state=RANDOM_SEED)
        elif model == "ridge":
            mdl = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        elif model == "xgb":
            mdl = xgb.XGBRegressor(n_estimators=n_estimators, learning_rate=0.05, max_depth=6, min_child_weight=10, subsample=0.85,
                                   colsample_bytree=0.85, reg_lambda=2.0, random_state=RANDOM_SEED, n_jobs=4, tree_method="hist")
        elif model == "cat":
            mdl = CatBoostRegressor(iterations=n_estimators, learning_rate=0.08, depth=6, l2_leaf_reg=3.0, random_seed=RANDOM_SEED,
                                    verbose=0, thread_count=4, allow_writing_files=False)
        elif model == "hybrid":
            # log-linear backbone carries the price level; LightGBM learns the log-residual (interactions)
            Ltr, Lte = _loglin_design(ctr, mi_mode), _loglin_design(cte, mi_mode)
            beta = np.linalg.lstsq(Ltr.to_numpy(), np.log(y), rcond=None)[0]
            base_tr, base_te = Ltr.to_numpy() @ beta, Lte.to_numpy() @ beta
            res_model = lgb.LGBMRegressor(n_estimators=n_estimators, learning_rate=0.05, num_leaves=31, min_child_samples=40,
                                          subsample=0.85, subsample_freq=1, colsample_bytree=0.85, reg_lambda=2.0,
                                          random_state=RANDOM_SEED, n_jobs=4, verbose=-1).fit(Xtr, np.log(y) - base_tr)
            rpm = np.exp(base_te + res_model.predict(Xte[Xtr.columns]))
            pred = np.clip(rpm * cte["distance"].to_numpy(), 1.0, None)
            return (pred, cte, res_model, Xte[Xtr.columns]) if return_model else (pred, cte)
        else:
            raise ValueError(model)
        mdl.fit(Xtr, y)
        rpm = mdl.predict(Xte[Xtr.columns])
        if return_model:
            return np.clip(rpm * cte["distance"].to_numpy(), 1.0, None), cte, mdl, Xte[Xtr.columns]
    return np.clip(rpm * cte["distance"].to_numpy(), 1.0, None), cte


def score_fold(raw: pd.DataFrame, fold: FoldSplit, mi_rel_map: pd.Series, **cfg: Any) -> dict[str, float]:
    pred, cte = fit_predict(raw.iloc[fold.train_idx], raw.iloc[fold.val_idx], mi_rel_map, **cfg)
    y = cte["posted_rate"].to_numpy()
    ok = identify_clean_target_mask(cte).to_numpy()
    yc, pc = y[ok], pred[ok]
    return {
        "clean_mape": float(100 * np.mean(np.abs(yc - pc) / yc)),
        "clean_r2": float(1 - np.sum((yc - pc) ** 2) / np.sum((yc - yc.mean()) ** 2)),
        "clean_mae": float(np.mean(np.abs(y[ok] - pred[ok]))),
        "clean_rmse": float(np.sqrt(np.mean((y[ok] - pred[ok]) ** 2))),
        "raw_mae": float(np.mean(np.abs(y - pred))),
        "clean_bias": float(np.mean(pred[ok] - y[ok])),
    }


def main() -> None:
    train = pd.read_csv(resolve_data_path(TRAIN_PATH, "train_test.csv"))
    val = pd.read_csv(resolve_data_path(VAL_PATH, "validation.csv"))
    rel_map = daily_mi_rel(train, val)
    folds = _month_folds(train)

    results = []
    grid_cfgs = list(itertools.product(MODELS, MI_MODES, WINDOWS)) + [(m, "none", "all") for m in EXTRA_MODELS]
    for model, mi_mode, window in grid_cfgs:
        cfg = dict(model=model, mi_mode=mi_mode, window=window)
        per = {f.name: score_fold(train, f, rel_map, **cfg) for f in folds}
        monthly = float(np.mean([per[k]["clean_mae"] for k in per if k != "sep_oct"]))
        so = per["sep_oct"]["clean_mae"]
        row = {**cfg, "monthly_mean_clean_mae": monthly, "sep_oct_clean_mae": so, "selection_score": 0.5 * monthly + 0.5 * so, "folds": per}
        results.append(row)
        print(f"{model:6s} mi={mi_mode:4s} win={window:3s} monthly={monthly:6.1f} sep_oct={so:6.1f} score={row['selection_score']:6.1f}", flush=True)

    best = min(results, key=lambda r: r["selection_score"])
    bcfg = {k: best[k] for k in ("model", "mi_mode", "window")}
    print("BEST", bcfg, round(best["selection_score"], 2))

    print("\nACCURACY of best config (clean = non-corrupted loads; raw = all loads):")
    for k, v in best["folds"].items():
        print(f"  {k:8s} MAE ${v['clean_mae']:6.1f} RMSE ${v['clean_rmse']:6.1f} MAPE {v['clean_mape']:.2f}% R2 {v['clean_r2']:.4f} | raw MAE ${v['raw_mae']:.1f} | bias ${v['clean_bias']:+.1f}")

    # Ablation: quote_signal with the best LightGBM config
    lg = min((r for r in results if r["model"] == "lgbm"), key=lambda r: r["selection_score"])
    lcfg = {k: lg[k] for k in ("model", "mi_mode", "window")}
    qs = {f.name: score_fold(train, f, rel_map, include_quote_signal=True, **lcfg) for f in folds}
    print("quote_signal ablation (clean MAE): without vs with")
    for f in folds:
        print(f"  {f.name:8s} {lg['folds'][f.name]['clean_mae']:6.1f} vs {qs[f.name]['clean_mae']:6.1f}")

    # Unseen-city check with the best config
    uc = [{"fold": f.name, **score_fold(train, f, rel_map, **bcfg)} for f in get_unseen_city_folds(train, 5)]
    print("unseen-city mean clean MAE:", round(float(np.mean([u["clean_mae"] for u in uc])), 2))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"best": bcfg, "grid": results, "quote_signal_ablation": {"config": lcfg, "with_quote_signal": qs}, "unseen_city": uc}
    (REPORTS_DIR / "cv_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
