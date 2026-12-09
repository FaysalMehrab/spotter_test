"""Report figures + conformal-style December band. Run after src.experiments and src.predict."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.cleaning import clean_loads, fit_cleaning_artifacts, identify_clean_target_mask
from src.config import ARTIFACTS_DIR, FIGURES_DIR, REPORTS_DIR, ROOT_DIR, TRAIN_PATH, VAL_PATH, resolve_data_path
from src.experiments import _month_folds, daily_mi_rel, fit_predict

TEAL, CORAL, AMBER, SLATE, GRID = "#064A56", "#C84B31", "#D9822B", "#455A60", "#D9E2E4"
FINAL_CFG = dict(model="ensemble", mi_mode="none", window="all")


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9DAFB3")


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


def oot_predictions(train: pd.DataFrame, rel: pd.Series) -> pd.DataFrame:
    """Out-of-time predictions of the final model for Jul-Oct (monthly folds) and the Sep-Oct holdout."""
    cache = ARTIFACTS_DIR / "oot_predictions.csv"
    if cache.exists():
        return pd.read_csv(cache)
    parts = []
    for f in _month_folds(train):
        if f.name in ("2025-06", ):
            continue
        pred, cte = fit_predict(train.iloc[f.train_idx], train.iloc[f.val_idx], rel, **FINAL_CFG)
        ok = identify_clean_target_mask(cte).to_numpy()
        parts.append(pd.DataFrame({"fold": f.name, "pred": pred, "actual": cte["posted_rate"].to_numpy(), "clean": ok,
                                   "distance": cte["distance"].to_numpy(), "equipment": cte["equipment"].to_numpy(),
                                   "date": cte["date_str"].to_numpy(), "pickup": cte["pickup"].to_numpy(),
                                   "delivery": cte["delivery"].to_numpy()}))
    out = pd.concat(parts, ignore_index=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    out.to_csv(cache, index=False)
    return out


def main() -> None:
    train = pd.read_csv(resolve_data_path(TRAIN_PATH, "train_test.csv"))
    val = pd.read_csv(resolve_data_path(VAL_PATH, "validation.csv"))
    cv = json.loads((REPORTS_DIR / "cv_results.json").read_text())
    rel = daily_mi_rel(train, val)
    train["rpm"] = train["posted_rate"] / train["distance"]
    train["month"] = train["date"].str[:7]
    val["month"] = val["date"].str[:7]
    clean = train[train["rpm"].between(1.2, 4.5)]

    # 1. Timeline: rate per mile vs market_index
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    m_rpm = clean.groupby("month")["rpm"].median()
    ax.plot(m_rpm.index, m_rpm.values, color=TEAL, marker="o", label="Median rate per mile (train)")
    ax.set_ylabel("Rate per mile ($)", color=TEAL)
    ax.set_ylim(1.95, 2.35)
    ax2 = ax.twinx()
    mi = pd.concat([train.groupby("month")["market_index"].mean(), val.groupby("month")["market_index"].mean()])
    ax2.plot(mi.index, mi.values, color=CORAL, marker="s", label="Mean market_index")
    ax2.axvspan(9.5, 11.5, color=AMBER, alpha=0.12)
    ax2.text(10.5, mi.max() * 0.99, "validation\n(no labels)", ha="center", va="top", fontsize=8, color=SLATE)
    ax2.set_ylabel("market_index", color=CORAL)
    ax.set_title("Price level drifts across months; market_index moves differently", loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=40)
    style(ax)
    ax2.spines[["top"]].set_visible(False)
    save(fig, "r1_timeline.png")

    # 2. Data quality before/after
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    r = train["rpm"].clip(0, 8)
    axes[0].hist(r, bins=120, color=TEAL)
    axes[0].set_yscale("log")
    axes[0].axvspan(0, 1.2, color=CORAL, alpha=0.2)
    axes[0].axvspan(4.5, 8, color=CORAL, alpha=0.2)
    n_bad = int((~train["rpm"].between(1.2, 4.5)).sum())
    axes[0].set_title(f"Corrupted targets ({n_bad} rows, {n_bad / len(train):.1%})", loc="left", fontweight="bold", fontsize=10)
    axes[0].set_xlabel("Rate per mile ($) - red = removed from training")
    w = train["weight"]
    axes[1].hist(w.dropna(), bins=60, color=CORAL, alpha=0.8, label="raw (sign-flipped rows left)")
    axes[1].hist(w.abs().dropna(), bins=60, color=TEAL, alpha=0.6, label="after abs()")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_title("Weight sign flips fixed", loc="left", fontweight="bold", fontsize=10)
    axes[1].set_xlabel("Weight (lb)")
    miss = pd.Series({"weight missing": train["weight"].isna().sum(), "weight < 0": (train["weight"] < 0).sum(),
                      "market_index missing": train["market_index"].isna().sum(), "corrupted target": n_bad})
    axes[2].barh(miss.index, miss.values, color=[AMBER, AMBER, AMBER, CORAL])
    for i, v in enumerate(miss.values):
        axes[2].text(v + 5, i, str(v), va="center", fontsize=9)
    axes[2].set_title("Issue counts (48,000 train rows)", loc="left", fontweight="bold", fontsize=10)
    for a in axes:
        style(a)
    save(fig, "r2_data_quality.png")

    # 3. Validation design diagram
    fig, ax = plt.subplots(figsize=(9, 3.4))
    rows = [("Fold Jun", 0, 5, 5, 6), ("Fold Jul", 0, 6, 6, 7), ("Fold Aug", 0, 7, 7, 8), ("Fold Sep", 0, 8, 8, 9),
            ("Fold Oct", 0, 9, 9, 10), ("Sep-Oct holdout", 0, 8, 8, 10)]
    for i, (name, a, b, c, d) in enumerate(rows):
        y = len(rows) - i
        ax.barh(y, b - a, left=a, color=TEAL, height=0.55)
        ax.barh(y, d - c, left=c, color=CORAL, height=0.55)
    y = 0
    ax.barh(y, 10, color=TEAL, height=0.55)
    ax.barh(y, 2, left=10, color=AMBER, height=0.55, hatch="//", edgecolor="white")
    ax.set_yticks(list(range(len(rows), 0, -1)) + [0], [r[0] for r in rows] + ["FINAL: refit, predict Nov-Dec"])
    ax.set_xticks(np.arange(0.5, 12.5), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_title("Out-of-time validation: train on the past (teal), test on the next months (red)", loc="left", fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, "r3_validation_design.png")

    # 4. Model comparison + ablations
    grid = pd.DataFrame([{k: g[k] for k in ("model", "mi_mode", "window", "monthly_mean_clean_mae", "sep_oct_clean_mae", "selection_score")} for g in cv["grid"]])
    fam = grid[(grid.mi_mode == "none") & (grid.window == "all")].sort_values("selection_score")
    names = {"loglin": "Log-linear", "ridge": "Ridge", "rf": "Random Forest", "et": "Extra Trees", "hgb": "HistGradBoost",
             "lgbm": "LightGBM", "xgb": "XGBoost", "cat": "CatBoost", "hybrid": "Hybrid (lin+LGBM)", "ensemble": "Ensemble (final)"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    y = np.arange(len(fam))
    axes[0].barh(y + 0.2, fam["monthly_mean_clean_mae"], 0.38, color=SLATE, label="Monthly folds (avg)")
    axes[0].barh(y - 0.2, fam["sep_oct_clean_mae"], 0.38, color=TEAL, label="Sep-Oct holdout")
    axes[0].set_yticks(y, [names[m] for m in fam["model"]])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean absolute error on clean loads ($, lower = better)")
    axes[0].set_title("Model families", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    lg = grid[grid.model == "lgbm"].copy()
    lg["label"] = lg["mi_mode"].map({"none": "no market_index", "raw": "raw market_index", "rel": "relative market_index"}) + " / " + lg["window"].map({"all": "all history", "3m": "last 3 mo"})
    lg = lg.sort_values("selection_score")
    y2 = np.arange(len(lg))
    axes[1].barh(y2 + 0.2, lg["monthly_mean_clean_mae"], 0.38, color=SLATE)
    axes[1].barh(y2 - 0.2, lg["sep_oct_clean_mae"], 0.38, color=TEAL)
    axes[1].set_yticks(y2, lg["label"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("MAE ($)")
    axes[1].set_title("Ablation: market_index and training window (LightGBM)", loc="left", fontweight="bold")
    for a in axes:
        style(a)
        a.grid(axis="x", color=GRID)
        a.grid(axis="y", visible=False)
    save(fig, "r4_model_comparison.png")

    # 5. quote_signal ablation per fold
    base = next(g for g in cv["grid"] if g["model"] == "lgbm" and g["mi_mode"] == "none" and g["window"] == "all")["folds"]
    qs = cv["quote_signal_ablation"]["with_quote_signal"]
    folds = ["2025-06", "2025-07", "2025-08", "2025-09", "2025-10", "sep_oct"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(folds))
    ax.bar(x - 0.2, [base[f]["clean_mae"] for f in folds], 0.38, color=TEAL, label="without quote_signal")
    ax.bar(x + 0.2, [qs[f]["clean_mae"] for f in folds], 0.38, color=CORAL, label="with quote_signal")
    ax.set_xticks(x, ["Jun", "Jul", "Aug", "Sep", "Oct", "Sep-Oct"])
    ax.annotate("Aug looks like validation\n(quote_signal = noise)", xy=(2.2, 108), xytext=(3.0, 135), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color=SLATE))
    ax.set_ylabel("MAE ($)")
    ax.set_title("quote_signal helps when it is informative, hurts when it is noise", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    style(ax)
    save(fig, "r5_quote_signal_ablation.png")

    # 6/7. Out-of-time behaviour of the final model
    oot = oot_predictions(train, rel)
    so = oot[(oot.fold == "sep_oct") & oot.clean].copy()
    so["ape"] = (so.pred - so.actual).abs() / so.actual
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    s = so.sample(4000, random_state=1)
    axes[0].scatter(s.actual, s.pred, s=5, alpha=0.35, color=TEAL)
    lim = [0, s.actual.max() * 1.02]
    axes[0].plot(lim, lim, color=CORAL, linestyle="--", linewidth=1.2)
    axes[0].set_xlabel("Actual rate ($)")
    axes[0].set_ylabel("Predicted rate ($)")
    axes[0].set_title("Sep-Oct holdout: predicted vs actual", loc="left", fontweight="bold")
    d = so.groupby("date")[["actual", "pred"]].mean()
    d.index = pd.to_datetime(d.index)
    d_n = so.assign(nr=so.actual / so.distance, pr=so.pred / so.distance).groupby("date")[["nr", "pr"]].mean()
    d_n.index = pd.to_datetime(d_n.index)
    axes[1].plot(d_n.index, d_n.nr, color=SLATE, label="Actual")
    axes[1].plot(d_n.index, d_n.pr, color=CORAL, label="Predicted")
    axes[1].set_ylabel("Daily mean rate per mile ($)")
    axes[1].set_title("Daily average level is tracked closely", loc="left", fontweight="bold")
    axes[1].legend(frameon=False)
    axes[1].tick_params(axis="x", rotation=30)
    for a in axes:
        style(a)
    save(fig, "r6_predicted_vs_actual.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    so["band"] = pd.cut(so.distance, [0, 200, 400, 800, 1500, 3000], labels=["<200", "200-400", "400-800", "800-1500", ">1500"])
    b = so.groupby("band", observed=True)["ape"].mean() * 100
    axes[0].bar(b.index.astype(str), b.values, color=TEAL)
    axes[0].set_title("Error by distance band (MAPE %)", loc="left", fontweight="bold")
    axes[0].set_xlabel("Distance (miles)")
    e = so.groupby("equipment")["ape"].mean() * 100
    axes[1].bar(e.index, e.values, color=[TEAL, AMBER, CORAL])
    axes[1].set_title("Error by equipment (MAPE %)", loc="left", fontweight="bold")
    for a, ser in zip(axes, (b, e)):
        style(a)
        for i, v in enumerate(ser.values):
            a.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=9)
    save(fig, "r7_error_breakdown.png")

    # 8. Feature importance from the LightGBM member (mean |SHAP|, in rate-per-mile units)
    _, _, mdl, Xte = fit_predict(train, val, rel, model="lgbm", mi_mode="none", window="all", return_model=True)
    contrib = np.abs(mdl.predict(Xte, pred_contrib=True)[:, :-1]).mean(axis=0)
    imp = pd.Series(contrib, index=Xte.columns).sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index[::-1], imp.values[::-1], color=TEAL)
    ax.set_xlabel("Mean |SHAP| contribution to rate per mile ($)")
    ax.set_title("What drives the prediction (LightGBM member)", loc="left", fontweight="bold")
    style(ax)
    ax.grid(axis="x", color=GRID)
    save(fig, "r8_feature_importance.png")

    # 9. December forecast with an empirical 90% band (from out-of-time errors on similar loads)
    dec = pd.read_csv(ROOT_DIR / "outputs" / "december_predictions.csv")
    dec["date"] = pd.to_datetime(dec["date"])
    sim = oot[oot.clean & (oot.fold != "sep_oct") & (oot.equipment == "Dry Van") & oot.distance.between(250, 500)]
    ratio = sim.actual / sim.pred
    q05, q95 = np.quantile(ratio, [0.05, 0.95])
    dec["lower_90"], dec["upper_90"] = (dec.predicted_rate * q05).round(2), (dec.predicted_rate * q95).round(2)
    dec.to_csv(ROOT_DIR / "outputs" / "december_predictions_with_band.csv", index=False)
    peers = clean[(clean.equipment == "Dry Van") & clean.distance.between(300, 420)]
    ref = (peers.groupby("month")["rpm"].mean() * 360.0)
    n_peers = peers.groupby("month").size()
    fig, ax = plt.subplots(figsize=(9.5, 4))
    ax.fill_between(dec.date, dec.lower_90, dec.upper_90, color=TEAL, alpha=0.15, label=f"90% band ({q05:.2f}x to {q95:.2f}x)")
    ax.plot(dec.date, dec.predicted_rate, color=TEAL, linewidth=2.4, marker="o", markersize=3, label="Predicted rate")
    ax.axhline(ref["2025-10"], color=AMBER, linestyle="--", linewidth=1.2, label=f"Oct 2025 similar Dry Van loads, 360 mi equiv. (${ref['2025-10']:.0f}, n={n_peers['2025-10']})")
    ax.axhline(ref["2025-09"], color=CORAL, linestyle=":", linewidth=1.2, label=f"Sep 2025 similar Dry Van loads (${ref['2025-09']:.0f}, n={n_peers['2025-09']})")
    ax.set_ylabel("Predicted rate ($)")
    ax.set_title("December: Lexington to Fort Wayne, Dry Van, 360 mi, 32,000 lb", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2)
    ax.tick_params(axis="x", rotation=30)
    style(ax)
    save(fig, "r9_december_band.png")
    cov = float(((ratio >= q05) & (ratio <= q95)).mean())
    print("peer refs:", ref.round(0).tail(4).to_dict(), "dec mean:", round(float(dec.predicted_rate.mean()), 1))
    print(f"band ratio q05={q05:.3f} q95={q95:.3f} (n={len(sim)}, coverage={cov:.2%})")
    (REPORTS_DIR / "december_band.json").write_text(json.dumps({"q05": q05, "q95": q95, "n": int(len(sim))}))
    print("figures written to", FIGURES_DIR)


if __name__ == "__main__":
    main()
