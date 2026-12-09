"""Exploratory data analysis and data-quality diagnostics for Spotter freight data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DECEMBER_INPUTS_PATH,
    EARTH_RADIUS_MILES,
    FIGURES_DIR,
    REPORTS_DIR,
    TRAIN_PATH,
    VAL_PATH,
    resolve_data_path,
)

TEAL = "#064A56"
CORAL = "#C84B31"
AMBER = "#D9822B"
SLATE = "#455A60"
LIGHT_GRID = "#D9E2E4"


def haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute great-circle distance in miles between lat/lon pairs."""
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_raw_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train-test, validation, and December chart input CSVs."""
    train = pd.read_csv(resolve_data_path(TRAIN_PATH, "train_test.csv"))
    val = pd.read_csv(resolve_data_path(VAL_PATH, "validation.csv"))
    dec = pd.read_csv(resolve_data_path(DECEMBER_INPUTS_PATH, "december_chart_inputs.csv"))
    return train, val, dec


def _style_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9DAFB3")


def generate_figures(train: pd.DataFrame, val: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
    """Create publication-ready diagnostic figures and compute exact summary stats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = train.copy()
    va = val.copy()
    tr["date_dt"] = pd.to_datetime(tr["date"])
    va["date_dt"] = pd.to_datetime(va["date"])
    tr["month"] = tr["date"].str[:7]
    va["month"] = va["date"].str[:7]
    tr["rpm"] = tr["posted_rate"] / tr["distance"]
    tr["hav_miles"] = haversine_miles(tr["pickup_lat"], tr["pickup_lon"], tr["delivery_lat"], tr["delivery_lon"])
    va["hav_miles"] = haversine_miles(va["pickup_lat"], va["pickup_lon"], va["delivery_lat"], va["delivery_lon"])
    tr["circuity"] = tr["distance"] / np.maximum(tr["hav_miles"], 1e-6)
    va["circuity"] = va["distance"] / np.maximum(va["hav_miles"], 1e-6)

    clean_mask = (tr["rpm"] >= 1.0) & (tr["rpm"] <= 4.5)
    tr_clean = tr[clean_mask].copy()

    # 1. quote_signal regime flip & validation breakdown
    monthly_qs = []
    for m, g in tr_clean.groupby("month"):
        monthly_qs.append(
            {
                "month": m,
                "corr_rpm_qs": float(g["rpm"].corr(g["quote_signal"])),
                "mae_rpm_qs": float((g["rpm"] - g["quote_signal"]).abs().mean()),
                "rpm_mean": float(g["rpm"].mean()),
                "qs_mean": float(g["quote_signal"].mean()),
            }
        )
    qs_df = pd.DataFrame(monthly_qs)

    val_qs_stats = {}
    for m, g in va.groupby("month"):
        val_qs_stats[m] = {
            "corr_qs_log_dist": float(g["quote_signal"].corr(np.log(g["distance"]))),
            "qs_mean_by_equip": g.groupby("equipment")["quote_signal"].mean().round(4).to_dict(),
        }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=180)
    colors = [TEAL if c > 0.5 else (CORAL if c < -0.5 else AMBER) for c in qs_df["corr_rpm_qs"]]
    axes[0].bar(qs_df["month"], qs_df["corr_rpm_qs"], color=colors, width=0.65)
    axes[0].axhline(0.0, color=SLATE, linewidth=1.0, linestyle="--")
    axes[0].set_title("Monthly Corr(Rate/Mile, quote_signal) in Train", loc="left", fontweight="bold")
    axes[0].set_ylabel("Pearson Correlation")
    axes[0].set_ylim(-1.12, 1.12)
    axes[0].tick_params(axis="x", rotation=40)
    _style_axis(axes[0])

    # Right panel: corr(quote_signal, log(distance)) train clean months vs validation Nov/Dec
    months_all = list(qs_df["month"]) + sorted(val_qs_stats.keys())
    corr_qs_logd = [
        float(tr_clean[tr_clean["month"] == m]["quote_signal"].corr(np.log(tr_clean[tr_clean["month"] == m]["distance"])))
        for m in qs_df["month"]
    ] + [val_qs_stats[m]["corr_qs_log_dist"] for m in sorted(val_qs_stats.keys())]
    bar_cols = [TEAL if m <= "2025-10" else SLATE for m in months_all]
    axes[1].bar(months_all, corr_qs_logd, color=bar_cols, width=0.65)
    axes[1].axhline(0.0, color=SLATE, linewidth=1.0, linestyle="--")
    axes[1].set_title("Corr(quote_signal, log(distance)): Train vs Val", loc="left", fontweight="bold")
    axes[1].set_ylabel("Pearson Correlation")
    axes[1].set_ylim(-1.0, 1.0)
    axes[1].tick_params(axis="x", rotation=40)
    _style_axis(axes[1])
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_quote_signal_trap.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Data quality anomalies: negative weight mirror & target corruption multipliers
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=180)
    pos_w = tr.loc[tr["weight"] > 0, "weight"].dropna()
    neg_w_abs = tr.loc[tr["weight"] <= 0, "weight"].abs().dropna()
    axes[0].hist(pos_w, bins=35, density=True, alpha=0.65, color=TEAL, label=f"Positive weight (n={len(pos_w):,})")
    axes[0].hist(neg_w_abs, bins=25, density=True, alpha=0.55, color=CORAL, label=f"|Negative weight| (n={len(neg_w_abs):,})")
    axes[0].set_title("Weight Sign-Flip Verification (Train)", loc="left", fontweight="bold")
    axes[0].set_xlabel("Weight (lb)")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=False)
    _style_axis(axes[0])

    clean_qs_months = ["2025-01", "2025-02", "2025-03", "2025-06", "2025-09"]
    q_sub = tr[tr["month"].isin(clean_qs_months)].copy()
    q_sub["rpm_over_qs"] = q_sub["rpm"] / q_sub["quote_signal"]
    axes[1].hist(np.clip(q_sub["rpm_over_qs"], 0, 5.5), bins=60, color=TEAL, alpha=0.85)
    axes[1].axvline(1.0, color=CORAL, linestyle="--", linewidth=1.2, label="1.0 (clean)")
    axes[1].set_yscale("log")
    axes[1].set_title("Target Corruption Ratio (RPM / quote_signal, Clean Months)", loc="left", fontweight="bold")
    axes[1].set_xlabel("Observed RPM / Clean Quote Signal")
    axes[1].set_ylabel("Load Count (log scale)")
    axes[1].legend(frameon=False)
    _style_axis(axes[1])
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_data_quality_anomalies.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Temporal & market_index shift + weekly seasonality
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=180)
    tr_daily_mi = tr.groupby("date_dt")["market_index"].mean()
    va_daily_mi = va.groupby("date_dt")["market_index"].mean()
    axes[0].plot(tr_daily_mi.index, tr_daily_mi.values, color=TEAL, linewidth=1.4, label="Train (Jan–Oct)")
    axes[0].plot(va_daily_mi.index, va_daily_mi.values, color=CORAL, linewidth=1.6, label="Validation (Nov–Dec)")
    axes[0].set_title("Daily Mean market_index Trajectory (2025)", loc="left", fontweight="bold")
    axes[0].set_ylabel("market_index")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(frameon=False)
    _style_axis(axes[0])

    tr_clean["dow"] = tr_clean["date_dt"].dt.day_of_week
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_rpm = tr_clean.groupby("dow")["rpm"].mean()
    dow_mi = tr_clean.groupby("dow")["market_index"].mean()
    ax2 = axes[1].twinx()
    axes[1].bar(dow_names, dow_rpm.values, color=TEAL, alpha=0.75, width=0.55, label="Mean RPM ($/mi)")
    ax2.plot(dow_names, dow_mi.values, color=CORAL, marker="o", linewidth=2.0, label="Mean market_index")
    axes[1].set_ylim(2.05, 2.30)
    axes[1].set_title("Day-of-Week Seasonality (Clean Train)", loc="left", fontweight="bold")
    axes[1].set_ylabel("Mean Rate per Mile ($/mi)", color=TEAL)
    ax2.set_ylabel("Mean market_index", color=CORAL)
    _style_axis(axes[1])
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_temporal_and_market_index.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Unseen validation cities & internal geometry preservation
    tr_cities = set(tr["pickup"]).union(set(tr["delivery"]))
    va_cities = set(va["pickup"]).union(set(va["delivery"]))
    unseen_cities = sorted(va_cities - tr_cities)

    city_df = pd.concat(
        [
            va[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
            va[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
        ],
        ignore_index=True,
    ).drop_duplicates("city")
    city_df["is_unseen"] = city_df["city"].isin(unseen_cities)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=180)
    seen_df = city_df[~city_df["is_unseen"]]
    uns_df = city_df[city_df["is_unseen"]]
    axes[0].scatter(seen_df["lon"], seen_df["lat"], c=TEAL, s=36, alpha=0.85, label=f"Seen in Train ({len(seen_df)})")
    axes[0].scatter(uns_df["lon"], uns_df["lat"], c=CORAL, s=75, marker="^", label=f"Unseen in Val ({len(uns_df)})")
    for _, row in uns_df.iterrows():
        axes[0].annotate(row["city"], (row["lon"], row["lat"]), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=CORAL)
    axes[0].set_title("City Spatial Coverage: Train vs 8 Unseen Val Cities", loc="left", fontweight="bold")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    axes[0].legend(frameon=False)
    _style_axis(axes[0])

    sample = tr.sample(n=min(4000, len(tr)), random_state=42)
    axes[1].scatter(sample["hav_miles"], sample["distance"], s=6, alpha=0.35, color=TEAL)
    max_d = float(max(sample["hav_miles"].max(), sample["distance"].max()))
    axes[1].plot([0, max_d], [0, max_d * 1.18], color=CORAL, linestyle="--", linewidth=1.2, label="1.18x circuity")
    axes[1].set_title(f"Distance vs Haversine (r = {tr['distance'].corr(tr['hav_miles']):.5f})", loc="left", fontweight="bold")
    axes[1].set_xlabel("Haversine Distance (miles)")
    axes[1].set_ylabel("Reported Route Distance (miles)")
    axes[1].legend(frameon=False)
    _style_axis(axes[1])
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_unseen_cities_and_geometry.png", bbox_inches="tight")
    plt.close(fig)

    # Extra domain stats: weight effect, equipment RPM, holiday check
    equip_stats = tr_clean.groupby("equipment")["rpm"].agg(["count", "mean", "median", "std"]).round(4).to_dict("index")
    weight_corr = float(tr_clean.loc[tr_clean["weight"] > 0, "weight"].corr(tr_clean.loc[tr_clean["weight"] > 0, "rpm"]))
    lex_fw = tr_clean[(tr_clean["pickup"] == "Lexington") & (tr_clean["delivery"] == "Fort Wayne")]

    summary: dict[str, Any] = {
        "train_shape": list(train.shape),
        "val_shape": list(val.shape),
        "train_date_range": [str(tr["date"].min()), str(tr["date"].max())],
        "val_date_range": [str(va["date"].min()), str(va["date"].max())],
        "missing_counts_train": tr[["weight", "market_index"]].isna().sum().to_dict(),
        "missing_counts_val": va[["weight", "market_index"]].isna().sum().to_dict(),
        "negative_weight_counts": {
            "train": int((tr["weight"] <= 0).sum()),
            "val": int((va["weight"] <= 0).sum()),
        },
        "rpm_outlier_counts_train": {
            "rpm_lt_1": int((tr["rpm"] < 1.0).sum()),
            "rpm_gt_4_5": int((tr["rpm"] > 4.5).sum()),
            "clean_rows": int(len(tr_clean)),
        },
        "haversine_corr": {
            "train": round(float(tr["distance"].corr(tr["hav_miles"])), 6),
            "val": round(float(va["distance"].corr(va["hav_miles"])), 6),
            "train_circuity_gt_2": int((tr["circuity"] > 2.0).sum()),
            "val_circuity_gt_2": int((va["circuity"] > 2.0).sum()),
        },
        "unseen_cities_in_val": unseen_cities,
        "monthly_quote_signal": monthly_qs,
        "val_quote_signal": val_qs_stats,
        "equipment_rpm_clean": equip_stats,
        "clean_weight_rpm_corr": round(weight_corr, 4),
        "lexington_fort_wayne_train_count": int(len(lex_fw)),
        "lexington_fort_wayne_mean_rate": round(float(lex_fw["posted_rate"].mean()), 2) if len(lex_fw) else None,
        "lexington_fort_wayne_mean_rpm": round(float(lex_fw["rpm"].mean()), 4) if len(lex_fw) else None,
    }
    return summary


def main() -> None:
    train, val, _ = load_raw_datasets()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = generate_figures(train, val, FIGURES_DIR)
    out_json = REPORTS_DIR / "eda_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved EDA summary to {out_json}")
    print(f"Saved diagnostic figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
