"""Deterministic data cleaning and imputation with zero target leakage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CleaningArtifacts:
    """Statistics learned strictly from a training split for deterministic cleaning."""

    equip_weight_medians: dict[str, float]
    global_weight_median: float
    global_market_index_median: float
    city_coords: dict[str, tuple[float, float]]


def build_city_coord_map(*frames: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Build deterministic city -> (lat, lon) mapping from dataframes with coordinates."""
    parts: list[pd.DataFrame] = []
    for df in frames:
        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(df.columns):
            parts.append(
                df[["pickup", "pickup_lat", "pickup_lon"]].rename(
                    columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
                )
            )
        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(df.columns):
            parts.append(
                df[["delivery", "delivery_lat", "delivery_lon"]].rename(
                    columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
                )
            )
    if not parts:
        return {}
    all_cities = pd.concat(parts, ignore_index=True).dropna(subset=["city", "lat", "lon"])
    grouped = all_cities.groupby("city")[["lat", "lon"]].median()
    return {str(city): (float(row["lat"]), float(row["lon"])) for city, row in grouped.iterrows()}


def fit_cleaning_artifacts(train_df: pd.DataFrame) -> CleaningArtifacts:
    """Learn imputation medians and city coordinates strictly from training data."""
    pos_weights = train_df.loc[train_df["weight"].notna(), "weight"].abs()
    global_w = float(pos_weights.median()) if len(pos_weights) else 31_000.0

    tmp = train_df[["equipment", "weight"]].copy()
    tmp["abs_weight"] = tmp["weight"].abs()
    equip_med = tmp.groupby("equipment")["abs_weight"].median().dropna().to_dict()
    equip_weight_medians = {str(k): float(v) for k, v in equip_med.items()}

    mi_med = float(train_df["market_index"].median()) if "market_index" in train_df.columns else 1.0
    city_coords = build_city_coord_map(train_df)
    return CleaningArtifacts(
        equip_weight_medians=equip_weight_medians,
        global_weight_median=global_w,
        global_market_index_median=mi_med,
        city_coords=city_coords,
    )


def _enrich_coordinates(out: pd.DataFrame, city_coords: Mapping[str, tuple[float, float]]) -> None:
    """Populate missing lat/lon columns deterministically from city coordinates."""
    for side in ("pickup", "delivery"):
        lat_col = f"{side}_lat"
        lon_col = f"{side}_lon"
        if lat_col not in out.columns:
            out[lat_col] = out[side].map(lambda c: city_coords.get(c, (np.nan, np.nan))[0])
        if lon_col not in out.columns:
            out[lon_col] = out[side].map(lambda c: city_coords.get(c, (np.nan, np.nan))[1])


def clean_loads(
    df: pd.DataFrame,
    artifacts: CleaningArtifacts,
    daily_market_index_override: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Apply deterministic cleaning to train, validation, or December input frames."""
    out = df.copy()
    for col in ("pickup", "delivery", "equipment"):
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip()

    out["date_str"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out["date_dt"] = pd.to_datetime(out["date_str"])

    # Weight cleaning: flag anomalies, flip verified negative sign corruptions, impute by equipment
    raw_weight = pd.to_numeric(out["weight"], errors="coerce")
    out["weight_was_negative"] = (raw_weight <= 0).fillna(False).astype(np.int8)
    out["weight_was_missing"] = raw_weight.isna().astype(np.int8)
    cleaned_weight = raw_weight.abs()
    fallback_w = out["equipment"].map(artifacts.equip_weight_medians).fillna(artifacts.global_weight_median)
    out["weight"] = cleaned_weight.fillna(fallback_w).astype(float)

    # Market index cleaning: impute missing values with same-date median (macro daily signal)
    if "market_index" in out.columns:
        raw_mi = pd.to_numeric(out["market_index"], errors="coerce")
        out["market_index_was_missing"] = raw_mi.isna().astype(np.int8)
        same_day_med = out.groupby("date_str")["market_index"].transform("median")
        out["market_index"] = raw_mi.fillna(same_day_med).fillna(artifacts.global_market_index_median).astype(float)
    elif daily_market_index_override is not None:
        mapped_mi = out["date_str"].map(daily_market_index_override)
        out["market_index_was_missing"] = mapped_mi.isna().astype(np.int8)
        out["market_index"] = mapped_mi.fillna(artifacts.global_market_index_median).astype(float)
    else:
        out["market_index_was_missing"] = np.ones(len(out), dtype=np.int8)
        out["market_index"] = float(artifacts.global_market_index_median)

    _enrich_coordinates(out, artifacts.city_coords)
    return out


def identify_clean_target_mask(train_df: pd.DataFrame, z_thresh: float = 4.5) -> pd.Series:
    """Flag non-corrupted training rows using robust MAD bounds on log(rpm) per equipment."""
    rpm = train_df["posted_rate"] / train_df["distance"]
    # Account for short-haul fixed cost effect by regressing log(rpm) roughly on equipment + log(distance)
    log_rpm = np.log(np.clip(rpm.to_numpy(), 1e-3, None))
    log_d = np.log(np.clip(train_df["distance"].to_numpy(), 1.0, None))

    keep = np.ones(len(train_df), dtype=bool)
    for eq in train_df["equipment"].unique():
        mask = (train_df["equipment"] == eq).to_numpy()
        x = log_d[mask]
        y = log_rpm[mask]
        # Robust linear trend via quantile/median fit using polyfit on trimmed middle 90%
        lo, hi = np.quantile(y, [0.05, 0.95])
        mid = (y >= lo) & (y <= hi)
        slope, intercept = np.polyfit(x[mid], y[mid], deg=1)
        resid = y - (slope * x + intercept)
        med = np.median(resid)
        mad = np.median(np.abs(resid - med)) * 1.4826
        mad = max(mad, 1e-4)
        keep[mask] = np.abs(resid - med) <= z_thresh * mad
    return pd.Series(keep, index=train_df.index)
