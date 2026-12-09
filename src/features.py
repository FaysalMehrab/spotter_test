"""Feature engineering for freight rate-per-mile prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.eda import haversine_miles

EQUIPMENT_CATEGORIES = ("Dry Van", "Flatbed", "Reefer")

US_FREIGHT_HOLIDAYS_2025 = pd.to_datetime(
    [
        "2025-01-01",  # New Year's Day
        "2025-05-26",  # Memorial Day
        "2025-07-04",  # Independence Day
        "2025-09-01",  # Labor Day
        "2025-11-27",  # Thanksgiving
        "2025-12-25",  # Christmas Day
    ]
)


def _min_days_to_holiday(dates: pd.Series) -> np.ndarray:
    """Compute unsigned day distance to the nearest major US freight holiday."""
    d_days = dates.to_numpy(dtype="datetime64[D]").astype(np.int64)[:, None]
    h_days = US_FREIGHT_HOLIDAYS_2025.to_numpy(dtype="datetime64[D]").astype(np.int64)[None, :]
    return np.min(np.abs(d_days - h_days), axis=1)


def build_feature_matrix(
    df: pd.DataFrame,
    include_quote_signal: bool = False,
    include_market_index: bool = True,
) -> pd.DataFrame:
    """Build deterministic, extrapolatable features without raw date ordinals or city IDs."""
    feat = pd.DataFrame(index=df.index)

    # Distance & fixed-cost decay features
    dist = np.clip(df["distance"].to_numpy(dtype=float), 1.0, None)
    feat["distance"] = dist
    feat["log_distance"] = np.log(dist)
    feat["inv_distance"] = 1.0 / dist
    feat["sqrt_distance"] = np.sqrt(dist)
    feat["is_min_distance_floor"] = (dist <= 70.5).astype(np.float64)

    # Spatial coordinates & geometry (generalizes to unseen validation cities)
    p_lat = df["pickup_lat"].to_numpy(dtype=float)
    p_lon = df["pickup_lon"].to_numpy(dtype=float)
    d_lat = df["delivery_lat"].to_numpy(dtype=float)
    d_lon = df["delivery_lon"].to_numpy(dtype=float)

    hav = haversine_miles(p_lat, p_lon, d_lat, d_lon)
    feat["haversine_miles"] = hav
    feat["circuity"] = dist / np.maximum(hav, 1.0)
    feat["pickup_lat"] = p_lat
    feat["pickup_lon"] = p_lon
    feat["delivery_lat"] = d_lat
    feat["delivery_lon"] = d_lon
    feat["dlat"] = d_lat - p_lat
    feat["dlon"] = d_lon - p_lon
    feat["abs_dlat"] = np.abs(feat["dlat"])
    feat["abs_dlon"] = np.abs(feat["dlon"])
    feat["midpoint_lat"] = 0.5 * (p_lat + d_lat)
    feat["midpoint_lon"] = 0.5 * (p_lon + d_lon)

    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [p_lat, p_lon, d_lat, d_lon])
    dlon_r = lon2_r - lon1_r
    y_b = np.sin(dlon_r) * np.cos(lat2_r)
    x_b = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon_r)
    bearing = np.arctan2(y_b, x_b)
    feat["bearing_sin"] = np.sin(bearing)
    feat["bearing_cos"] = np.cos(bearing)

    # Load & equipment features
    for eq in EQUIPMENT_CATEGORIES:
        col = f"eq_{eq.lower().replace(' ', '_')}"
        feat[col] = (df["equipment"] == eq).astype(np.float64)

    weight = df["weight"].to_numpy(dtype=float)
    feat["weight"] = weight
    feat["weight_k"] = weight / 1000.0
    feat["weight_was_negative"] = df["weight_was_negative"].to_numpy(dtype=float)
    feat["weight_was_missing"] = df["weight_was_missing"].to_numpy(dtype=float)

    # Macro market index (optional for December ablation)
    if include_market_index:
        feat["market_index"] = df["market_index"].to_numpy(dtype=float)
        feat["market_index_was_missing"] = df["market_index_was_missing"].to_numpy(dtype=float)

    # Cyclical & holiday calendar features (never raw date ordinal, enabling smooth Dec extrapolation)
    dates = pd.to_datetime(df["date_dt"])
    dow = dates.dt.day_of_week.to_numpy(dtype=float)
    doy = dates.dt.day_of_year.to_numpy(dtype=float)
    dom = dates.dt.day.to_numpy(dtype=float)
    days_in_month = dates.dt.days_in_month.to_numpy(dtype=float)

    feat["dow"] = dow
    feat["is_weekend"] = (dow >= 5).astype(np.float64)
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    feat["doy_sin_1"] = np.sin(2.0 * np.pi * doy / 365.25)
    feat["doy_cos_1"] = np.cos(2.0 * np.pi * doy / 365.25)
    feat["doy_sin_2"] = np.sin(4.0 * np.pi * doy / 365.25)
    feat["doy_cos_2"] = np.cos(4.0 * np.pi * doy / 365.25)

    dom_phase = 2.0 * np.pi * (dom - 1.0) / days_in_month
    feat["dom_sin"] = np.sin(dom_phase)
    feat["dom_cos"] = np.cos(dom_phase)

    dist_holiday = _min_days_to_holiday(dates)
    feat["days_to_holiday"] = np.clip(dist_holiday, 0, 14).astype(np.float64)
    feat["is_holiday_window"] = (dist_holiday <= 2).astype(np.float64)

    if include_quote_signal and "quote_signal" in df.columns:
        feat["quote_signal"] = df["quote_signal"].to_numpy(dtype=float)

    return feat
