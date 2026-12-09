"""Shared paths and constants for the freight rate prediction pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "final_reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
SCORER_RESULTS_DIR = ROOT_DIR / "scorer_results"

TRAIN_PATH = DATA_DIR / "train-test.csv"
VAL_PATH = DATA_DIR / "validation.csv"
VAL_TEMPLATE_PATH = DATA_DIR / "validation-predictions-template.csv"
DECEMBER_INPUTS_PATH = DATA_DIR / "december-chart-inputs.csv"
VAL_PREDICTIONS_PATH = ROOT_DIR / "validation_predictions.csv"

RANDOM_SEED = 42
EARTH_RADIUS_MILES = 3958.8


def resolve_data_path(preferred: Path, fallback_name: str) -> Path:
    """Return preferred path if present, else fallback underscore/hyphen variant."""
    if preferred.is_file():
        return preferred
    alt = preferred.parent / fallback_name
    if alt.is_file():
        return alt
    return preferred


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in miles between lat/lon pairs."""
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2_r - lat1_r) / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin((lon2_r - lon1_r) / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
