"""Shared paths and constants for the freight rate prediction pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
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
