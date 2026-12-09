import numpy as np
import pandas as pd

from src.cleaning import clean_loads, fit_cleaning_artifacts, identify_clean_target_mask
from src.config import VAL_PREDICTIONS_PATH, ROOT_DIR
from src.experiments import _month_folds
from src.features import build_feature_matrix


def _toy():
    return pd.DataFrame({
        "pickup": ["A", "B"], "delivery": ["B", "A"], "pickup_lat": [30.0, 35.0], "pickup_lon": [-90.0, -80.0],
        "delivery_lat": [35.0, 30.0], "delivery_lon": [-80.0, -90.0], "distance": [500.0, 500.0],
        "equipment": ["Dry Van", "Reefer"], "weight": [-30000.0, np.nan], "date": ["2025-03-01", "2025-03-01"],
        "market_index": [1.0, np.nan], "quote_signal": [2.0, 2.0], "posted_rate": [1000.0, 1100.0],
    })


def test_weight_and_market_index_cleaning():
    df = _toy()
    c = clean_loads(df, fit_cleaning_artifacts(df))
    assert c["weight"].iloc[0] == 30000.0 and c["weight_was_negative"].iloc[0] == 1
    assert c["weight_was_missing"].iloc[1] == 1 and c["weight"].iloc[1] > 0
    assert c["market_index"].notna().all()


def test_features_exclude_quote_signal_and_raw_dates():
    df = _toy()
    X = build_feature_matrix(clean_loads(df, fit_cleaning_artifacts(df)))
    assert "quote_signal" not in X and not any(c.startswith(("doy_", "dom_", "date")) for c in X)


def test_oot_folds_are_strictly_temporal():
    dates = pd.date_range("2025-01-01", "2025-10-31").strftime("%Y-%m-%d")
    df = pd.DataFrame({"date": np.tile(dates, 3)})
    for f in _month_folds(df):
        assert df["date"].iloc[f.train_idx].max() < df["date"].iloc[f.val_idx].min()


def test_submission_schema():
    p = pd.read_csv(VAL_PREDICTIONS_PATH)
    t = pd.read_csv(ROOT_DIR / "data" / "validation-predictions-template.csv")
    assert list(p.columns) == ["load_id", "predicted_rate"] and len(p) == 12000
    assert (p["load_id"] == t["load_id"]).all() and (p["predicted_rate"] > 0).all()
    d = pd.read_csv(ROOT_DIR / "outputs" / "december_predictions.csv")
    assert len(d) == 31 and d["predicted_rate"].nunique() > 1
