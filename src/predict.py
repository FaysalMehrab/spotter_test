"""Refit the CV-selected configuration on all labelled data and write submission files."""

from __future__ import annotations

import json

import pandas as pd

from src.config import (
    DECEMBER_INPUTS_PATH, REPORTS_DIR, ROOT_DIR, TRAIN_PATH, VAL_PATH, VAL_PREDICTIONS_PATH,
    VAL_TEMPLATE_PATH, resolve_data_path,
)
from src.experiments import daily_mi_rel, fit_predict

DECEMBER_OUT = ROOT_DIR / "outputs" / "december_predictions.csv"


def main() -> None:
    cfg = json.loads((REPORTS_DIR / "cv_results.json").read_text())["best"]
    train = pd.read_csv(resolve_data_path(TRAIN_PATH, "train_test.csv"))
    val = pd.read_csv(resolve_data_path(VAL_PATH, "validation.csv"))
    dec = pd.read_csv(resolve_data_path(DECEMBER_INPUTS_PATH, "december_chart_inputs.csv"))
    template = pd.read_csv(resolve_data_path(VAL_TEMPLATE_PATH, "validation_predictions_template.csv"))
    rel_map = daily_mi_rel(train, val)

    pred, cte = fit_predict(train, val, rel_map, **cfg)
    out = pd.DataFrame({"load_id": val["load_id"].to_numpy(), "predicted_rate": pred.round(2)})
    out = template[["load_id"]].merge(out, on="load_id", how="left")
    assert len(out) == 12_000 and out["predicted_rate"].notna().all() and (out["predicted_rate"] > 0).all()
    out.to_csv(VAL_PREDICTIONS_PATH, index=False)

    dpred, _ = fit_predict(train, dec.drop(columns=["predicted_rate"]), rel_map, **cfg)
    dec["predicted_rate"] = dpred.round(2)
    DECEMBER_OUT.parent.mkdir(exist_ok=True)
    dec.to_csv(DECEMBER_OUT, index=False)
    print("config:", cfg)
    print(out["predicted_rate"].describe().round(1).to_dict())
    print(dec[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
