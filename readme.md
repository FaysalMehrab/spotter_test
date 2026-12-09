# Freight Rate Prediction Challenge

Predicts load `posted_rate` for the 12,000 Nov–Dec 2025 loads in `data/validation.csv`, plus the fixed
December Lexington -> Fort Wayne (Dry Van, 360 mi, 32,000 lb) chart.

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.eda            # diagnostics -> reports/figures, reports/eda_summary.json
python -m src.experiments    # model selection -> reports/cv_results.json (a few minutes)
python -m src.predict        # -> validation_predictions.csv, outputs/december_predictions.csv
python score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv
python scripts/build_report.py   # -> reports/Spotter_ML_Assessment_Report.pdf
python -m pytest tests -v
```

## Approach (details in the report)
- Target: rate per mile (`posted_rate / distance`), multiplied back by distance.
- Cleaning: sign-flipped/missing `weight` fixed with flags; missing `market_index` imputed by same-day median; ~1.4% corrupted
  targets removed from training only (robust MAD rule on log rate-per-mile, fit inside each training fold).
- Excluded `quote_signal`: its relationship to rate flips sign by month, is noise in Aug and in validation.
- Validation: strictly out-of-time folds (Jun–Oct monthly, plus Sep–Oct holdout) and unseen-city group folds.
  No random K-fold, no raw date or annual-cycle features (they cannot extrapolate to Nov–Dec).
- Model: LightGBM on geometry, equipment, weight and day-of-week; chosen over a log-linear baseline by CV.
  `market_index` was tested (raw, relative, none) and left out because it did not improve out-of-time error.
