# Plan: Spotter Freight Rate Challenge (revised after code + data audit)

Deliverables (from the contest PDF): GitHub repo (code, deps, run instructions); `validation_predictions.csv` (`load_id,predicted_rate`, 12,000 rows); PDF report (validation/split approach + `candidate_december.png` from `score.py`); 2–3 min Loom (camera on).

Environment: Linux, `.venv`, Python 3.14. Data files are hyphenated (`data/train-test.csv`, `data/validation.csv`, `data/validation-predictions-template.csv`, `data/december-chart-inputs.csv`). `src/config.py::resolve_data_path` tolerates underscore names.

## Verified facts (checked against data)
- Train Jan 1–Oct 31 (48k), validation Nov 1–Dec 31 (12k). 8 validation cities unseen in train; 1,447 val rows (12%) touch them. City coords are 1-to-1.
- Corruption: ~1.4% of targets (rpm < 1.2 or > 4.5), steady by month; `identify_clean_target_mask` removes 677 vs 670 truly bad. Negative weights 292/145 (train/val), missing weight 300/165, missing market_index 374/249.
- `quote_signal`: tracks rpm in some months, inverted in Apr/May/Jul/Oct, noise in Aug, noise in validation (corr with log distance 0.01). Not in the December file. It is excluded from the final model.
- Rate level: rpm falls with distance (corr -0.79 with log distance) and differs by equipment. Within a month, daily `market_index` tracks rate closely (corr 0.85–0.98, slope ~0.12 in log rate). Across months there is also a slow level drift that market_index does not explain. This unobservable Nov–Dec level is the dominant error source.
- Dec lane (Lexington -> Fort Wayne, Dry Van) actual means: Sep $869, Oct $851.

## Audit findings that change the plan
1. Calendar features (`doy_*`, `dom_*`, holiday flags) cannot extrapolate: December maps to January, the lowest-rate month. December lane prediction mean was $793 with them vs $812–825 without (Sep/Oct actual $851–869). Keep day-of-week only.
2. `market_index` is unresolved. Fold results conflict (no-MI wins Aug/Sep/Oct and Sep–Oct; MI wins Jun/Jul). Decide by fold average, weighting Sep–Oct most.
3. The `quote_signal` evidence is mixed in-fold (helps Sep, Jul; hurts Jun, Aug, Oct). Justify exclusion by distribution shift (validation looks like the Aug noise regime; Aug fold RMSE 131 vs 45), not by "collapse".
4. Ridge baseline is bad (clean RMSE 176 on Sep–Oct). Use a log-linear rpm model instead (clean MAE ~60 vs LightGBM ~42).
5. `train.py` is too slow (33 min) and selects its config on the same Sep–Oct set it reports.
6. Repo hygiene: `.gitignore` excluded `final_reports/`; readme/requirements had wrong filenames and duplicates.
7. Scorer metric is hidden and validation labels likely hold the same corruption. Optimise for clean-row error; report raw and clean metrics.

## Steps
1. **Features** — remove calendar Fourier/holiday features; keep `dow`/`is_weekend`. Move `haversine_miles` out of `eda.py`.
2. **Model selection experiment** (`src/experiments.py`, writes `final_reports/cv_results.json`) over folds Jun, Jul, Aug, Sep, Oct and Sep–Oct:
   - market_index variants: none, raw, relative to trailing mean
   - training window: all history vs last 3 months
   - models: log-linear rpm baseline vs a small LightGBM (≤2–3 configs, ~300 trees)
   - plus quote_signal ablation and unseen-city GroupKFold for the chosen config
   - choose by fold average, Sep–Oct weighted most; no tuning on the reported holdout.
3. **`src/predict.py`** — refit the chosen config on all 48k rows, write `validation_predictions.csv`, and write December predictions to `outputs/december_predictions.csv` (the input file stays untouched). If market_index wins, fill December from the daily means in `validation.csv`. Run `score.py` with hyphenated paths.
4. **Hygiene** — `.gitignore` (ignore `artifacts/`, `.venv`, caches; track `final_reports/`), dedupe `requirements.txt`, rewrite `readme.md`, add `tests/test_pipeline.py` (cleaning, temporal split, schema, positive finite predictions).
5. **Report + Loom** — `scripts/build_report.py` (reportlab PDF: findings, split design, fold table, December chart) and `final_reports/Project_Study_Guide_and_Loom_Script.pdf`. The Loom recording is done by the user.

## Verification
```bash
.venv/bin/python -m pytest tests/ -v
.venv/bin/python -m src.experiments
.venv/bin/python -m src.predict
.venv/bin/python score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv
```
Check: 12,000 rows, all positive; chart December mean in the plausible $830–870 range with mild weekly pattern.
