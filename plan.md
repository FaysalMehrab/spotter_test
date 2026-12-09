# Implementation Plan: Spotter Freight Rate Prediction Challenge (Lean Edition)

## Goal Description
Build a clean, reproducible, well-validated machine learning pipeline for the **Spotter Machine Learning Engineer Assessment** ([freight-rate-ml-assessment-1-.pdf](file:///c:/Users/User/Desktop/Spotter/freight-rate-ml-assessment-1-.pdf), [readme.md](file:///c:/Users/User/Desktop/Spotter/readme.md)) that:
1. Audits, cleans, and models 48,000 historical freight loads ([train-test.csv](file:///c:/Users/User/Desktop/Spotter/data/train-test.csv), `2025-01-01` to `2025-10-31`) using leakage-free **Out-of-Time (OOT)** and **Unseen-City** validation.
2. Predicts all 12,000 strictly future loads ([validation.csv](file:///c:/Users/User/Desktop/Spotter/data/validation.csv), `2025-11-01` to `2025-12-31`) into `validation_predictions.csv`.
3. Predicts December 2025 daily rates for the fixed Lexington -> Fort Wayne Dry Van lane ([december-chart-inputs.csv](file:///c:/Users/User/Desktop/Spotter/data/december-chart-inputs.csv)) and passes all checks in [score.py](file:///c:/Users/User/Desktop/Spotter/score.py) to produce `scorer_results/candidate_december.png`.
4. Delivers a GitHub-ready codebase, concise PDF report (`reports/Spotter_ML_Assessment_Report.pdf`), and a 2–3 minute Loom walkthrough script (`reports/LOOM_SCRIPT.md`).

### Verified Data Findings (Read-Only Audit)

| Finding | Verified Evidence | Design Decision |
| :--- | :--- | :--- |
| **1. Strict Out-of-Time Shift** | `train-test.csv` spans `2025-01-01`–`2025-10-31`; `validation.csv` spans `2025-11-01`–`2025-12-31`. Seasonal `market_index` averages `1.056` in train vs `0.919` (Nov) and `0.935` (Dec) in validation. | Use **Out-of-Time CV** (Jan–Aug -> Sep–Oct main holdout + expanding monthly folds) instead of random K-Fold, and exclude raw monotonic date splits so December predictions extrapolate cleanly. |
| **2. `quote_signal` Regime Trap** | `corr(posted_rate/distance, quote_signal)` is `+0.97..+0.996` in Jan–Mar/Jun/Sep, **`-0.98..-0.994`** (inverted as `~4.15 - rpm`) in Apr/May/Jul/Oct, and **`-0.021` (noise)** in Aug. In `validation.csv`, `corr(quote_signal, log(distance))` is `~0.01` with flat `~2.05` equipment means, and it is absent from `december-chart-inputs.csv`. | Prove this quantitatively via an explicit **with vs without `quote_signal` OOT ablation**, and **exclude `quote_signal`** from the final model. |
| **3. 8 Unseen Validation Cities** | `train-test.csv` has 64 unique cities; `validation.csv` has 72 (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego` never appear in train). | Rely on **spatial coordinates (`lat`, `lon`, `haversine`, `bearing`)** rather than fragile city-ID splits, and verify generalization via an **Unseen-City Group Holdout**. |
| **4. Internal Geometry Preserved** | Although city coordinates are synthetic/shifted from real maps, `corr(distance, haversine)` is **`0.999535`** (train) and **`0.999540`** (val), with only 22/48,000 train and 16/12,000 val rows having `distance/haversine > 2.0` (mostly `distance = 70.0` floor). | Use coordinate-based `haversine`, `circuity`, `dlat/dlon`, and `bearing` directly in tree/linear models without extra clustering complexity. |
| **5. Verified Data Corruptions** | • **Sign-flipped `weight`**: 292 train & 145 val rows have `weight <= 0` (`-47,500` to `-5,000`), mirroring positive weights (`5,000`–`47,500`, median `31,494`) + missing `weight` (300 train, 165 val).<br>• **Target corruptions**: On clean `quote_signal` months, 98% of `rpm / quote_signal` falls in `[0.972, 1.031]`, while ~1.4% are scaled `0.18x–0.42x` or `2.25x–5.10x`.<br>• **Missing `market_index`**: 374 train, 249 val (`std ~ 0.025` within day). | Clean `abs(weight)` + `weight_was_negative` / `weight_was_missing` flags; impute `market_index` by same-day median + missing flag; benchmark Huber loss / robust outlier handling in OOT CV against raw and clean metrics. |

---

## User Review Required

> [!IMPORTANT]
> **1. December Chart `market_index` Strategy (Compare in CV, Default to Empirical Winner)**
> `december-chart-inputs.csv` omits `market_index` and `lat/lon`, whereas `validation.csv` is an input file (no labels) containing daily `market_index` for `2025-12-01`–`2025-12-31`:
> - `lat/lon`: Deterministically filled from the verified 1-to-1 city coordinate table (`Lexington` and `Fort Wayne` both appear in `train-test.csv`).
> - `market_index`: We will compare **using observed daily mean `market_index` from `validation.csv` (Option B)** vs **a dedicated no-`market_index` model** on OOT CV (Sep–Oct), use whichever scores better and behaves more reliably, and clearly document the choice in the report.

> [!NOTE]
> **2. File Naming & Dependencies**
> - Keep `data/` filenames (`train-test.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv`) and [score.py](file:///c:/Users/User/Desktop/Spotter/score.py) unmodified.
> - Update [requirements.txt](file:///c:/Users/User/Desktop/Spotter/requirements.txt) to include the lean runtime dependencies (`scikit-learn`, `lightgbm`, `pytest`, `reportlab` alongside `matplotlib`, `numpy`, `pandas`), all verified to have prebuilt Python 3.15 wheels in `.spotter_env`.

---

## Proposed Changes

### Pipeline Overview

```mermaid
flowchart LR
    A["data/train-test.csv"] --> B["Deterministic Cleaning (cleaning.py)"]
    V["data/validation.csv"] --> B
    D["data/december-chart-inputs.csv"] --> B
    B --> C["Rate-per-Mile Features without quote_signal (features.py)"]
    C --> E["OOT CV (Sep-Oct + Rolling) & Unseen-City Check"]
    E --> F["Ridge Baseline + LightGBM (Huber / L2)"]
    F --> G["validation_predictions.csv"]
    F --> H["data/december-chart-inputs.csv"]
    G --> I["score.py -> scorer_results/candidate_december.png"]
    H --> I
```

---

### Component 1: EDA & Data-Quality Diagnostics
#### [NEW] [eda.py](file:///c:/Users/User/Desktop/Spotter/src/eda.py)
- Generate concise quantitative summaries and diagnostic plots saved to `reports/figures/`:
  1. `fig1_quote_signal_trap.png`: Monthly correlation & MAE between `rpm` and `quote_signal` (showing `+0.99`, `-0.99` inversion, Aug noise, and Nov–Dec noise).
  2. `fig2_data_quality_anomalies.png`: Negative `weight` mirror distribution, ~1.4% target outlier multipliers, and `distance = 70` floor.
  3. `fig3_temporal_and_market_index.png`: Monthly `rpm` and `market_index` trajectories (Jan–Dec) plus 7-day weekly seasonality.
  4. `fig4_unseen_cities_and_geometry.png`: `distance` vs `haversine` (`r = 0.9995`) and spatial map of train vs 8 unseen validation cities.

---

### Component 2: Deterministic Cleaning & Feature Engineering
#### [NEW] [cleaning.py](file:///c:/Users/User/Desktop/Spotter/src/cleaning.py)
- **`clean_loads(df, equip_weight_medians=None, city_coords=None)`**:
  - Normalize strings (`pickup`, `delivery`, `equipment`) and parse `date`.
  - Add `weight_was_negative`, `weight_was_missing`, convert `weight = weight.abs()`, and impute missing `weight` using training-fold `equipment` medians.
  - Add `market_index_was_missing` and impute missing `market_index` via same-date median (falling back to overall training median if an entire date were missing).
  - Enrich missing `pickup_lat/lon`, `delivery_lat/lon` (for `december-chart-inputs.csv`) from the deterministic city coordinate map.
- **`flag_target_outliers(df)`** *(training-fold only)*:
  - Flag ~1.4% extreme `rpm` corruptions (`rpm < 1.0` or residual outside robust bounds) to compare clean/Huber training vs raw training in OOT CV.

#### [NEW] [features.py](file:///c:/Users/User/Desktop/Spotter/src/features.py)
- Target: **`rate_per_mile = posted_rate / distance`** (predictions multiplied back by `distance` to produce `posted_rate`, with comparison against direct `posted_rate` and `log(posted_rate)`).
- Features (with `include_quote_signal: bool = False` toggle for ablation):
  - **Distance & Geometry**: `distance`, `log_distance`, `inv_distance` (`1 / distance`), `haversine_miles`, `circuity`, `is_min_distance_floor`, `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `dlat`, `dlon`, `abs_dlat`, `abs_dlon`, `bearing_sin`, `bearing_cos`.
  - **Load**: `equipment` (one-hot / categorical), `weight`, `weight_was_negative`, `weight_was_missing`.
  - **Macro**: `market_index`, `market_index_was_missing` (plus a toggle to train/evaluate the no-`market_index` variant for the December comparison).
  - **Extrapolatable Calendar**: `dow`, `dow_sin`, `dow_cos`, `is_weekend`, annual Fourier terms (`doy_sin_1`, `doy_cos_1`, `doy_sin_2`, `doy_cos_2`), `dom_sin`, `dom_cos`, and US holiday proximity flags (no raw `date` ordinal in tree splits).

---

### Component 3: Temporal & Spatial Validation
#### [NEW] [validation.py](file:///c:/Users/User/Desktop/Spotter/src/validation.py)
- **Main Holdout**: Train `2025-01-01`–`2025-08-31` -> Validate `2025-09-01`–`2025-10-31` (exact 2-month OOT horizon matching Nov–Dec).
- **Expanding Monthly OOT Folds**: Train Jan–May -> Jun; Jan–Jun -> Jul; Jan–Jul -> Aug *(broken `quote_signal` test)*; Jan–Aug -> Sep; Jan–Sep -> Oct.
- **Unseen-City Holdout**: GroupKFold holding out ~8 cities per fold to quantify accuracy on unseen origin/destination cities.
- Track RMSE, MAE, MAPE, and $R^2$ on `posted_rate` (both all-row and outlier-clean metrics).

---

### Component 4: Lean Modeling & Ablations
#### [NEW] [train.py](file:///c:/Users/User/Desktop/Spotter/src/train.py)
- **Model 1 — Ridge Regression Baseline**: Standardized spline/log-distance, `1/distance`, `equipment`, `weight`, `market_index`, and cyclical/holiday features.
- **Model 2 — LightGBM Regressor**: Regularized LightGBM predicting `rate_per_mile`, benchmarking L2 vs Huber loss and clean vs full training rows on OOT CV. *(Only add CatBoost if a quick benchmark shows clear OOT improvement over LightGBM alone.)*
- **Required Ablations Logged to `reports/cv_results.json`**:
  1. LightGBM **with `quote_signal`** vs **without `quote_signal`** (demonstrating collapse on Aug/Apr/May/Jul/Oct).
  2. `market_index` vs **no-`market_index`** model on Sep–Oct OOT CV (guiding the December chart inference choice).
  3. Final refit on all 48,000 rows (`2025-01-01`–`2025-10-31`) using the CV-selected configuration.

---

### Component 5: Prediction, Verification & Tests
#### [NEW] [predict.py](file:///c:/Users/User/Desktop/Spotter/src/predict.py)
- Generate `validation_predictions.csv` matching `data/validation-predictions-template.csv` (`12,000` rows, `load_id,predicted_rate`).
- Populate `predicted_rate` in `data/december-chart-inputs.csv` (`31` rows, `2025-12-01`–`2025-12-31`).
- Run [score.py](file:///c:/Users/User/Desktop/Spotter/score.py) to validate both files and generate `scorer_results/candidate_december.png`.

#### [NEW] [test_pipeline.py](file:///c:/Users/User/Desktop/Spotter/tests/test_pipeline.py)
- Lean `pytest` suite verifying:
  - Weight sign-flip cleaning and zero-leakage training-fold imputation.
  - Exclusion of `quote_signal` and absence of raw monotonic date features.
  - Strict temporal separation (`max(train_date) < min(val_date)`) in OOT splits.
  - Unseen cities produce finite, positive predictions.
  - Output CSV schema, row counts, and non-constant December chart variation.

---

### Component 6: Submission Deliverables
#### [NEW] [build_report.py](file:///c:/Users/User/Desktop/Spotter/scripts/build_report.py)
- Build `reports/Spotter_ML_Assessment_Report.pdf` via `reportlab` covering:
  - Data-quality findings (`quote_signal` trap, negative weights, ~1.4% target corruptions, `distance=70` floor, unseen cities).
  - Temporal + unseen-city validation design and CV/ablation benchmark table.
  - Model choice (`rate_per_mile` + LightGBM vs Ridge baseline) and December `market_index` handling.
  - Embedded `scorer_results/candidate_december.png` and diagnostic plots.

#### [MODIFY] [readme.md](file:///c:/Users/User/Desktop/Spotter/readme.md)
- Document clean environment setup, training, prediction, testing, and exact `score.py` command.

#### [NEW] [LOOM_SCRIPT.md](file:///c:/Users/User/Desktop/Spotter/reports/LOOM_SCRIPT.md)
- Focused 2.5-minute Loom presentation script covering all 5 required assessment bullets.

---

## Verification Plan

### Automated Tests
1. Run `pytest`:
   ```powershell
   .\.spotter_env\Scripts\python.exe -m pytest tests/ -v
   ```
2. Run the full pipeline (EDA -> train/CV -> predict):
   ```powershell
   .\.spotter_env\Scripts\python.exe -m src.eda
   .\.spotter_env\Scripts\python.exe -m src.train
   .\.spotter_env\Scripts\python.exe -m src.predict
   ```
3. Run Spotter's unmodified scorer:
   ```powershell
   .\.spotter_env\Scripts\python.exe score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
   ```

### Manual Verification
1. Inspect `scorer_results/candidate_december.png` to confirm realistic weekly periodicity and sensible Lexington -> Fort Wayne 360-mile Dry Van pricing.
2. Inspect `reports/Spotter_ML_Assessment_Report.pdf` visually to verify clean formatting and legible charts.
