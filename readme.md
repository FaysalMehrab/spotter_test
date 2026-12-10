# Freight Rate Prediction

Predict the price (`posted_rate`) of freight loads. The model is trained on January–October 2025 loads
and predicts the 12,000 loads from November–December 2025, plus a fixed December chart for one load
(Lexington → Fort Wayne, Dry Van, 360 mi, 32,000 lb).

**Result:** on a held-out Sep–Oct test (the same two-month forward horizon), predictions are off by about
**$41 per load (1.7%, R² 0.998)** on loads averaging about $2,360. Full write-up: `final_reports/Spotter_ML_Assessment_Report.pdf`
(LaTeX source: `final_reports/report.tex`).

## Quick start

Developed and tested on Python 3.14.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.experiments            # 1. compare models, pick the best    (~10 min)
python -m src.predict                # 2. train on all data, write the submission files
python score.py --predictions validation_predictions.csv \
                --december-predictions outputs/december_predictions.csv     # 3. official check + chart
```

That is all that is needed to reproduce the submission. Optional steps for the report and checks:

```bash
python -m src.eda                    # exploratory figures
python -m src.figures                # report figures + December uncertainty band
python scripts/build_report.py       # PDF report
python scripts/build_study_guide.py  # study guide + Loom script PDF
python scripts/build_report_tex.py   # LaTeX report (then: cd final_reports && pdflatex report.tex)
python -m pytest tests -v            # tests
```

## What you get

| File | What it is |
|---|---|
| `validation_predictions.csv` | The submission: `load_id,predicted_rate` for all 12,000 loads |
| `outputs/december_predictions.csv` | The 31 December predictions that `score.py` plots |
| `outputs/december_predictions_with_band.csv` | Same, plus a 90% range (my own addition) |
| `scorer_results/candidate_december.png` | The chart produced by the provided `score.py` |
| `final_reports/Spotter_ML_Assessment_Report.pdf` | Report: findings, validation design, results |
| `final_reports/cv_results.json` | Every validation number behind the report |
| `final_reports/Project_Study_Guide_and_Loom_Script.pdf` | Personal study guide, interview Q&A and the Loom script |

## How it works, in short

1. **Clean the data** (`src/cleaning.py`). Negative weights are flipped back, missing weights and
   `market_index` are filled using training data only, and about 1.4% of training prices that are clearly
   corrupted (rate per mile far too high or low) are dropped from training. Evaluation rows are never dropped.
2. **Build features** (`src/features.py`). Distance and route geometry from coordinates, equipment, weight, day of week.
   The model predicts *rate per mile* and multiplies by distance.
3. **Validate forward in time** (`src/experiments.py`). Each fold trains on earlier months and tests on the
   next one, plus a Sep–Oct fold that matches the Nov–Dec task. No random splits. Ten model setups are compared
   with one selection rule fixed in advance.
4. **Predict** (`src/predict.py`). The winning setup (an average of LightGBM, XGBoost, CatBoost and a
   linear+LightGBM hybrid) is retrained on all 48,000 labelled loads.

## Three deliberate choices

- **`quote_signal` is not used.** Its relationship to price flips sign in some months, is pure noise in August,
  and is noise in the validation file. It looks helpful in training but would mislead on the months that matter.
- **No calendar-of-year features.** With only Jan–Oct in training they make December look like January,
  the cheapest month.
- **`market_index` is not used.** It tracks price within a month but not across months, and it was the worst
  or no better option in out-of-time tests.

## Project layout

```
data/                  input CSVs (unchanged)
src/
  config.py            paths and shared helpers
  cleaning.py          data cleaning and outlier rule
  features.py          feature engineering
  validation.py        unseen-city folds and metrics helpers
  experiments.py       model comparison and selection (writes cv_results.json)
  predict.py           final training and submission files
  eda.py, figures.py   figures for the report
scripts/               report builders (PDF and LaTeX)
tests/                 basic checks (cleaning, no time leakage, output format)
final_reports/         report, figures, results, Loom script
outputs/, scorer_results/   generated predictions and chart
```

## Notes

- Results are deterministic (fixed seeds): rerunning gives an identical `validation_predictions.csv`.
- The scorer's own metric is computed by Spotter after submission, so the numbers above come from my
  forward-in-time validation, not from `score.py`.
- The main risk is the overall price level in Nov–Dec, which cannot be seen in the training data. The report
  discusses this in the limitations section.
