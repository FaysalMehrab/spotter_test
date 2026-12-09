"""Build the PDF report from final_reports/cv_results.json, figures and the scorer chart.
Run order: src.experiments -> src.predict -> score.py -> src.figures -> this script."""
import json
from pathlib import Path

import pandas as pd
from PIL import Image as PI
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "final_reports"
F = R / "figures"
cv = json.loads((R / "cv_results.json").read_text())
band = json.loads((R / "december_band.json").read_text())
dec = pd.read_csv(ROOT / "outputs" / "december_predictions_with_band.csv")

ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14, spaceAfter=6)
cap = ParagraphStyle("c", parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#455A60"))
h = ParagraphStyle("h", parent=ss["Heading2"], spaceBefore=10, spaceAfter=4)
P = lambda t: Paragraph(t, body)
H = lambda t: Paragraph(t, h)
C = lambda t: Paragraph(t, cap)


def tbl(rows, widths=None):
    small = ParagraphStyle("t", parent=body, fontSize=8.5, leading=10.5, spaceAfter=0)
    rows = [[Paragraph(str(c), small) for c in r] for r in rows]
    t = Table(rows, hAlign="LEFT", colWidths=widths)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .3, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6EEF0"))]))
    return t


def fig(path, caption, width=470):
    w, hgt = PI.open(path).size
    return KeepTogether([Image(str(path), width=width, height=width * hgt / w), C(caption), Spacer(1, 4)])


def g(model, mi="none", win="all"):
    return next(x for x in cv["grid"] if x["model"] == model and x["mi_mode"] == mi and x["window"] == win)


best = g(cv["best"]["model"], cv["best"]["mi_mode"], cv["best"]["window"])
lgbm = g("lgbm")
qs = cv["quote_signal_ablation"]["with_quote_signal"]
uc = sum(u["clean_mae"] for u in cv["unseen_city"]) / len(cv["unseen_city"])
so = best["folds"]["sep_oct"]
mean_pred = dec.predicted_rate.mean()
lo, hi = dec.lower_90.min(), dec.upper_90.max()

s = [Paragraph("Freight Rate Prediction - Approach and Validation", ss["Title"])]

s += [H("Summary"), P(
    f"I predict the posted rate of 12,000 November-December loads from January-October data. On a held-out Sep-Oct test, which has the same two-month "
    f"horizon, the final model misses by about <b>${so['clean_mae']:.0f} per load ({so['clean_mape']:.1f}%, R-squared {so['clean_r2']:.3f})</b> on loads averaging about $2,360. "
    "The main things that mattered were (1) validating strictly forward in time, (2) refusing to use <i>quote_signal</i>, whose meaning changes from month to month, "
    "(3) cleaning the corrupted rows, and (4) not letting calendar features pretend that December looks like January.")]

s += [H("1. The problem and what the data looks like"), P(
    "Labelled data ends on 31 Oct and the loads I have to price start on 1 Nov, so this is forecasting. A random split would look excellent and say nothing about "
    "November and December. Rate per mile falls steadily with distance (correlation about -0.79 with log distance) and Reefer and Flatbed loads cost more per mile "
    "than Dry Van, so I model rate per mile and multiply by distance at the end."),
    fig(F / "r1_timeline.png", "Figure 1. The average price level drifts through the year, and market_index does not move with it (it peaks in May-June, then falls much faster than prices do). "
        "This slow drift is the main source of uncertainty for Nov-Dec.", 440)]

s += [P(
    "<b>quote_signal is a trap.</b> In Jan-Mar, Jun and Sep it follows rate per mile closely. In Apr, May, Jul and Oct the relationship is flipped "
    "(it behaves like roughly 4.15 minus the rate). In August it is pure noise. In the validation file it is also noise (correlation with log distance 0.01, against about 0.8 in "
    "the clean training months) and it is missing from the December inputs."),
    fig(F / "fig1_quote_signal_trap.png", "Figure 2. Left: correlation of rate per mile with quote_signal by month (teal = positive, red = flipped, amber = noise). "
        "Right: its correlation with log distance, which is about zero in validation.", 440)]

s += [H("2. Data-quality issues and how I handled them"), tbl([
    ["Issue", "Size (train / val)", "Treatment"],
    ["Negative weights (sign flipped)", "292 / 145 rows", "abs(weight) plus a flag column"],
    ["Missing weight", "300 / 165", "Equipment median from the training fold, plus a flag"],
    ["Missing market_index", "374 / 249", "Same-day median plus a flag"],
    ["Corrupted target (rate scaled about 0.2x or 2-5x)", "670 rows (1.4%)", "Removed from training only, using a robust MAD rule fitted inside each training fold"],
    ["Cities never seen in training", "8 cities, 12% of val rows", "Use coordinates and route geometry, not city names"],
], [185, 115, 200]), Spacer(1, 6),
    fig(F / "r2_data_quality.png", "Figure 3. Corrupted targets (left, red = removed from training), weight sign flips before/after (middle), and issue counts (right).", 480),
    P("The MAD rule removed 677 rows against the 670 that are clearly corrupted, so it is close to exact. I never drop rows from the evaluation side. "
      "Instead I report error on non-corrupted loads (called 'clean') and on all rows, because the validation labels very likely contain the same corruption and nothing can predict it.")]

s += [H("3. Validation design"), P(
    "No random K-fold anywhere. Each fold trains on all earlier months and tests on the next one (June, July, August, September, October), plus a two-month "
    "Sep-Oct holdout that mimics the Nov-Dec job. All cleaning statistics are learned from the training fold only. Unseen-city folds hold out pickup cities "
    "(and drop them as destinations in training) to check generalisation to new places. I chose the final setup with one rule written down in advance: "
    "score = half the average monthly error plus half the Sep-Oct error, measured as mean absolute error on clean loads. Hyperparameters were not tuned on the holdout."),
    fig(F / "r3_validation_design.png", "Figure 4. Folds used for validation. Teal = training months, red = test months, hatched = the real Nov-Dec prediction.", 430)]

s += [H("4. Models compared"), P(
    "I tried ten model setups: a log-linear model, Ridge, Random Forest, Extra Trees, scikit-learn HistGradientBoosting, LightGBM, XGBoost, CatBoost, "
    "a hybrid (log-linear backbone plus LightGBM on its residual), and a simple average of the four boosted variants (LightGBM, XGBoost, CatBoost, hybrid). "
    "I also tested how to use market_index (raw, relative to its trailing mean, or not at all) and whether to train on all history or only the last three months."),
    fig(F / "r4_model_comparison.png", "Figure 5. Left: model families. Right: market_index and training-window ablation. Teal = Sep-Oct holdout, grey = average of the monthly folds. Lower is better.", 480)]
rows = [["Model (no market_index, all history)", "Monthly MAE $", "Sep-Oct MAE $", "Score"]]
names = {"loglin": "Log-linear", "ridge": "Ridge", "rf": "Random Forest", "et": "Extra Trees", "hgb": "HistGradientBoosting", "lgbm": "LightGBM",
         "xgb": "XGBoost", "cat": "CatBoost", "hybrid": "Hybrid (log-linear + LightGBM)", "ensemble": "Ensemble (average of 4 boosted)"}
for x in sorted([x for x in cv["grid"] if x["mi_mode"] == "none" and x["window"] == "all"], key=lambda r: r["selection_score"]):
    rows.append([names[x["model"]], f'{x["monthly_mean_clean_mae"]:.1f}', f'{x["sep_oct_clean_mae"]:.1f}', f'{x["selection_score"]:.1f}'])
s += [tbl(rows, [230, 90, 90, 60]), Spacer(1, 6), P(
    "<b>What I take from it.</b> All the gradient-boosted models land within about $1 of each other, which is inside the noise, so the choice between them is not "
    "a big deal. They clearly beat Random Forest, Extra Trees, Ridge and the log-linear model, and the order is the same in the monthly folds, so it is not a one-fold fluke. "
    f"I use the average of four boosted models because it is marginally best by my rule (${so['clean_mae']:.1f} vs ${lgbm['folds']['sep_oct']['clean_mae']:.1f} for LightGBM alone) and averaging "
    "makes predictions a little more stable. The hybrid did not fix the level drift in the early folds; I mention it because it was a reasonable idea that did not pay off."),
    P("<b>Three decisions that went against my first instinct.</b>"),
    P("- <b>No calendar/seasonal features.</b> Day-of-year and holiday terms looked sensible, but with only Jan-Oct in training they map December onto January, the cheapest "
      "month. In a test they pulled the December lane prediction down by about $20 (roughly 2.5%). Only day of week stays (a small but repeatable effect of about +/-1%)."),
    P("- <b>No market_index.</b> Within one month it tracks rate very well, but across months there is also a slow level drift it does not explain (Figure 1). "
      f"Raw market_index with all history was the worst setup (Sep-Oct error ${g('lgbm','raw','all')['sep_oct_clean_mae']:.0f}). Raw with only the last three months was close "
      f"(${g('lgbm','raw','3m')['selection_score']:.1f} vs ${lgbm['selection_score']:.1f} score) but worse on Sep-Oct, the closest test to Nov-Dec, and relies on extrapolating the index."),
    P(f"- <b>No quote_signal.</b> It actually helps in most folds (Sep-Oct error {qs['sep_oct']['clean_mae']:.1f} with it vs {lgbm['folds']['sep_oct']['clean_mae']:.1f} without). "
      f"But in August, the one fold that looks like the validation data, it makes things much worse ({qs['2025-08']['clean_mae']:.0f} vs {lgbm['folds']['2025-08']['clean_mae']:.0f}). "
      "I accept a small loss where it works to avoid a big loss where it does not."),
    fig(F / "r5_quote_signal_ablation.png", "Figure 6. Adding quote_signal helps in informative months and hurts badly in August, the noise regime that validation resembles.", 400)]

s += [KeepTogether([H("5. How accurate is it?"), P("Per test period, on clean loads (bias = average prediction minus actual; MAE on all rows includes the corrupted labels):"),
      tbl([["Test period", "MAE $", "RMSE $", "MAPE %", "R-squared", "Bias $", "MAE all rows $"]] + [
          [k, f"{v['clean_mae']:.1f}", f"{v['clean_rmse']:.1f}", f"{v['clean_mape']:.2f}", f"{v['clean_r2']:.4f}", f"{v['clean_bias']:+.1f}", f"{v['raw_mae']:.1f}"]
          for k, v in best["folds"].items()])]), Spacer(1, 6),
      fig(F / "r6_predicted_vs_actual.png", "Figure 7. Sep-Oct holdout: predicted vs actual rate per load (left) and the daily average rate per mile (right).", 470),
      fig(F / "r7_error_breakdown.png", "Figure 8. Error is similar across distance bands (slightly higher on short hauls) and highest for Flatbed.", 450),
      P(f"Unseen-city folds give a mean error of ${uc:.0f}, in line with the time-based folds, so new cities are not the main risk. "
        "The model is driven mostly by equipment type, route distance and weight, as one would hope (Figure 9)."),
      fig(F / "r8_feature_importance.png", "Figure 9. Mean absolute SHAP contribution (LightGBM member) in dollars of rate per mile.", 340)]

s += [KeepTogether([H("6. Fixed December chart (produced by the provided score.py)"),
      fig(ROOT / "scorer_results" / "candidate_december.png", "Figure 10. Output of score.py for the fixed Lexington to Fort Wayne Dry Van load.", 460)]),
      P(f"Predictions run from about ${dec.predicted_rate.min():.0f} to ${dec.predicted_rate.max():.0f} (mean about ${mean_pred:.0f}) with a weekly pattern, higher mid-week and lower at the weekend. "
        "Dry Van loads of 300-420 miles, scaled to 360 miles, averaged about $847 in September and $855 in October, so December sits about 3% lower, in line with the lower "
        "market conditions shown in the validation file."),
      fig(F / "r9_december_band.png", f"Figure 11. The same prediction with an empirical 90% band ({band['q05']:.2f}x to {band['q95']:.2f}x), taken from Jul-Oct out-of-time errors on similar loads (n={band['n']}). "
          "This is my own addition; score.py's chart is unchanged.", 450)]

s += [H("7. Limitations"), P(
    "- The biggest unknown is the overall price level in Nov-Dec. In the earliest fold (June) the model under-predicted by about $150 because rates were rising; in Sep-Oct the average bias is about -$16. "
    "The 90% band reflects errors seen in Jul-Oct and would not cover a larger level shift.<br/>"
    f"- About 1.4% of validation labels are probably corrupted. Error measured on all rows (about ${so['raw_mae']:.0f} MAE on Sep-Oct) is therefore much higher than on clean rows.<br/>"
    "- With more time I would look for a safe way to use market_index for the within-month signal without the cross-month drift.<br/>"
    "- I did not try foundation models for tabular data (for example TabPFN): they need a GPU, carry a non-commercial license, and are not clearly better on forward-in-time splits.")]

SimpleDocTemplate(str(R / "Spotter_ML_Assessment_Report.pdf"), pagesize=letter, topMargin=42, bottomMargin=42, leftMargin=50, rightMargin=50).build(s)
print("wrote report")
