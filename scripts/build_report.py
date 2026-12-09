"""Build the PDF report from reports/cv_results.json, EDA figures and the scorer chart."""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "reports"
cv = json.loads((R / "cv_results.json").read_text())
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14, spaceAfter=6)
h = ParagraphStyle("h", parent=ss["Heading2"], spaceBefore=10, spaceAfter=4)
P = lambda t: Paragraph(t, body)
H = lambda t: Paragraph(t, h)


def tbl(rows, widths=None):
    small = ParagraphStyle("t", parent=body, fontSize=8.5, leading=10.5, spaceAfter=0)
    rows = [[Paragraph(str(c), small) for c in r] for r in rows]
    t = Table(rows, hAlign="LEFT", colWidths=widths)
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), .3, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6EEF0"))]))
    return t


def img(path, width):
    from PIL import Image as PI
    w, hgt = PI.open(path).size
    return Image(str(path), width=width, height=width * hgt / w)


best = next(g for g in cv["grid"] if g["model"] == "lgbm" and g["mi_mode"] == "none" and g["window"] == "all")
qs = cv["quote_signal_ablation"]["with_quote_signal"]
uc = sum(u["clean_mae"] for u in cv["unseen_city"]) / len(cv["unseen_city"])
loglin = next(g for g in cv["grid"] if g["model"] == "loglin" and g["mi_mode"] == "none" and g["window"] == "all")

s = [Paragraph("Freight Rate Prediction - Approach and Validation", ss["Title"])]

s += [H("1. What the problem really is"), P(
    "The labelled data runs from 1 Jan to 31 Oct 2025 and the loads I have to price are from 1 Nov to 31 Dec. "
    "So this is a forecasting problem, not an interpolation problem, and almost every choice below follows from that. "
    "A random train/test split would look great and tell me nothing about November and December.")]

s += [H("2. What I found in the data"), P(
    "<b>Rate per mile drives everything.</b> It falls steadily as distance grows (correlation about -0.79 with log distance) "
    "and Reefer and Flatbed loads cost more per mile than Dry Van. I therefore model rate per mile and multiply by distance at the end."),
    P("<b>quote_signal is a trap.</b> In January to March, June and September it follows rate per mile closely. In April, May, July and "
      "October the relationship is flipped (it behaves like roughly 4.15 minus the rate). In August it is pure noise. In the validation "
      "file it is also noise - its correlation with log distance is 0.01, against about 0.8 in the training months - and it is missing "
      "from the December chart inputs. A model that leans on it would be right for the wrong reason and wrong on the data that counts. "
      "I left it out (evidence in section 4)."),
    img(R / "figures" / "fig1_quote_signal_trap.png", 440)]

s += [H("3. Data-quality issues and what I did about them"), tbl([
    ["Issue", "Size", "Treatment"],
    ["Negative weights (sign flipped)", "292 train / 145 val", "abs(weight) + a flag column"],
    ["Missing weight", "300 / 165", "Equipment median from the training fold + flag"],
    ["Missing market_index", "374 / 249", "Same-day median + flag (daily value barely varies)"],
    ["Corrupted target (rate scaled ~0.2x or ~2-5x)", "~1.4% of train", "Dropped from training only, using a robust MAD rule fitted inside each training fold"],
    ["Cities never seen in training", "8 cities, 12% of val rows", "Use coordinates and distance geometry, not city names"],
], [190, 110, 200]), Spacer(1, 6), P(
    "The MAD rule removed 677 rows against 670 that are clearly corrupted (rate per mile outside 1.2-4.5), so it is close to exact. "
    "I never drop rows from the evaluation side; I report error on all rows and on non-corrupted rows separately, because the "
    "validation labels almost certainly contain the same corruption and no model can predict it.")]

s += [H("4. Validation design"), P(
    "No random K-fold anywhere. Each fold trains on every earlier month and tests on the next one: June, July, August, September, "
    "October, plus a two-month Sep-Oct holdout that mimics the Nov-Dec horizon. All cleaning statistics are learned from the training fold only. "
    "Unseen-city folds hold out pickup cities (and remove them as destinations from training) to check geographic generalisation. "
    "I picked the final setup with one rule written down before running: score = half the average monthly error plus half the Sep-Oct error, "
    "measured as mean absolute error on non-corrupted loads."),
    P("The table compares what I tried (lower is better). I only tuned market_index handling, training window and model family; I did not tune hyperparameters on the holdout.")]
rows = [["Model", "market_index", "Train window", "Monthly MAE $", "Sep-Oct MAE $", "Score"]]
for g in sorted(cv["grid"], key=lambda r: r["selection_score"]):
    rows.append([g["model"], g["mi_mode"], g["window"], f'{g["monthly_mean_clean_mae"]:.1f}', f'{g["sep_oct_clean_mae"]:.1f}', f'{g["selection_score"]:.1f}'])
s += [tbl(rows), Spacer(1, 6)]

s += [H("5. Model choice and why"), P(
    "<b>Chosen: LightGBM on rate per mile, no market_index, all history.</b> Features are distance (raw, log, inverse), city coordinates, "
    "route geometry (great-circle distance, circuity, bearing), equipment, weight, the data-quality flags and day of week. "
    f"On the Sep-Oct holdout it is off by about $41.6 per load on loads averaging about $2,360 (1.8%, R-squared 0.998). "
    f"A simple log-linear model scores ${loglin['sep_oct_clean_mae']:.0f}, and pricing every load at the average rate per mile gives about $222, "
    "so the gradient-boosted model is clearly earning its place."),
    P("<b>Three decisions that went against my first instinct:</b>"),
    P(f"- <b>No calendar/seasonal features.</b> Day-of-year and holiday terms looked sensible, but with only Jan-Oct in training they map December onto "
      "January, the cheapest month. On the December lane they pulled the prediction down to about $793 versus the $850-870 that lane actually cost in "
      "September and October. Only day of week stays (it is a real, repeatable effect of roughly +/-1%)."),
    P("- <b>No market_index.</b> Inside a single month it tracks rate very well, but across months there is also a slow drift in the price level "
      "that it does not explain. Using it raw with all history was the worst setup (Sep-Oct error $116). Using it with only the last three months "
      "was nearly tied with my choice, so I picked the simpler model whose error on the closest-to-December test is lowest."),
    P(f"- <b>No quote_signal.</b> Honestly, it helps in most folds (Sep-Oct error {qs['sep_oct']['clean_mae']:.1f} with it versus {best['folds']['sep_oct']['clean_mae']:.1f} without). "
      f"But in August, the one fold that looks like the validation data, it makes things much worse: {qs['2025-08']['clean_mae']:.0f} versus {best['folds']['2025-08']['clean_mae']:.0f}. "
      "Since validation behaves like August, I accept a small loss in the folds where it works to avoid a big loss where it does not."),
    P(f"<b>Unseen cities:</b> mean error across the unseen-city folds is ${uc:.0f}, in line with the time-based folds, so new cities are not the main risk.")]

s += [H("6. Fixed December chart (produced by the provided score.py)"),
      KeepTogether([img(ROOT / "scorer_results" / "candidate_december.png", 470), Spacer(1, 4), P(
          "Predictions run between about $814 and $835 with a repeating weekly pattern (higher mid-week, lower at the weekend) and a mean near $826. "
          "That is a bit under the Sep-Oct level of the same lane ($851-869), which fits the lower December market_index in the validation file.")])]

s += [H("7. Limitations I would flag"), P(
    "- The biggest unknown is the overall price level in Nov-Dec. In my earliest fold (June) the model under-predicted by about $149 because rates were rising; "
    "in Sep-Oct the average bias is only about -$16. A level shift in the validation months would not be seen in training.<br/>"
    "- Roughly 1.4% of validation labels are probably corrupted, which I cannot predict; error measured on all rows (about $98 MAE on Sep-Oct) is therefore much higher than on clean rows.<br/>"
    "- With more time I would look for a safe way to use market_index for the within-month signal without the cross-month drift.")]

SimpleDocTemplate(str(R / "Spotter_ML_Assessment_Report.pdf"), pagesize=letter, topMargin=42, bottomMargin=42,
                  leftMargin=50, rightMargin=50).build(s)
print("wrote report")
