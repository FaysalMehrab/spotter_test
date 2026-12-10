"""Build the personal study guide + Loom script PDF:
final_reports/Project_Study_Guide_and_Loom_Script.pdf
Numbers come from final_reports/cv_results.json so they always match the project."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from PIL import Image as PI
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "final_reports"
F = R / "figures"
cv = json.loads((R / "cv_results.json").read_text())
band = json.loads((R / "december_band.json").read_text())
dec = pd.read_csv(ROOT / "outputs" / "december_predictions_with_band.csv")

TEAL, CORAL, AMBER, SLATE = "#064A56", "#C84B31", "#D9822B", "#455A60"


def g(model, mi="none", win="all"):
    return next(x for x in cv["grid"] if x["model"] == model and x["mi_mode"] == mi and x["window"] == win)


best = g(cv["best"]["model"], cv["best"]["mi_mode"], cv["best"]["window"])
lgbm = g("lgbm")
so = best["folds"]["sep_oct"]
qs = cv["quote_signal_ablation"]["with_quote_signal"]
uc = sum(u["clean_mae"] for u in cv["unseen_city"]) / len(cv["unseen_city"])

# ---------------------------------------------------------------- extra figures made for this guide
def make_pipeline_figure():
    fig, ax = plt.subplots(figsize=(11, 3.3))
    ax.axis("off")
    boxes = [("Raw data\ntrain (Jan-Oct)\nvalidation (Nov-Dec)", "#E6EEF0"), ("1. Clean\nfix weights, fill gaps,\ndrop corrupted prices\n(training only)", "#E6EEF0"),
             ("2. Features\ndistance, geometry,\nequipment, weight,\nday of week", "#E6EEF0"), ("3. Validate\nforward in time\n(never random)", "#F6E3D8"),
             ("4. Pick model\n10 setups compared,\none rule fixed first", "#F6E3D8"), ("5. Predict\nretrain on all 48,000\nwrite the 2 files", "#D5E8E3")]
    w, gap = 1.55, 0.25
    for i, (t, c) in enumerate(boxes):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.2), w, 1.5, boxstyle="round,pad=0.03", fc=c, ec=TEAL, lw=1.4))
        ax.text(x + w / 2, 0.95, t, ha="center", va="center", fontsize=8.6, color="#1b2b2f")
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, 0.95), xytext=(x + w + 0.02, 0.95), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.6))
    ax.set_xlim(-0.1, len(boxes) * (w + gap))
    ax.set_ylim(0, 1.9)
    ax.set_title("The whole project on one line", loc="left", fontweight="bold", color=TEAL)
    fig.savefig(F / "s1_pipeline.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def make_rpm_figure():
    t = pd.read_csv(ROOT / "data" / "train-test.csv")
    t["rpm"] = t.posted_rate / t.distance
    t = t[t.rpm.between(1.2, 4.5)]
    t["band"] = pd.cut(t.distance, [0, 200, 400, 800, 1500, 3000], labels=["<200", "200-400", "400-800", "800-1500", ">1500"])
    p = t.groupby(["band", "equipment"], observed=True)["rpm"].mean().unstack()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    x = np.arange(len(p))
    for k, (eq, c) in enumerate(zip(p.columns, [TEAL, AMBER, CORAL])):
        axes[0].bar(x + (k - 1) * 0.27, p[eq], 0.27, color=c, label=eq)
    axes[0].set_xticks(x, p.index)
    axes[0].set_ylim(1.5, 3.4)
    axes[0].set_ylabel("Average rate per mile ($)")
    axes[0].set_xlabel("Trip distance (miles)")
    axes[0].set_title("Longer trips cost less per mile", loc="left", fontweight="bold", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    s = t.sample(3000, random_state=3)
    axes[1].scatter(s.distance, s.posted_rate, s=4, alpha=0.4, color=TEAL)
    axes[1].set_xlabel("Distance (miles)")
    axes[1].set_ylabel("Posted rate ($)")
    axes[1].set_title("Total price grows almost in a straight line", loc="left", fontweight="bold", fontsize=10)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#D9E2E4")
    fig.tight_layout()
    fig.savefig(F / "s2_rate_per_mile.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


make_pipeline_figure()
make_rpm_figure()

# ---------------------------------------------------------------- styles
ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=10.3, leading=15, spaceAfter=7)
small = ParagraphStyle("small", parent=body, fontSize=8.8, leading=11.5, spaceAfter=2)
cap = ParagraphStyle("cap", parent=body, fontSize=8.6, leading=11, textColor=colors.HexColor(SLATE), spaceAfter=8)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=18, leading=22, textColor=colors.HexColor(TEAL), spaceBefore=4, spaceAfter=8, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, leading=16, textColor=colors.HexColor(TEAL), spaceBefore=10, spaceAfter=4, keepWithNext=1)
bul = ParagraphStyle("bul", parent=body, leftIndent=16, bulletIndent=4, spaceAfter=3)
say = ParagraphStyle("say", parent=body, fontName="Helvetica-Oblique", fontSize=10.3, leading=15.5, leftIndent=8, textColor=colors.HexColor("#1b2b2f"))
P = lambda t: Paragraph(t, body)
H1 = lambda t: Paragraph(t, h1)
H2 = lambda t: Paragraph(t, h2)
B = lambda t: Paragraph(t, bul, bulletText="•")


def box(title, text, bg="#E6F0EE", border=TEAL):
    t = Table([[Paragraph(f"<b>{title}</b><br/>{text}", small)]], colWidths=[470])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)), ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(border)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return [t, Spacer(1, 7)]


SIMPLE = lambda text: box("In simple words", text)
TIP = lambda text: box("Interview tip", text, "#FBEFE3", AMBER)


def table(rows, widths, head=True):
    rows = [[Paragraph(str(c), small) for c in r] for r in rows]
    t = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#9DAFB3")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6EEF0")))
    t.setStyle(TableStyle(st))
    return t


def fig(path, caption, width=470):
    w, h = PI.open(path).size
    return KeepTogether([Image(str(path), width=width, height=width * h / w), Paragraph(caption, cap)])


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor(SLATE))
    canvas.drawString(50, 28, "Project study guide and Loom script - Freight rate prediction")
    canvas.drawRightString(A4[0] - 50, 28, f"Page {doc.page}")
    canvas.restoreState()


s = []
# ================================================================ cover
s += [Spacer(1, 70), Paragraph("Freight Rate Prediction", ParagraphStyle("t", parent=ss["Title"], fontSize=30, leading=34, textColor=colors.HexColor(TEAL), alignment=0)),
      Paragraph("Project study guide and Loom script", ParagraphStyle("t2", parent=ss["Title"], fontSize=17, leading=22, alignment=0, textColor=colors.HexColor(SLATE))), Spacer(1, 18),
      P("A single document to understand the whole project from zero, answer interview questions, and record the Loom video."),
      P("Faysal Mehrab Chowdhury<br/>faysalmehrabchowdhury@gmail.com<br/>github.com/FaysalMehrab/spotter_test"), Spacer(1, 14),
      table([["Part", "What it gives you"],
             ["1", "The task and the one-minute story of the project"],
             ["2", "The data: what each column means and what I found"],
             ["3", "Data problems and how each one was fixed"],
             ["4", "Validation: the most important part, explained slowly"],
             ["5", "Features and the target (what the model sees)"],
             ["6", "Models: what each one is, the results, and why I chose mine"],
             ["7", "Results: accuracy, charts and the December forecast"],
             ["8", "Code tour: which file does what"],
             ["9", "The Loom script (full spoken version + what to cut for 2 minutes)"],
             ["10", "Interview questions with ready answers"],
             ["11", "Cheat sheet: numbers and glossary"]], [40, 430]), PageBreak()]

# ================================================================ part 1
s += [H1("Part 1. The task and the one-minute story"), H2("What the company asked for"),
      B("<b>Training data:</b> 48,000 past loads (Jan 1 to Oct 31, 2025), each with the real price (<i>posted_rate</i>)."),
      B("<b>Prediction data:</b> 12,000 future loads (Nov 1 to Dec 31, 2025) with no price. I must predict every price."),
      B("<b>December chart:</b> one fixed load (Lexington to Fort Wayne, Dry Van, 360 miles, 32,000 lb), predicted for each day of December. Their script <i>score.py</i> draws the chart."),
      B("<b>Hand in:</b> a GitHub repo, the file <i>validation_predictions.csv</i>, a PDF report (validation approach + the chart), and a 2 to 3 minute Loom video with camera on."),
      B("<b>Hidden:</b> the real Nov-Dec prices. Spotter computes the final score after submission, so I can never see my true score. That is why honest validation matters so much."),
      H2("The key idea: this is a forecasting problem"),
      P("The training data ends in October and the questions start in November. So I am predicting <b>the future</b> using <b>the past</b>. If I tested my model on random rows "
        "from the same months it trained on, it would look amazing but prove nothing. Every important decision in this project comes from this one fact."),
      fig(F / "s1_pipeline.png", "Figure 1. The whole project in six boxes. Learn this picture first."),
      H2("The one-minute story (memorise this)"),
      box("Say it like this",
          "&ldquo;I treated it as a forecasting problem, so I validated strictly forward in time. I found that one column, <i>quote_signal</i>, looks very helpful but flips meaning "
          "from month to month and is just noise in the validation data, so I left it out. I cleaned several data problems, including about 1.4 percent corrupted prices. "
          f"I compared ten models, and an average of four boosted-tree models won. On a held-out September-October test it is off by about {so['clean_mae']:.0f} dollars per load, "
          f"which is {so['clean_mape']:.1f} percent. The biggest remaining risk is the overall price level in November and December, which no model can see in the training data, and I say that openly.&rdquo;",
          "#EEF3E6", "#6B8E23"),
      PageBreak()]

# ================================================================ part 2
s += [H1("Part 2. The data"), H2("What each column means"),
      table([["Column", "Meaning", "Notes"],
             ["load_id", "Unique id of the load", "TR-... in train, TE-... in validation"],
             ["pickup, delivery", "City names", "64 cities in train, 72 in validation (8 are new)"],
             ["pickup_lat/lon, delivery_lat/lon", "Coordinates of the cities", "Each city always has the same coordinates"],
             ["distance", "Route miles", "Almost the same as the straight-line distance (correlation 0.9995)"],
             ["equipment", "Truck type", "Dry Van (cheapest), Flatbed, Reefer (refrigerated)"],
             ["weight", "Load weight in pounds", "Has sign-flipped and missing values"],
             ["date", "Pickup date", "Train: Jan-Oct. Validation: Nov-Dec"],
             ["market_index", "A daily market-strength number", "Roughly 0.8 to 1.3. Missing sometimes"],
             ["quote_signal", "A pricing hint column", "The trap. Explained below"],
             ["posted_rate", "The real price in dollars", "The target. Only in training data"]], [120, 150, 200]), Spacer(1, 8),
      H2("Finding 1: price per mile is the right thing to model"),
      P("A longer trip costs more in total, but each extra mile costs less (fixed costs are spread out). So <b>rate per mile</b> (price divided by distance) is much more stable than the raw price. "
        "I predict rate per mile and multiply by distance at the end. Reefer and Flatbed cost more per mile than Dry Van."),
      fig(F / "s2_rate_per_mile.png", "Figure 2. Left: rate per mile falls as trips get longer, and differs by truck type. Right: total price is almost a straight line in distance."),
      *SIMPLE("Price per mile is the &ldquo;unit price&rdquo;. Predicting the unit price and then multiplying by the number of miles is easier than predicting the total directly."),
      H2("Finding 2: the price level drifts over the year"),
      fig(F / "r1_timeline.png", "Figure 3. Average rate per mile (teal) rises until June, then eases. market_index (red) moves differently: it peaks in May-June and falls much faster. "
          "This slow drift is the main source of uncertainty for November-December.", 430),
      H2("Finding 3: quote_signal is a trap"),
      P("<i>quote_signal</i> looks like a gift: in some months it follows the price per mile almost perfectly. But:"),
      B("In Jan, Feb, Mar, Jun and Sep it moves <b>with</b> the price (correlation about +0.97 to +0.99 on clean rows)."),
      B("In Apr, May, Jul and Oct it is <b>upside down</b>: it behaves like roughly 4.15 minus the price."),
      B("In August it is <b>pure noise</b>."),
      B("In the validation data (Nov-Dec) it is <b>also noise</b>: it does not relate to distance at all (correlation 0.01, while in training it is about plus or minus 0.8), and the three truck types all have the same average. The December chart input does not even contain it."),
      fig(F / "fig1_quote_signal_trap.png", "Figure 4. Left: monthly correlation between rate per mile and quote_signal (teal = same direction, red = flipped, amber = noise). Right: its link to distance, which vanishes in the validation months.", 440),
      *SIMPLE("A model that learns &ldquo;trust quote_signal&rdquo; would be right in training and badly wrong on the months that count. It is like a thermometer that sometimes reads backwards and then breaks."),
      *TIP("If asked &ldquo;but it improved my score in some folds, why drop it?&rdquo;, answer: yes, in Sep-Oct it improves error from 41.6 to 32.5. But in August, the only month that looks like validation, it makes error much worse (40 to 108). "
           "I chose safety on the months that matter. Being honest that it helps in some folds makes the answer stronger, not weaker."),
      fig(F / "r5_quote_signal_ablation.png", "Figure 5. The experiment behind the decision. Teal = without quote_signal, red = with it. August is the validation-like month.", 400),
      H2("Finding 4: eight cities are new"),
      P("Eight cities in the validation file never appear in training (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego). They touch 1,447 validation rows, 12 percent. "
        "So the model must work for places it has never seen. I used coordinates and route geometry instead of city names, and I tested this directly (Part 4)."),
      fig(F / "fig4_unseen_cities_and_geometry.png", "Figure 6. Left: the 8 unseen validation cities (red triangles) among the seen ones. Right: reported distance is almost exactly the straight-line distance, so coordinates are trustworthy.", 440),
      PageBreak()]

# ================================================================ part 3
s += [H1("Part 3. Data problems and the fixes"),
      P("Real data is messy. I found five problems. For each one: what it is, why it matters, what I did, and how to say it."),
      table([["Problem", "How big", "Why it matters", "What I did"],
             ["Negative weights", "292 train, 145 val rows (values like -30,000)", "A negative weight is impossible. They mirror the normal positive weights, so it is a sign flip", "Take the absolute value and add a flag column <i>weight_was_negative</i>"],
             ["Missing weight", "300 train, 165 val", "Models cannot use blanks", "Fill with the median weight of that truck type, learned from training only, plus a flag"],
             ["Missing market_index", "374 train, 249 val", "Same", "Fill with the median of the same day (it barely changes within a day), plus a flag"],
             ["Corrupted prices", "670 train rows (1.4%)", "Some prices are scaled by about 0.2x or 2-5x. They would teach the model wrong things", "Remove from <b>training only</b> with a robust statistical rule; keep them in evaluation"],
             ["New cities", "8 cities, 12% of val rows", "City names would be unknown to the model", "Use coordinates and geometry, not names"]],
            [78, 100, 150, 142]), Spacer(1, 8),
      fig(F / "r2_data_quality.png", "Figure 7. Left: rate per mile of every training row; the red zones are the corrupted prices removed from training. Middle: weights before and after fixing the sign. Right: counts of each problem.", 470),
      H2("How the corrupted-price rule works"),
      P("For each truck type I fit a simple trend of log(rate per mile) against log(distance), using the middle 90 percent of rows so extreme rows cannot bend the line. "
        "Then I look at how far each row is from that trend, measured with the <b>MAD</b> (median absolute deviation, a version of spread that outliers cannot distort). "
        "A row more than 4.5 MADs away is called corrupted. This removed 677 rows, while 670 rows are obviously corrupted (rate per mile below 1.2 or above 4.5), so the rule is almost exact."),
      *SIMPLE("Imagine measuring the heights of 100 people and 3 are typed as 10 metres. I do not average them in. I notice they are far from everyone else and set them aside."),
      H2("Two important details interviewers like"),
      B("<b>No leakage in cleaning.</b> Every number used for filling blanks (medians) is computed from the training part of each fold only, never from the test months."),
      B("<b>I do not delete corrupted rows from evaluation.</b> The real validation labels almost certainly contain the same 1.4 percent corruption, and nobody can predict a typo. "
        f"So I report two errors: on clean rows ({so['clean_mae']:.1f} dollars) and on all rows ({so['raw_mae']:.1f} dollars). The gap is the corrupted labels."),
      PageBreak()]

# ================================================================ part 4
s += [H1("Part 4. Validation (the most important part)"),
      H2("Why not a normal random split?"),
      P("A random split puts November rows in training and tests on other November rows. The model would have already seen that month, so the score would be fantasy. "
        "In the real task, nothing from November or December is available. So my tests must copy that situation: <b>train on the past, test on the future</b>."),
      *SIMPLE("It is like studying for an exam with last year's questions and being tested on this year's. A random split secretly lets you see this year's questions."),
      H2("My folds"),
      fig(F / "r3_validation_design.png", "Figure 8. Teal = training months, red = test months. The last row (hatched) is the real job.", 430),
      B("<b>Monthly folds:</b> train on everything before June, test on June; then before July, test July; and so on up to October. This gives five different forecasting tests."),
      B("<b>Sep-Oct holdout:</b> train Jan-Aug, test Sep and Oct together. This is a two-month horizon, exactly like Nov-Dec, so it is the most realistic test and the one I quote."),
      B(f"<b>Unseen-city folds:</b> I hold out groups of pickup cities and remove them as destinations from training, then test on those cities. The mean error is {uc:.0f} dollars, similar to the time-based folds, so new cities are not the main risk."),
      H2("The selection rule (decided before looking at results)"),
      P("<b>Score = 0.5 x (average of the monthly-fold errors) + 0.5 x (Sep-Oct holdout error)</b>, using MAE on clean rows. Lower is better. "
        "I fixed this rule first so I could not be tempted to pick whatever looked best afterwards. I only compared choices (model type, how to use market_index, training window); I did not tune hyperparameters on the holdout."),
      box("Honest limitation to mention if asked",
          "Half of the selection score is the Sep-Oct holdout, so the 40.9 dollar figure is slightly optimistic because the model was partly chosen on it. "
          "I am comfortable because the ranking of models is the same in the separate monthly folds, so it is not luck on one fold.", "#FBEFE3", AMBER),
      H2("The error measures in plain words"),
      table([["Name", "Meaning", "Example"],
             ["MAE (mean absolute error)", "Average size of the miss in dollars. Easy to explain. My main measure", f"{so['clean_mae']:.1f} dollars per load"],
             ["RMSE", "Like MAE but big misses count extra. Always at least MAE", f"{so['clean_rmse']:.1f} dollars"],
             ["MAPE", "Average miss as a percent of the true price", f"{so['clean_mape']:.2f} %"],
             ["R-squared", "Share of price variation explained. 1.0 is perfect. High partly because distance alone explains a lot", f"{so['clean_r2']:.4f}"],
             ["Bias", "Average prediction minus actual. Negative means I under-predict", f"{so['clean_bias']:+.1f} dollars"]], [130, 250, 90]),
      PageBreak()]

# ================================================================ part 5
s += [H1("Part 5. Features and target"),
      H2("The target"),
      P("The model predicts <b>rate per mile</b> = posted_rate / distance. After predicting, I multiply by distance to get dollars. Why? Distance varies from 70 to about 3,000 miles. "
        "Predicting unit price removes that huge scale difference, so the model can focus on the real drivers."),
      H2("The features, in groups"),
      table([["Group", "Features", "Why"],
             ["Distance", "distance, log of distance, 1/distance, square root of distance, a flag for the 70-mile minimum", "Price per mile falls with distance in a curved way. These shapes let the model capture the curve and the fixed-cost effect on short trips"],
             ["Geometry (works for new cities)", "straight-line miles (haversine), circuity (route miles / straight miles), pickup and delivery lat/lon, lat/lon differences, midpoint, bearing (direction of travel as sin and cos)", "Coordinates carry location information even for cities never seen. Direction of travel can matter for price"],
             ["Load", "Dry Van / Flatbed / Reefer flags, weight, weight in thousands, flags for fixed negative and filled-in weights", "Truck type is the biggest driver. Flags let the model know a value was repaired"],
             ["Calendar", "day of week (number, weekend flag, sin and cos)", "A small repeatable effect of about plus or minus 1 percent. It also gives the December chart its weekly shape"]], [90, 230, 150]),
      Spacer(1, 6),
      H2("Features I deliberately left out"),
      B("<b>quote_signal:</b> explained in Part 2."),
      B("<b>Day of year, day of month, holidays:</b> they look sensible but are dangerous. With only Jan-Oct in training, the model has never seen November or December. "
        "A yearly cycle wraps around, so December looks like January, which is the cheapest month. In a test they pulled the December prediction down by about 20 dollars (about 2.5 percent)."),
      B("<b>market_index:</b> next section."),
      H2("The market_index decision"),
      P("Inside a single month, market_index follows the price very well (correlation 0.85 to 0.98 in 8 of 10 months). So I expected it to help. But across months the price has a slow drift that market_index does not explain "
        "(Figure 3: market_index peaks in May-June and then collapses, while prices stay fairly high). A model that learns a rule from this mixture gets it wrong when the level shifts. I tested it three ways:"),
      table([["Way of using it (LightGBM)", "Monthly MAE", "Sep-Oct MAE", "Score"],
             ["Not used (my choice)", f"{g('lgbm')['monthly_mean_clean_mae']:.1f}", f"{g('lgbm')['sep_oct_clean_mae']:.1f}", f"{g('lgbm')['selection_score']:.1f}"],
             ["Raw value, last 3 months only", f"{g('lgbm','raw','3m')['monthly_mean_clean_mae']:.1f}", f"{g('lgbm','raw','3m')['sep_oct_clean_mae']:.1f}", f"{g('lgbm','raw','3m')['selection_score']:.1f}"],
             ["Relative to its recent average, all history", f"{g('lgbm','rel','all')['monthly_mean_clean_mae']:.1f}", f"{g('lgbm','rel','all')['sep_oct_clean_mae']:.1f}", f"{g('lgbm','rel','all')['selection_score']:.1f}"],
             ["Raw value, all history", f"{g('lgbm','raw','all')['monthly_mean_clean_mae']:.1f}", f"{g('lgbm','raw','all')['sep_oct_clean_mae']:.1f}", f"{g('lgbm','raw','all')['selection_score']:.1f}"]], [210, 85, 85, 60]),
      Spacer(1, 4),
      P("&ldquo;Raw, last 3 months&rdquo; is nearly tied overall, but it is worse on Sep-Oct, the test closest to the real job, and relies on guessing how the index behaves in unseen months. "
        "I chose the simpler option and I list a better use of market_index as future work."),
      PageBreak()]

# ================================================================ part 6
s += [H1("Part 6. Models"),
      H2("What each model is, in one line"),
      table([["Model", "One-line idea"],
             ["Log-linear", "A formula: log(rate per mile) = a straight-line combination of features. Simple, fast, easy to explain"],
             ["Ridge", "Linear regression with a penalty that stops coefficients from getting too big"],
             ["Random Forest", "Hundreds of decision trees, each on a random sample; their answers are averaged"],
             ["Extra Trees", "Like Random Forest but with even more randomness in how trees split"],
             ["Boosted trees (LightGBM, XGBoost, CatBoost, HistGradientBoosting)", "Trees built one after another; each new tree fixes the mistakes of the ones before. Usually the best for tables of numbers"],
             ["Hybrid", "Step 1: the log-linear formula predicts the base level. Step 2: LightGBM learns what is left over (the corrections)"],
             ["Ensemble (final)", "Average the predictions of LightGBM, XGBoost, CatBoost and the hybrid"]], [165, 305]),
      Spacer(1, 6),
      *SIMPLE("A single decision tree asks yes/no questions: &ldquo;is it Reefer? is it over 800 miles?&rdquo; Boosting builds many small trees in a row, each correcting the last one's errors. "
              "Averaging several different boosted models cancels out their separate small mistakes, like asking four experienced estimators and taking the middle."),
      H2("Results (lower error is better)"),
      fig(F / "r4_model_comparison.png", "Figure 9. Left: all model families. Right: how market_index and the training window change LightGBM. Teal = Sep-Oct holdout, grey = average of the monthly folds.", 470)]
rows = [["Model (no market_index, all history)", "Monthly MAE $", "Sep-Oct MAE $", "Score"]]
names = {"loglin": "Log-linear", "ridge": "Ridge", "rf": "Random Forest", "et": "Extra Trees", "hgb": "HistGradientBoosting", "lgbm": "LightGBM", "xgb": "XGBoost",
         "cat": "CatBoost", "hybrid": "Hybrid (log-linear + LightGBM)", "ensemble": "Ensemble (average of 4 boosted)"}
for x in sorted([x for x in cv["grid"] if x["mi_mode"] == "none" and x["window"] == "all"], key=lambda r: r["selection_score"]):
    rows.append([names[x["model"]], f'{x["monthly_mean_clean_mae"]:.1f}', f'{x["sep_oct_clean_mae"]:.1f}', f'{x["selection_score"]:.1f}'])
s += [table(rows, [230, 90, 90, 60]), Spacer(1, 8),
      H2("How to read this"),
      B("The four boosted models and the hybrid are all within about 1 dollar of each other. That is inside the noise, so I do not claim one is truly better."),
      B("They clearly beat Random Forest, Extra Trees (about 4 dollars worse), Ridge (about 9 worse) and the log-linear model (about 19 worse). The order is the same in the monthly folds."),
      B(f"I use the average because it is marginally best by my rule ({so['clean_mae']:.1f} vs {lgbm['folds']['sep_oct']['clean_mae']:.1f} dollars for LightGBM alone) and averaging is a little more stable."),
      B("The hybrid was a reasonable idea (let a simple formula carry the price level), but it did not fix the early-fold level problem. I report it anyway because honest negative results are normal."),
      *TIP("Do not oversell the ensemble. The honest message is: &ldquo;boosted trees are the right family; the exact member barely matters; averaging is cheap insurance.&rdquo;"),
      H2("Why not a neural network or a tabular foundation model?"),
      P("I looked at the 2026 state of the art (for example TabPFN and TabM). TabPFN needs a GPU, has a non-commercial license and a size limit near my data size, and the evidence that these models beat tuned boosted trees "
        "on <i>forward-in-time</i> splits is thin. The real risk here is the price level, which a bigger model cannot fix. So I used well-understood, reproducible models and put the effort into validation."),
      PageBreak()]

# ================================================================ part 7
s += [H1("Part 7. Results"),
      H2("How accurate is it?"),
      table([["Test period", "MAE $", "RMSE $", "MAPE %", "R-squared", "Bias $", "MAE on all rows $"]] + [
          [k, f"{v['clean_mae']:.1f}", f"{v['clean_rmse']:.1f}", f"{v['clean_mape']:.2f}", f"{v['clean_r2']:.4f}", f"{v['clean_bias']:+.1f}", f"{v['raw_mae']:.1f}"]
          for k, v in best["folds"].items()], [90, 55, 55, 55, 65, 55, 95]),
      Spacer(1, 6),
      B(f"<b>Sep-Oct (the realistic test): about {so['clean_mae']:.0f} dollars per load, {so['clean_mape']:.1f} percent</b>, on loads averaging about 2,360 dollars."),
      B("For comparison, pricing every load at the average rate per mile times distance misses by about 222 dollars, and a single constant price by over 1,100 dollars."),
      B("<b>June is much worse (about 150 dollars)</b> because the model had only five months of history and prices were rising fast. The bias column shows it under-predicted. This is exactly the risk for Nov-Dec."),
      fig(F / "r6_predicted_vs_actual.png", "Figure 10. Sep-Oct holdout. Left: predicted vs actual price for each load (points hug the diagonal line). Right: the daily average rate per mile, actual vs predicted.", 470),
      fig(F / "r7_error_breakdown.png", "Figure 11. Error is similar across trip lengths (a little higher on short trips) and highest for Flatbed loads.", 430),
      H2("What drives the prediction?"),
      fig(F / "r8_feature_importance.png", "Figure 12. Mean absolute SHAP value: how many dollars of rate per mile each feature moves the prediction on average (LightGBM member).", 330),
      *SIMPLE("<b>SHAP</b> splits each prediction into contributions per feature, like a receipt. The longest bars are the biggest drivers: truck type, route distance and weight. That matches common sense, which is reassuring."),
      H2("The December chart"),
      fig(F / "score_candidate_december.png", "Figure 13. The official chart made by score.py from my 31 predictions.", 430),
      P(f"Predictions go from about {dec.predicted_rate.min():.0f} to {dec.predicted_rate.max():.0f} dollars (average about {dec.predicted_rate.mean():.0f}) with a weekly wave: higher in mid-week, lower at the weekend. "
        "The weekly wave comes from the day-of-week feature. Similar Dry Van loads (300 to 420 miles, scaled to 360 miles) averaged about 847 dollars in September and 855 in October, so December is about 3 percent lower. "
        "That fits the weaker market conditions shown in the validation file, but I will say clearly that the true December level is unknowable from the training data."),
      fig(F / "r9_december_band.png", f"Figure 14. My own extra: the same prediction with a 90 percent range ({band['q05']:.2f}x to {band['q95']:.2f}x). The dashed lines are the Sep and Oct references.", 430),
      box("How the 90 percent range is made",
          f"I took the out-of-time errors of the final model on similar loads (Dry Van, 250-500 miles) from the Jul-Oct folds (n={band['n']}) and measured how far the true price was from the prediction as a ratio. "
          f"90 percent of the time the ratio was between {band['q05']:.2f} and {band['q95']:.2f}. I apply that range to the December prediction. It is a simple, honest way to show uncertainty. "
          "Limit: it only reflects errors seen in Jul-Oct, so it would not cover a bigger level shift."),
      PageBreak()]

# ================================================================ part 8
s += [H1("Part 8. Code tour"),
      P("What to show quickly in the Loom, and what to say about each file. All code is in <i>src/</i> unless noted."),
      table([["File", "What it does", "Key idea to say"],
             ["cleaning.py", "<i>fit_cleaning_artifacts</i> learns medians from training data. <i>clean_loads</i> fixes weights, fills blanks, adds flags. <i>identify_clean_target_mask</i> finds corrupted prices with the MAD rule", "Everything is learned from the training part only (no leakage). The corrupted-row rule is applied to training only"],
             ["features.py", "<i>build_feature_matrix</i> turns a cleaned table into model inputs (distance shapes, geometry, equipment, weight, day of week)", "No city names, no raw dates, no quote_signal. Coordinates let it work on new cities"],
             ["validation.py", "Unseen-city folds and metric helpers", "Groups cities so test cities are truly unseen"],
             ["experiments.py", "The heart. <i>fit_predict</i> trains any of the 10 setups; <i>_month_folds</i> makes the forward-in-time folds; <i>main</i> runs the grid, applies the selection rule, runs the quote_signal ablation and the unseen-city check, and writes cv_results.json", "One function, one rule, every model compared fairly on the same folds"],
             ["predict.py", "Reads the best config from cv_results.json, retrains on all 48,000 rows, writes validation_predictions.csv and the December file", "Final model sees all labelled data; configuration came from validation"],
             ["figures.py", "Makes the report figures and the 90 percent band", "Uses out-of-time predictions only"],
             ["scripts/", "Build the PDF report, the LaTeX report and this guide", "Numbers are read from the results file so documents cannot drift apart"],
             ["tests/", "4 tests: cleaning, no quote_signal or date features, forward-in-time folds, output format", "Basic safety net"]], [75, 235, 160]),
      Spacer(1, 6),
      H2("How to run everything"),
      table([["Command", "What it does"],
             ["python -m src.experiments", "Compares all models and writes final_reports/cv_results.json (about 10 minutes)"],
             ["python -m src.predict", "Trains on all data and writes validation_predictions.csv and outputs/december_predictions.csv"],
             ["python score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv", "The official check and the December chart"],
             ["python -m src.figures", "Report figures and the December band"],
             ["python -m pytest tests -v", "Runs the tests"]], [270, 200]),
      Spacer(1, 6),
      B("Results are deterministic: fixed random seeds, and I checked that rerunning gives a byte-identical submission file."),
      B("I also verified that a clean copy of the project (without my environment or generated files) reproduces the submission."),
      PageBreak()]

# ================================================================ part 9 Loom
s += [H1("Part 9. The Loom script"),
      P("The assessment says the video must cover five things, in any order: <b>(1)</b> key findings, <b>(2)</b> data-quality issues and fixes, <b>(3)</b> reasoning behind the model, "
        "<b>(4)</b> training and validation approach including the split, and <b>(5)</b> a brief walkthrough of the most important code. Camera must be on. Target 2 to 3 minutes."),
      P("Below is the <b>full spoken version</b> (about 4.5 to 5 minutes if read slowly). Each segment has a tag: <b>[KEEP]</b> must stay in the 2-minute cut, <b>[SHORTEN]</b> keep only the one-line version, <b>[CUT]</b> drop it first. "
        "The &ldquo;2-minute version&rdquo; lines are what to say if you cut. Do not read word for word; talk to the camera and glance at your screen."),
      box("Before you press record",
          "Open three things in tabs: the report PDF (figures), VS Code with <i>experiments.py</i>, <i>cleaning.py</i> and <i>predict.py</i>, and the December chart. Say your name in the first sentence. Camera on, face visible. "
          "Speak slowly. A short, calm and clear 2 minutes beats a rushed 3.", "#FBEFE3", AMBER),
      ]


def seg(num, title, tag, time, onscreen, full, short):
    col = {"KEEP": "#2E7D32", "SHORTEN": AMBER, "CUT": CORAL}[tag]
    head = Table([[Paragraph(f"<b>Segment {num}: {title}</b>", ParagraphStyle("sh", parent=small, fontSize=10.5, textColor=colors.white)),
                   Paragraph(f"<b>[{tag}]</b> {time}", ParagraphStyle("sh2", parent=small, fontSize=9.5, textColor=colors.white, alignment=2))]], colWidths=[330, 140])
    head.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TEAL)), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("BACKGROUND", (1, 0), (1, 0), colors.HexColor(col))]))
    return KeepTogether([head, Spacer(1, 4), Paragraph(f"<b>On screen:</b> {onscreen}", small), Spacer(1, 3), Paragraph("<b>Say (full):</b>", small),
                         Paragraph(full, say), Paragraph(f"<b>2-minute version:</b> {short}", small), Spacer(1, 10)])


s += [
    seg(1, "Introduction", "KEEP", "about 20 sec", "Your face, then the readme or the first page of the report.",
        "&ldquo;Hi, I'm Faysal Mehrab Chowdhury, and this is my solution to the freight rate prediction challenge. The job is to predict the price of 12,000 loads from November and December, "
        "using only data from January to October. The most important thing to understand is that we are predicting the future. So every decision I made, especially how I tested the model, "
        "was built around that.&rdquo;",
        "&ldquo;Hi, I'm Faysal. The task is to forecast November and December prices from January to October data, so I validated everything forward in time.&rdquo;"),
    seg(2, "Key findings", "KEEP", "about 40 sec", "Figure 2 (rate per mile) briefly, then Figure 4 (quote_signal).",
        "&ldquo;First, what I found when exploring the data. Price per mile drops as trips get longer, and Reefer and Flatbed trucks cost more per mile than Dry Van. "
        "So instead of predicting the total price, I predict the price per mile and multiply by distance. "
        "The most interesting finding is this column, quote_signal. In some months it follows the price almost perfectly. In other months it is exactly upside down. In August it is pure noise, "
        "and in the validation data it is also noise. So it looks very helpful, but a model that trusts it would fail on exactly the months that matter. I left it out on purpose. "
        "I also noticed that the overall price level drifts through the year, which is the main source of uncertainty.&rdquo;",
        "&ldquo;Price per mile falls with distance, so I predict price per mile. The key finding is quote_signal: it flips meaning month to month and is noise in the validation data, so I excluded it.&rdquo;"),
    seg(3, "Data-quality issues", "SHORTEN", "about 35 sec", "The data-problems table (Figure 7 or the table in the report).",
        "&ldquo;I found five data-quality problems. Some weights were negative, which is impossible, so I flipped them back and added a flag so the model knows. "
        "Some weights and market index values were missing, so I filled them using only training data. About 1.4 percent of prices were corrupted, scaled up or down by a lot, "
        "so I detect them with a robust statistical rule and remove them from training only. I keep them when testing, because the real validation data probably has the same noise. "
        "And eight cities in the validation file never appear in training, so I used coordinates and distance geometry instead of city names.&rdquo;",
        "&ldquo;Negative weights fixed with a flag, blanks filled from training data only, 1.4 percent corrupted prices removed from training only, and I used coordinates so new cities work.&rdquo;"),
    seg(4, "Validation and the split", "KEEP", "about 45 sec", "Figure 8 (the fold diagram), then the model table.",
        "&ldquo;For validation, I did not use random splits, because that would let the model peek at the future. Instead every test trains on earlier months and predicts the next month. "
        "I have five monthly tests, from June to October, plus one test that trains on January to August and predicts September and October together, because that is the same two-month "
        "distance as the real November to December job. I also tested unseen cities directly. All cleaning numbers are learned from the training part only, so there is no leakage. "
        "And I decided my selection rule before looking at results: half the average monthly error, half the September-October error.&rdquo;",
        "&ldquo;Every fold trains on the past and tests on the next months, including a Sep-Oct fold that matches the real horizon. No random splits, no leakage, and the selection rule was fixed in advance.&rdquo;"),
    seg(5, "Model choice", "KEEP", "about 45 sec", "Figure 9 (model comparison), then the accuracy table.",
        f"&ldquo;I compared ten setups: a linear model, Ridge, Random Forest, Extra Trees, four boosted-tree libraries, a hybrid, and an average of the boosted ones. "
        f"Boosted trees were clearly best, and the specific library barely matters, so I use the average of four for stability. On the September to October test, it is off by about {so['clean_mae']:.0f} dollars "
        f"on a load that costs about 2,360 dollars, so under 2 percent. Just guessing the average rate per mile is off by 222 dollars. "
        "I also removed date features like day of year, because with only ten months of data they would make December look like January, which is the cheapest month.&rdquo;",
        f"&ldquo;Boosted trees won among ten setups, and I average four of them. On the holdout it is off by about {so['clean_mae']:.0f} dollars, under 2 percent, versus 222 for a naive guess.&rdquo;"),
    seg(6, "Code walkthrough", "KEEP", "about 30 sec", "VS Code: cleaning.py, then experiments.py, then predict.py. Scroll, do not read line by line.",
        "&ldquo;Quickly through the code. cleaning.py fixes the weights, fills blanks and finds the corrupted prices, learning everything from training data only. "
        "features.py builds the model inputs. experiments.py is the heart: this function trains any of the ten models, this one builds the forward-in-time folds, and the main function runs all of them and picks the winner with my rule. "
        "predict.py retrains the winner on all 48,000 labelled loads and writes the submission file and the December predictions.&rdquo;",
        "&ldquo;cleaning.py cleans without leakage, experiments.py runs the folds and picks the model, and predict.py retrains the winner and writes the files.&rdquo;"),
    seg(7, "December chart and honest risk", "SHORTEN", "about 20 sec", "The score.py chart (Figure 13).",
        "&ldquo;Finally, here is the December chart from score.py. It shows a clear weekly pattern around 826 dollars. In my report I also added a 90 percent range around it. "
        "The biggest risk is the overall price level in November and December, because it cannot be seen in the training data. In my earliest test, in June, prices were rising and the model under-predicted. "
        "I wrote that openly in the report. Thanks for watching.&rdquo;",
        "&ldquo;Here is the December chart. The main risk is the unseen price level in November and December, which I state openly. Thanks for watching.&rdquo;"),
    H2("Suggested 2-minute timing"),
    table([["Segment", "Time", "What to keep"],
           ["1 Intro", "0:00 - 0:12", "Name and the forecasting point"],
           ["2 Findings", "0:12 - 0:40", "Price per mile, the quote_signal trap"],
           ["3 Data quality", "0:40 - 0:55", "One-line version"],
           ["4 Validation", "0:55 - 1:25", "Forward-in-time folds, Sep-Oct matches the horizon, no leakage"],
           ["5 Model", "1:25 - 1:48", "Boosted trees, error figure, no date features"],
           ["6 Code", "1:48 - 2:08", "Three files, one sentence each"],
           ["7 Close", "2:08 - 2:20", "December chart, honest risk"]], [110, 100, 260]),
    Spacer(1, 6),
    *TIP("If you run long, cut segment 3 down to one sentence and the December chart to a few seconds. Never cut the validation segment or the quote_signal finding: those are what show real thinking."),
    PageBreak()]

# ================================================================ part 10
QA = [
    ("Why did you not use a random train/test split?", "Because the task is forecasting. The validation months come after all the training months. A random split lets the model see the same months it is tested on, which gives scores that look great but mean nothing. "
     "I trained on the past and tested on the following months."),
    ("What is data leakage and where could it have happened here?", "Leakage is when information from the test data sneaks into training. The risky places were the median values used to fill blanks and the corrupted-row rule. "
     "I learn all of those from the training part of each fold only. The target-based corrupted-row mask is used on training rows for fitting, and on test rows only to report a second, clean error number."),
    ("Why is quote_signal excluded if it improves some folds?", "It improves error when it is informative (Sep-Oct 41.6 to 32.5) but its meaning flips between months, is noise in August, and is noise in the validation file. "
     "In August, the only month that looks like validation, it raises error from 40 to 108. A feature that works only when it happens to be informative is a risk, so I excluded it."),
    ("How do you know quote_signal is noise in validation?", "In training, its correlation with log distance is about plus or minus 0.8. In validation it is 0.01, and all three truck types have almost the same average (about 2.05), "
     "while true rate per mile differs by truck type. Also it is not present in the December inputs."),
    ("Why predict rate per mile and not the price directly?", "Distance ranges from 70 to about 3,000 miles, so total price has a huge range. Price per mile is much more stable, so the model learns the real drivers more easily. "
     "I convert back by multiplying by distance. In an early test, predicting the price directly gave about the same error (within a few dollars), so I kept rate per mile for stability and because it scales cleanly with distance."),
    ("How did you handle the corrupted prices?", "About 1.4 percent of training prices are scaled by roughly 0.2x or 2-5x. For each truck type I fit a trend of log rate per mile against log distance on the middle 90 percent, measure each row's distance from it "
     "with MAD, and drop rows beyond 4.5 MADs from training. It removed 677 rows against 670 that are clearly corrupted. I keep them in evaluation and report both error numbers."),
    ("Why not delete the corrupted rows from the test too?", "The real validation labels likely have the same corruption, so a fair estimate of final performance has to include them. I report both: clean rows and all rows."),
    ("What is MAD and why use it?", "Median absolute deviation: the median of how far values are from the median. Unlike standard deviation, extreme values barely change it, so it is safe to use for finding extreme values."),
    ("What does MAE mean and why this metric?", "Mean absolute error: the average miss in dollars. It is easy to explain and not dominated by a few huge errors. I also report RMSE, MAPE, R-squared and bias. The scorer's own metric is hidden, so I covered several."),
    ("Why is R-squared so high? Is that suspicious?", "Distance alone explains most of the price, so R-squared is high even for weak models. That is why I focus on dollar error and compare with a naive baseline (222 dollars) rather than celebrating R-squared."),
    ("Why did the error in June reach 150 dollars?", "In June the model had only five months of history while prices were rising, and a tree model cannot extrapolate a rising level. The bias column shows it under-predicted. It is the same risk that applies to November and December."),
    ("Why are the boosted models so similar?", "They are the same family on the same features, so they find almost the same patterns. The differences are inside the noise. That is why I averaged them rather than pretending one is truly better."),
    ("What does the ensemble add?", "About 0.7 dollars on Sep-Oct over LightGBM alone. It is a small, honest gain and a bit more stable. I am not claiming it is a breakthrough."),
    ("Did you tune hyperparameters?", "Not on the holdout. I used sensible fixed settings (for example 300 trees, learning rate 0.05) and only compared design choices. With more time I would tune with a nested forward-in-time search."),
    ("Why did you not use market_index?", "It follows price inside a month but not across months because there is a slow level drift. Using it raw with all history was the worst setup (Sep-Oct error 116 dollars). Using it with only the last three months was nearly tied overall but worse on the most realistic test, "
     "and it depends on how the index behaves in unseen months. I list a better way to use it as future work."),
    ("Why remove day-of-year and holiday features?", "With only January to October in training the model has never seen November or December. A yearly cycle makes December look like January, the cheapest month. In a test this pulled the December prediction down about 20 dollars."),
    ("How does the model handle the 8 unseen cities?", "It never uses city names. It uses coordinates, straight-line distance, direction and route distance, so a new city is just a new point. In unseen-city folds the mean error was about 68 dollars, similar to the time-based folds."),
    ("Is the December forecast trustworthy?", "The shape is sensible (a weekly wave from day of week) and the level is about 3 percent below September-October for similar Dry Van loads, which fits the weaker market in the validation file. "
     "But the true level for December cannot be known from training data, and I say that openly. The 90 percent band only covers errors seen in Jul-Oct."),
    ("Why not use a neural network or TabPFN?", "No GPU, TabPFN has a non-commercial license and a size limit near my data size, and there is little evidence tabular foundation models beat boosted trees on forward-in-time splits. "
     "My main risk is the price level, which a bigger model does not solve. So I chose simple, reproducible, well-understood models."),
    ("What would you do with more time?", "Use market_index safely for the within-month signal, tune hyperparameters with forward-in-time search, add uncertainty that also covers level shifts, and set up monthly retraining with monitoring of the price level."),
    ("How would you put this in production?", "Save the trained model and cleaning statistics together as one artifact, retrain on a schedule (monthly), monitor the average error and the price-level drift, and alert when bias moves away from zero. "
     "Right now predict.py retrains each run instead of loading a saved model, which is fine for this assessment."),
    ("How do you know the result is reproducible?", "Fixed random seeds, a rerun gives a byte-identical submission file, and a clean copy of the project reproduces it. There are also four basic tests."),
    ("What is the weakest part of your solution?", "I should be direct: the unknown price level in November and December. Also, half of my selection score uses the Sep-Oct fold I report, so that number is slightly optimistic. "
     "And I only tested crude ways of using market_index. I wrote all of this in the report."),
]
s += [H1("Part 10. Interview questions with ready answers"), P("Practise saying each answer in your own words. The structure is always: direct answer first, then one piece of evidence, then (if relevant) the honest limitation.")]
for i, (q, a) in enumerate(QA, 1):
    s += [KeepTogether([Paragraph(f"<b>Q{i}. {q}</b>", ParagraphStyle("q", parent=body, textColor=colors.HexColor(TEAL), spaceAfter=2, spaceBefore=4)), Paragraph(a, body)])]
s += [PageBreak()]

# ================================================================ part 11
s += [H1("Part 11. Cheat sheet"), H2("Numbers to remember"),
      table([["Item", "Value"],
             ["Training / validation size", "48,000 loads (Jan-Oct) / 12,000 loads (Nov-Dec)"],
             ["Corrupted prices", "670 rows (1.4%); my rule removes 677"],
             ["Negative weights", "292 train, 145 val"],
             ["Missing weight / market_index", "300 / 374 train, 165 / 249 val"],
             ["New cities in validation", "8 cities, 12% of validation rows"],
             ["Models compared", "10 model types, plus market_index and training-window variants (20 combinations in the grid)"],
             ["Final model", "Average of LightGBM, XGBoost, CatBoost, hybrid. No quote_signal, no market_index, no date-of-year features"],
             ["Sep-Oct error", f"{so['clean_mae']:.1f} dollars per load, {so['clean_mape']:.2f}%, R-squared {so['clean_r2']:.4f}; {so['raw_mae']:.0f} dollars on all rows"],
             ["Naive baseline", "About 222 dollars (average rate per mile x distance)"],
             ["Worst fold", "June, about 150 dollars (rising prices, short history)"],
             ["Unseen-city error", f"About {uc:.0f} dollars"],
             ["December", f"About {dec.predicted_rate.min():.0f} to {dec.predicted_rate.max():.0f} dollars, mean {dec.predicted_rate.mean():.0f}; 90% range {band['q05']:.2f}x to {band['q95']:.2f}x"]], [150, 320]),
      H2("Glossary"),
      table([["Term", "Plain meaning"],
             ["Forecasting", "Predicting the future from the past"],
             ["Out-of-time validation", "Testing on months that come after the training months"],
             ["Data leakage", "Test information accidentally used during training, giving fake-good scores"],
             ["Fold", "One train/test experiment"],
             ["Holdout", "A test period kept aside, never trained on"],
             ["Feature", "An input column the model uses"],
             ["Target", "The thing being predicted (rate per mile)"],
             ["Outlier / corrupted row", "A row whose value is wrong or extreme"],
             ["MAD", "Robust measure of spread that outliers cannot distort"],
             ["Gradient boosting", "Many small trees built in sequence, each fixing the previous errors"],
             ["Ensemble", "Averaging several models to cancel their separate mistakes"],
             ["Ablation", "Removing or changing one piece to see what it was worth"],
             ["MAE / RMSE / MAPE / R-squared / Bias", "Average miss / miss with big errors counted extra / miss in percent / share explained / average over- or under-prediction"],
             ["SHAP", "Per-prediction breakdown of how much each feature pushed the answer"],
             ["Haversine", "Straight-line distance between two coordinates on the globe"],
             ["Circuity", "Route miles divided by straight-line miles"],
             ["Level drift", "A slow change in the overall price level over time"],
             ["Distribution shift", "The new data behaving differently from the training data (quote_signal in validation)"]], [150, 320]),
      H2("Before you submit"),
      B("Record the Loom with camera on, 2 to 3 minutes, and put the link where the assessment asks."),
      B("Push the repo: validation_predictions.csv, the report PDF, requirements.txt, readme.md and the source folders."),
      B("Open the report PDF once and check it looks right. The LaTeX version is optional and uncompiled."),
      B("Re-read Part 1 (the one-minute story) and Part 10 (questions) the day of any live interview.")]

def _flat(x):
    for i in x:
        if isinstance(i, list):
            yield from _flat(i)
        else:
            yield i


s = list(_flat(s))
SimpleDocTemplate(str(R / "Project_Study_Guide_and_Loom_Script.pdf"), pagesize=A4, topMargin=44, bottomMargin=46, leftMargin=50, rightMargin=50,
                  title="Freight Rate Prediction - Study Guide and Loom Script", author="Faysal Mehrab Chowdhury").build(s, onFirstPage=footer, onLaterPages=footer)
print("wrote", R / "Project_Study_Guide_and_Loom_Script.pdf")
