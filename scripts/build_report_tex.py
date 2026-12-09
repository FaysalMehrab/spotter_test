"""Write final_reports/report.tex (same content as the PDF) with numbers filled from cv_results.json.
Compile with:  cd final_reports && pdflatex report.tex   (run twice for cross-references)"""
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "final_reports"
cv = json.loads((R / "cv_results.json").read_text())
band = json.loads((R / "december_band.json").read_text())
dec = pd.read_csv(ROOT / "outputs" / "december_predictions_with_band.csv")
shutil.copy(ROOT / "scorer_results" / "candidate_december.png", R / "figures" / "score_candidate_december.png")


def g(model, mi="none", win="all"):
    return next(x for x in cv["grid"] if x["model"] == model and x["mi_mode"] == mi and x["window"] == win)


best = g(cv["best"]["model"], cv["best"]["mi_mode"], cv["best"]["window"])
lgbm = g("lgbm")
qs = cv["quote_signal_ablation"]["with_quote_signal"]
uc = sum(u["clean_mae"] for u in cv["unseen_city"]) / len(cv["unseen_city"])
so = best["folds"]["sep_oct"]
names = {"loglin": "Log-linear", "ridge": "Ridge", "rf": "Random Forest", "et": "Extra Trees", "hgb": "HistGradientBoosting",
         "lgbm": "LightGBM", "xgb": "XGBoost", "cat": "CatBoost", "hybrid": "Hybrid (log-linear + LightGBM)",
         "ensemble": "Ensemble (average of 4 boosted)"}

model_rows = "\n".join(
    f"{names[x['model']]} & {x['monthly_mean_clean_mae']:.1f} & {x['sep_oct_clean_mae']:.1f} & {x['selection_score']:.1f} \\\\"
    for x in sorted([x for x in cv["grid"] if x["mi_mode"] == "none" and x["window"] == "all"], key=lambda r: r["selection_score"]))
fold_names = {"2025-06": "Jun", "2025-07": "Jul", "2025-08": "Aug", "2025-09": "Sep", "2025-10": "Oct", "sep_oct": "Sep--Oct holdout"}
acc_rows = "\n".join(
    f"{fold_names[k]} & {v['clean_mae']:.1f} & {v['clean_rmse']:.1f} & {v['clean_mape']:.2f} & {v['clean_r2']:.4f} & {v['clean_bias']:+.1f} & {v['raw_mae']:.1f} \\\\"
    for k, v in best["folds"].items())


def fig(name, caption, width="0.9"):
    return (f"\\begin{{figure}}[H]\n\\centering\n\\includegraphics[width={width}\\linewidth]{{figures/{name}}}\n"
            f"\\caption{{{caption}}}\n\\end{{figure}}\n")


tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.3cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,graphicx,float,booktabs,array,microtype,hyperref}
\usepackage{xcolor}
\hypersetup{colorlinks=true,linkcolor=teal!60!black,urlcolor=teal!60!black}
\setlength{\parskip}{0.5em}\setlength{\parindent}{0pt}
\title{Freight Rate Prediction\\\large Approach and Validation}
\author{Faysal Mehrab Chowdhury\\
\href{mailto:faysalmehrabchowdhury@gmail.com}{faysalmehrabchowdhury@gmail.com}\\
\href{https://github.com/FaysalMehrab/spotter_test}{github.com/FaysalMehrab/spotter\_test}}
\date{}
\begin{document}
\maketitle

\section*{Summary}
I predict the posted rate of 12{,}000 November--December loads from January--October data. On a held-out Sep--Oct test, which has the same
two-month horizon, the final model misses by about \textbf{\$%(mae).0f per load (%(mape).1f\%%, $R^2=%(r2).3f$)} on loads averaging about \$2{,}360.
Four things mattered most: (1) validating strictly forward in time, (2) refusing to use \texttt{quote\_signal}, whose meaning changes from month to month,
(3) removing the corrupted rows from training, and (4) not letting calendar features pretend that December looks like January.

\section{The problem and what the data looks like}
Labelled data ends on 31~Oct and the loads to price start on 1~Nov, so this is forecasting. A random split would look excellent and say nothing about
November and December. Rate per mile falls steadily with distance (correlation about $-0.79$ with log distance), and Reefer and Flatbed loads cost
more per mile than Dry Van, so I model rate per mile and multiply by distance at the end.

%(f1)s
\textbf{\texttt{quote\_signal} is a trap.} In Jan--Mar, Jun and Sep it follows rate per mile closely. In Apr, May, Jul and Oct the relationship is flipped
(it behaves like roughly 4.15 minus the rate). In August it is pure noise. In the validation file it is also noise (correlation with log distance 0.01,
against about 0.8 in the clean training months) and it is missing from the December inputs.
%(f2)s

\section{Data-quality issues and how I handled them}
\begin{center}\small
\begin{tabular}{p{5.2cm}p{3.2cm}p{6.2cm}}
\toprule
Issue & Size (train / val) & Treatment \\
\midrule
Negative weights (sign flipped) & 292 / 145 rows & \texttt{abs(weight)} plus a flag column \\
Missing weight & 300 / 165 & Equipment median from the training fold, plus a flag \\
Missing \texttt{market\_index} & 374 / 249 & Same-day median plus a flag \\
Corrupted target (rate scaled about 0.2$\times$ or 2--5$\times$) & 670 rows (1.4\%%) & Removed from training only, using a robust MAD rule fitted inside each training fold \\
Cities never seen in training & 8 cities, 12\%% of val rows & Use coordinates and route geometry, not city names \\
\bottomrule
\end{tabular}
\end{center}
%(f3)s
The MAD rule removed 677 rows against the 670 that are clearly corrupted, so it is close to exact. I never drop rows from the evaluation side. Instead I
report error on non-corrupted (``clean'') loads and on all rows, because the validation labels very likely contain the same corruption and nothing can predict it.

\section{Validation design}
No random K-fold anywhere. Each fold trains on all earlier months and tests on the next one (June, July, August, September, October), plus a two-month
Sep--Oct holdout that mimics the Nov--Dec job. All cleaning statistics are learned from the training fold only. Unseen-city folds hold out pickup cities
(and drop them as destinations in training) to check generalisation to new places. I chose the final setup with one rule written down in advance:
score $=$ half the average monthly error plus half the Sep--Oct error, measured as mean absolute error (MAE) on clean loads. Hyperparameters were not tuned on the holdout.
%(f4)s

\section{Models compared}
I tried ten model setups: a log-linear model, Ridge, Random Forest, Extra Trees, scikit-learn HistGradientBoosting, LightGBM, XGBoost, CatBoost, a hybrid
(log-linear backbone plus LightGBM on its residual), and a simple average of the four boosted variants (LightGBM, XGBoost, CatBoost, hybrid). I also tested how to
use \texttt{market\_index} (raw, relative to its trailing mean, or not at all) and whether to train on all history or only the last three months.
%(f5)s
\begin{center}\small
\begin{tabular}{lrrr}
\toprule
Model (no \texttt{market\_index}, all history) & Monthly MAE \$ & Sep--Oct MAE \$ & Score \\
\midrule
%(model_rows)s
\bottomrule
\end{tabular}
\end{center}
\textbf{What I take from it.} All gradient-boosted models land within about \$1 of each other, which is inside the noise, so the choice between them is not a big deal.
They clearly beat Random Forest, Extra Trees, Ridge and the log-linear model, and the order is the same in the monthly folds, so it is not a one-fold fluke.
I use the average of four boosted models because it is marginally best by my rule (\$%(mae).1f versus \$%(lg).1f for LightGBM alone) and averaging makes predictions a little more stable.
The hybrid did not fix the level drift in the early folds; I mention it because it was a reasonable idea that did not pay off.

\textbf{Three decisions that went against my first instinct.}
\begin{itemize}
\item \textbf{No calendar/seasonal features.} Day-of-year and holiday terms looked sensible, but with only Jan--Oct in training they map December onto January, the cheapest month.
In a test they pulled the December lane prediction down by about \$20 (roughly 2.5\%%). Only day of week stays (a small, repeatable effect of about $\pm1\%%$).
\item \textbf{No \texttt{market\_index}.} Within one month it tracks rate very well, but across months there is a slow level drift it does not explain (Figure~1).
Raw \texttt{market\_index} with all history was the worst setup (Sep--Oct error \$%(raw_all).0f). Raw with only the last three months was close (score %(raw_3m).1f versus %(lg_score).1f)
but worse on Sep--Oct, the closest test to Nov--Dec, and relies on extrapolating the index.
\item \textbf{No \texttt{quote\_signal}.} It helps in most folds (Sep--Oct error %(qs_so).1f with it versus %(lg).1f without). But in August, the one fold that looks like the
validation data, it makes things much worse (%(qs_aug).0f versus %(lg_aug).0f). I accept a small loss where it works to avoid a big loss where it does not.
\end{itemize}
%(f6)s

\section{How accurate is it?}
Per test period, on clean loads (bias $=$ average prediction minus actual; the last column includes the corrupted labels):
\begin{center}\small
\begin{tabular}{lrrrrrr}
\toprule
Test period & MAE \$ & RMSE \$ & MAPE \%% & $R^2$ & Bias \$ & MAE all rows \$ \\
\midrule
%(acc_rows)s
\bottomrule
\end{tabular}
\end{center}
%(f7)s
%(f8)s
Unseen-city folds give a mean error of \$%(uc).0f, in line with the time-based folds, so new cities are not the main risk. The model is driven mostly by equipment type, route distance and weight (Figure~9).
%(f9)s

\section{Fixed December chart (produced by the provided \texttt{score.py})}
%(f10)s
Predictions run from about \$%(dmin).0f to \$%(dmax).0f (mean about \$%(dmean).0f) with a weekly pattern, higher mid-week and lower at the weekend. Dry Van loads of 300--420 miles, scaled to 360 miles,
averaged about \$847 in September and \$855 in October, so December sits about 3\%% lower, in line with the lower market conditions in the validation file.
%(f11)s

\section{Limitations}
\begin{itemize}
\item The biggest unknown is the overall price level in Nov--Dec. In the earliest fold (June) the model under-predicted by about \$150 because rates were rising; in Sep--Oct the average bias is about $-\$16$.
The 90\%% band reflects errors seen in Jul--Oct and would not cover a larger level shift.
\item About 1.4\%% of validation labels are probably corrupted. Error on all rows (about \$%(raw).0f MAE on Sep--Oct) is therefore much higher than on clean rows.
\item With more time I would look for a safe way to use \texttt{market\_index} for the within-month signal without the cross-month drift.
\item I did not try tabular foundation models (for example TabPFN): they need a GPU, carry a non-commercial license, and are not clearly better on forward-in-time splits.
\end{itemize}
\end{document}
"""
vals = dict(
    mae=so["clean_mae"], mape=so["clean_mape"], r2=so["clean_r2"], lg=lgbm["folds"]["sep_oct"]["clean_mae"], lg_aug=lgbm["folds"]["2025-08"]["clean_mae"],
    lg_score=lgbm["selection_score"], raw_all=g("lgbm", "raw", "all")["sep_oct_clean_mae"], raw_3m=g("lgbm", "raw", "3m")["selection_score"],
    qs_so=qs["sep_oct"]["clean_mae"], qs_aug=qs["2025-08"]["clean_mae"], uc=uc, raw=so["raw_mae"], model_rows=model_rows, acc_rows=acc_rows,
    dmin=dec.predicted_rate.min(), dmax=dec.predicted_rate.max(), dmean=dec.predicted_rate.mean(),
    f1=fig("r1_timeline.png", r"The average price level drifts through the year, and \texttt{market\_index} does not move with it (it peaks in May--June, then falls much faster than prices do). This slow drift is the main source of uncertainty for Nov--Dec.", "0.8"),
    f2=fig("fig1_quote_signal_trap.png", r"Left: correlation of rate per mile with \texttt{quote\_signal} by month (teal positive, red flipped, amber noise). Right: its correlation with log distance, about zero in validation.", "0.9"),
    f3=fig("r2_data_quality.png", "Corrupted targets (left, red = removed from training), weight sign flips before and after (middle), issue counts (right)."),
    f4=fig("r3_validation_design.png", "Folds used for validation. Teal = training months, red = test months, hatched = the real Nov--Dec prediction.", "0.8"),
    f5=fig("r4_model_comparison.png", "Left: model families. Right: \\texttt{market\\_index} and training-window ablation. Teal = Sep--Oct holdout, grey = average of the monthly folds. Lower is better."),
    f6=fig("r5_quote_signal_ablation.png", r"Adding \texttt{quote\_signal} helps in informative months and hurts badly in August, the noise regime that validation resembles.", "0.7"),
    f7=fig("r6_predicted_vs_actual.png", "Sep--Oct holdout: predicted vs actual rate per load (left) and the daily average rate per mile (right)."),
    f8=fig("r7_error_breakdown.png", "Error is similar across distance bands (slightly higher on short hauls) and highest for Flatbed.", "0.85"),
    f9=fig("r8_feature_importance.png", "Mean absolute SHAP contribution (LightGBM member), in dollars of rate per mile.", "0.6"),
    f10=fig("score_candidate_december.png", r"Output of \texttt{score.py} for the fixed Lexington to Fort Wayne Dry Van load.", "0.85"),
    f11=fig("r9_december_band.png", f"The same prediction with an empirical 90\\% band ({band['q05']:.2f}$\\times$ to {band['q95']:.2f}$\\times$), taken from Jul--Oct out-of-time errors on similar loads (n={band['n']}). This is my own addition; the \\texttt{{score.py}} chart is unchanged.", "0.85"),
)
# the template uses %% only where a literal % must survive the % formatting step
(R / "report.tex").write_text(tex % vals, encoding="utf-8")
print("wrote", R / "report.tex")
