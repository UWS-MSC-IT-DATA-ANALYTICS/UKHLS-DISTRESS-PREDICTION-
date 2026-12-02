"""
make_figure_4_1.py
Draws Figure 4.1 (flow of data and code through the project pipeline) and saves it as a PNG.
It uses no survey data: every number on the diagram is an aggregate count from run_log.txt.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(r"PATH\TO\Mental Health Prediction Project\pipeline_outputs\Images")
if not (OUT_DIR.parent.is_absolute() and OUT_DIR.parent.exists()):   # fallback when run elsewhere
    OUT_DIR = Path.cwd()
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "fig4_1_pipeline.png"

C = {"data": "#DCE9F5", "model": "#E3F1E0", "test": "#FBE5D6", "out": "#EDE7F3", "edge": "#404040"}
FIG_W, FIG_H = 8.6, 12.0
LINE = 2.12
TITLE = 2.2
PAD = 1.3
GAP = 2.6

fig = plt.figure(figsize=(FIG_W, FIG_H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, FIG_W * 10)
ax.set_ylim(0, FIG_H * 10)
ax.axis("off")


def height(title, body):
    return PAD + TITLE * len(title.split("\n")) + 0.6 + LINE * len(body.split("\n")) + PAD


def box(x, top, w, title, body, kind, align="center", h=None):
    h = h or height(title, body)
    y = top - h
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=C[kind], ec=C["edge"], lw=1.1))
    ax.text(x + w / 2, top - PAD, title, ha="center", va="top", fontsize=10.5, weight="bold",
            linespacing=1.15)
    tx = x + w / 2 if align == "center" else x + 2.2
    ax.text(tx, top - PAD - TITLE * len(title.split("\n")) - 0.6, body, ha=align, va="top",
            fontsize=9, linespacing=1.45)
    return y


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                                 lw=1.2, color=C["edge"], shrinkA=0, shrinkB=0))


L, R = 3, 83
MID = (L + R) / 2
top = FIG_H * 10 - 1.5

b = box(L, top, R - L, "1. Raw data (UK Data Service, End User Licence)",
        "UKHLS individual response files, Waves 12 to 15 (l_ to o_indresp.dta)\n"
        "Stored and processed on group members' own machines only", "data")
arrow(MID, b, MID, b - GAP); top = b - GAP

b = box(L, top, R - L, "2. Load, merge and clean",
        "Inner merge on pidp: balanced panel of 19,989 respondents\n"
        "Negative UKHLS codes set to missing\n"
        "384 without a Wave 15 GHQ-12 score excluded: analytic sample of 19,605\n"
        "Target: Wave 15 GHQ-12 caseness of 4 or more (3,986 at risk, 20.3%)", "data")
arrow(MID, b, MID, b - GAP); top = b - GAP

b = box(L, top, R - L, "3. Feature engineering (predictors from Waves 12 to 14 only)",
        "Static Wave 14 predictors and Wave 14 GHQ-12 scores\n"
        "Prior GHQ-12 scores (Waves 12 and 13), trajectory flags and GHQ trend\n"
        "Change features: income, loneliness and life satisfaction\n"
        "Three feature sets: full, static-only and no-GHQ", "data")
arrow(MID, b, MID, b - GAP); top = b - GAP

b = box(L, top, R - L, "4. Shared split (random seed 42)",
        "Stratified 85/15 split: training portion 16,664, test set 2,941\n"
        "Fold files from the training portion: 10-fold and 5-fold", "data")
top = b - GAP

TW = 56
train_body = ("Pipeline refitted inside every fold:\n"
              "   income capping, scaling, imputation, one-hot encoding,\n"
              "   oversampling (neural network only), classifier\n"
              "RQ1  Imputation: median, iterative, KNN\n"
              "        (listwise deletion as a reference only)\n"
              "RQ2  Feature sets: full, static-only, no-GHQ\n"
              "RQ3  Tuning: LR (grid search); RF, XGBoost, MLP\n"
              "        (randomised search)\n"
              "RQ5  Isotonic recalibration fitted on training data")
h_train = height("5. Training portion only (16,664)", train_body)
arrow(L + TW / 2, b, L + TW / 2, top)
arrow(R - 12, b, R - 12, top)
b_train = box(L, top, TW, "5. Training portion only (16,664)", train_body, "model", align="left")
b_test = box(L + TW + 4, top, R - L - TW - 4, "6. Test set (2,941)",
             "Held out; never\nused for tuning\nor selection", "test", h=h_train)
top = b_train - GAP
arrow(L + TW / 2, b_train, L + TW / 2, top)
arrow(R - 12, b_test, R - 12, top)

b = box(L, top, R - L, "7. Test-set evaluation (reported for each comparison)",
        "RQ3  Recall, precision, F1-score, AUC-ROC, PR-AUC, 1,000 bootstrap CIs\n"
        "        DeLong and McNemar tests with Bonferroni correction\n"
        "RQ4  SHAP values, Gini and permutation importance, LR coefficients\n"
        "RQ5  Brier score and reliability plots before and after recalibration\n"
        "Subgroup performance by sex", "model", align="left")
arrow(L + 19, b, L + 19, b - GAP)
arrow(R - 19, b, R - 19, b - GAP)
top = b - GAP
HW = (R - L - 4) / 2
box(L, top, HW, "outputs_to_share", "Aggregated tables, figures, run log", "out")
b = box(L + HW + 4, top, HW, "private_do_not_share", "Split IDs and fitted models (local dashboard)", "out")

ax.set_ylim(b - 1.5, FIG_H * 10)
fig.set_size_inches(FIG_W, (FIG_H * 10 - b + 1.5) / 10)
fig.savefig(OUT, dpi=200, facecolor="white")
print("saved", OUT)
