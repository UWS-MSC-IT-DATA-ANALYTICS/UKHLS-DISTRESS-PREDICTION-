"""
UKHLS mental health forecasting pipeline (Waves 12-14 -> Wave 15)
==================================================================
Implements the approved group design:
  * target   : Wave 15 GHQ-12 caseness score (scghq2_dv) >= 4  (Pierce et al., 2020)
  * split    : one stratified 85/15 train/test split, seed 42, plus 10-fold and 5-fold files
  * pipeline : every preprocessing step (capping, scaling, imputation, oversampling)
               is fitted on training data only
  * RQ1      : standard vs model-based imputation (listwise deletion as a reference only)
  * RQ2      : full vs static-only vs no-GHQ feature sets (ablation)
  * RQ3      : tuned LR, RF, XGBoost, MLP on the shared test set + DeLong / McNemar tests
  * RQ4      : SHAP values and permutation importance
  * RQ5      : calibration (Brier score, calibration curves, isotonic recalibration)
  * fairness : test-set performance by sex

HOW TO RUN
----------
1. Install packages (once):
       pip install pandas numpy scipy scikit-learn xgboost imbalanced-learn shap matplotlib joblib
2. Edit the CONFIG section below: DATA_DIR and, if needed, the file and variable names.
3. Run:   python ukhls_pipeline.py
   Optional quick test first:   python ukhls_pipeline.py --quick
   (--quick uses small searches so you can check that everything runs end to end.)
   In Jupyter: paste the whole file into one cell. QUICK_TEST at the bottom of the
   file controls the mode (True = quick test, False = full run).

OUTPUTS
-------
  outputs_to_share/   aggregated tables (CSV), figures (PNG), run_log.txt, environment.txt
                      -> these contain NO individual-level records and can be shared with the group.
  private_do_not_share/  split file (pidp lists) and saved models
                      -> keep these on your own machine (UK Data Service licence).
"""

import argparse
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (needed for IterativeImputer)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, PredefinedSplit, RandomizedSearchCV,
                                     StratifiedKFold, cross_validate, train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# CONFIG  -  edit this section
# =============================================================================
# Folder holding the Wave 12-15 .dta files. If unsure, leave as is: the script also searches
# this folder's parent, your Desktop, Downloads, Documents and OneDrive (with subfolders).
DATA_DIR = r"PATH\TO\UKDA-6614-stata\stata\stata14_se\ukhls"   # folder with l_ to o_indresp.dta
OUT_DIR = r"PATH\TO\pipeline_outputs"

# Individual response files. Wave 12 = l_, 13 = m_, 14 = n_, 15 = o_.
# The script searches DATA_DIR (and its subfolders) for these names.
FILES = {12: "l_indresp.dta", 13: "m_indresp.dta", 14: "n_indresp.dta", 15: "o_indresp.dta"}
WAVE_PREFIX = {12: "l_", 13: "m_", 14: "n_", 15: "o_"}

ID_VAR = "pidp"
GHQ_LIKERT = "scghq1_dv"      # GHQ-12 Likert score, 0-36
GHQ_CASENESS = "scghq2_dv"    # GHQ-12 caseness score, 0-12
CASENESS_THRESHOLD = 4        # >= 4 = at risk

# Predictor variables (without wave prefix). Any variable not found in the files is
# dropped with a warning, so the script still runs; check run_log.txt for the list.
NUMERIC_VARS = [
    "age_dv",        # age
    "fimnnet_dv",    # net monthly personal income
    "nchild_dv",     # number of own children in household
    "sclfsato",      # life satisfaction (1-7)
    "sclonely",      # loneliness (1-3)
    "sf12mcs_dv",    # SF-12 mental component score
    "sf12pcs_dv",    # SF-12 physical component score
    "scsf1",         # self-rated general health (1-5)
    # bmi_dv is not in this UKHLS release (checked 4 Nov 2026), so BMI is not used
]
CATEGORICAL_VARS = [
    "sex_dv", "ethn_dv", "gor_dv", "urban_dv", "marstat_dv",
    "jbstat", "hiqual_dv", "smoker", "health",
]
INCOME_VARS = ["fimnnet_dv"]          # capped at the 1st/99th percentile (fitted on training data)
BMI_VAR = "bmi_dv"                     # values outside 12-60 set to missing
SEX_VAR = "sex_dv"                     # used for the subgroup check (1 = male, 2 = female)
LONGITUDINAL_WEIGHT = "indinub_lw"     # Wave 15 longitudinal weight (optional; set None to skip)

SEED = 42
TEST_SIZE = 0.15
N_ITER = {"rf": 30, "xgb": 40, "mlp": 20}
N_BOOT = 1000
SHAP_SAMPLE = 500        # test rows used for SHAP
SHAP_KERNEL_SAMPLE = 150 # rows for the (slow) neural-network KernelExplainer
N_JOBS = 2

# =============================================================================
# helpers: folders, logging
# =============================================================================
OUT = Path(OUT_DIR)
SHARE = OUT / "outputs_to_share"
PRIVATE = OUT / "private_do_not_share"
FIG = SHARE / "figures"
for d in (SHARE, PRIVATE, FIG):
    d.mkdir(parents=True, exist_ok=True)
LOG_PATH = SHARE / "run_log.txt"


def log(msg=""):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def save_table(df, name):
    path = SHARE / f"{name}.csv"
    df.to_csv(path, index=False)
    log(f"   saved table: {path.name}")


def write_environment():
    import sklearn
    lines = [f"python {platform.python_version()}", f"platform {platform.platform()}"]
    for mod in ["pandas", "numpy", "scipy", "sklearn", "xgboost", "imblearn", "shap", "matplotlib"]:
        try:
            m = __import__(mod)
            lines.append(f"{mod} {m.__version__}")
        except Exception as exc:  # pragma: no cover
            lines.append(f"{mod} NOT AVAILABLE ({exc})")
    (SHARE / "environment.txt").write_text("\n".join(lines), encoding="utf-8")
    log("Package versions written to environment.txt")


# =============================================================================
# 1. LOAD AND MERGE
# =============================================================================
_FOUND = {}


def find_file(name):
    """Looks for the file in DATA_DIR first, then searches the usual places on this computer
    (the project folder, Desktop, Downloads, Documents, OneDrive), including subfolders such as
    the UKDA-6614-stata/stata/.../ukhls folder that the UK Data Service download creates."""
    if name in _FOUND:
        return _FOUND[name]
    stem = Path(name).stem                      # e.g. 'l_indresp'
    home = Path.home()
    roots = [Path(DATA_DIR), Path(DATA_DIR).parent, home / "Desktop", home / "Downloads",
             home / "Documents", home / "OneDrive"]
    seen = set()
    for root in roots:
        if not root.exists() or root in seen:
            continue
        seen.add(root)
        direct = root / name
        if direct.exists():
            _FOUND[name] = direct
            return direct
        hits = sorted(root.rglob(f"{stem}*.dta"), key=lambda p: len(str(p)))
        hits = [h for h in hits if h.stem.lower() == stem.lower()]
        if hits:
            _FOUND[name] = hits[0]
            log(f"   found {name} at {hits[0]}")
            return hits[0]
    sys.exit(
        f"ERROR: could not find {name}.\n"
        f"Searched {', '.join(str(r) for r in seen)} and their subfolders.\n"
        "Find the folder that holds l_indresp.dta (it is usually inside the UK Data Service download,\n"
        "e.g. ...\\UKDA-6614-stata\\stata\\stata13_se\\ukhls) and paste that folder path into DATA_DIR.")


def stata_columns(path):
    with pd.read_stata(path, iterator=True) as reader:
        return list(reader.variable_labels().keys())


def load_wave(wave, wanted):
    path = find_file(FILES[wave])
    pre = WAVE_PREFIX[wave]
    available = set(stata_columns(path))
    cols = [ID_VAR] + [pre + v for v in wanted if pre + v in available]
    missing = [v for v in wanted if pre + v not in available]
    df = pd.read_stata(path, columns=cols, convert_categoricals=False)
    df.columns = [c if c == ID_VAR else c[len(pre):] + f"_w{wave}" for c in df.columns]
    log(f"Wave {wave}: {len(df):,} respondents, {len(cols) - 1} variables loaded from {path.name}")
    if missing:
        log(f"   NOTE wave {wave}: not found and skipped -> {missing}")
    return df, missing


def load_and_merge():
    base = NUMERIC_VARS + CATEGORICAL_VARS + [GHQ_LIKERT, GHQ_CASENESS]
    wave_frames, counts, missing_all = {}, {}, {}
    for w in (12, 13, 14):
        wave_frames[w], missing_all[w] = load_wave(w, base)
        counts[f"wave_{w}"] = len(wave_frames[w])
    w15_vars = [GHQ_LIKERT, GHQ_CASENESS] + ([LONGITUDINAL_WEIGHT] if LONGITUDINAL_WEIGHT else [])
    wave_frames[15], missing_all[15] = load_wave(15, w15_vars)
    counts["wave_15"] = len(wave_frames[15])

    df = wave_frames[12]
    for w in (13, 14, 15):
        df = df.merge(wave_frames[w], on=ID_VAR, how="inner")
    counts["present_all_four_waves"] = len(df)
    log(f"Balanced panel (present in all four waves): {len(df):,}")

    # UKHLS negative codes (-1, -2, -7, -8, -9 and similar) are missing values
    num_cols = [c for c in df.columns if c != ID_VAR]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
    df[num_cols] = df[num_cols].mask(df[num_cols] < 0)

    # implausible BMI -> missing (not deleted)
    for w in (12, 13, 14):
        col = f"{BMI_VAR}_w{w}"
        if col in df:
            bad = ~df[col].between(12, 60) & df[col].notna()
            df.loc[bad, col] = np.nan
            if bad.sum():
                log(f"   {bad.sum()} implausible BMI values at wave {w} set to missing")

    # target: never imputed
    tcol = f"{GHQ_CASENESS}_w15"
    if tcol not in df:
        sys.exit("ERROR: Wave 15 GHQ caseness score not found. Check GHQ_CASENESS.")
    before = len(df)
    df = df[df[tcol].notna()].copy()
    counts["excluded_missing_target"] = before - len(df)
    df["target"] = (df[tcol] >= CASENESS_THRESHOLD).astype(int)
    counts["analytic_sample"] = len(df)
    counts["at_risk_n"] = int(df["target"].sum())
    counts["at_risk_pct"] = round(100 * df["target"].mean(), 2)
    log(f"Analytic sample: {len(df):,}; at risk (caseness >= {CASENESS_THRESHOLD}): "
        f"{counts['at_risk_n']:,} ({counts['at_risk_pct']}%)")

    wcol = f"{LONGITUDINAL_WEIGHT}_w15" if LONGITUDINAL_WEIGHT else None
    if wcol and wcol in df and df[wcol].fillna(0).sum() > 0:
        w = df[wcol].fillna(0)
        counts["at_risk_pct_weighted"] = round(100 * np.average(df["target"], weights=w), 2)
        counts["n_with_positive_weight"] = int((w > 0).sum())
        log(f"Weighted at-risk prevalence (longitudinal weight): {counts['at_risk_pct_weighted']}%")
    return df, counts, missing_all


# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================
def available(df, var, wave):
    return f"{var}_w{wave}" in df.columns


def build_features(df):
    feats = pd.DataFrame(index=df.index)
    num_static, cat_static = [], []

    # static Wave 14 predictors
    for v in NUMERIC_VARS:
        if available(df, v, 14):
            feats[f"{v}_w14"] = df[f"{v}_w14"]
            num_static.append(f"{v}_w14")
    for v in CATEGORICAL_VARS:
        if available(df, v, 14):
            feats[f"{v}_w14"] = df[f"{v}_w14"]
            cat_static.append(f"{v}_w14")
    ghq_w14 = []
    for v in (GHQ_LIKERT, GHQ_CASENESS):
        if available(df, v, 14):
            feats[f"{v}_w14"] = df[f"{v}_w14"]
            ghq_w14.append(f"{v}_w14")

    # prior-wave GHQ scores
    ghq_prior = []
    for w in (12, 13):
        for v in (GHQ_LIKERT, GHQ_CASENESS):
            if available(df, v, w):
                feats[f"{v}_w{w}"] = df[f"{v}_w{w}"]
                ghq_prior.append(f"{v}_w{w}")

    # trajectory flags (same threshold as the target)
    risk = {w: (df[f"{GHQ_CASENESS}_w{w}"] >= CASENESS_THRESHOLD).astype(float)
               .where(df[f"{GHQ_CASENESS}_w{w}"].notna()) for w in (12, 13, 14)}
    allobs = risk[12].notna() & risk[13].notna() & risk[14].notna()
    feats["persistent_risk"] = ((risk[12] == 1) & (risk[13] == 1) & (risk[14] == 1)).astype(float).where(allobs)
    feats["new_onset_w14"] = ((risk[12] == 0) & (risk[13] == 0) & (risk[14] == 1)).astype(float).where(allobs)
    feats["recovery"] = ((risk[12] == 1) & (risk[14] == 0)).astype(float).where(risk[12].notna() & risk[14].notna())
    # OLS slope over equally spaced waves 12, 13, 14 = (y14 - y12) / 2
    feats["ghq_trend"] = (df[f"{GHQ_LIKERT}_w14"] - df[f"{GHQ_LIKERT}_w12"]) / 2
    traj_ghq = ["persistent_risk", "new_onset_w14", "recovery", "ghq_trend"]

    # change features (Wave 14 minus Wave 12)
    change = []
    for v, name in (("fimnnet_dv", "income_change"), ("sclonely", "loneliness_change"),
                    ("sclfsato", "lifesat_change")):
        if available(df, v, 14) and available(df, v, 12):
            feats[name] = df[f"{v}_w14"] - df[f"{v}_w12"]
            change.append(name)

    num_full = num_static + ghq_w14 + ghq_prior + traj_ghq + change
    ghq_all = set(ghq_w14 + ghq_prior + traj_ghq)
    sets = {
        "full": (num_full, cat_static),
        "static_only": (num_static + ghq_w14, cat_static),     # keeps the Wave 14 GHQ score
        "no_ghq": ([c for c in num_full if c not in ghq_all], cat_static),
    }
    income_cols = [c for c in feats.columns if any(c.startswith(i) for i in INCOME_VARS)] + \
                  (["income_change"] if "income_change" in feats else [])
    return feats, sets, income_cols


# =============================================================================
# 3. PREPROCESSING PIECES
# =============================================================================
class QuantileCapper(BaseEstimator, TransformerMixin):
    """Caps columns at the 1st and 99th percentiles learned from the training data."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        return np.clip(X, self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def make_imputer(kind):
    if kind == "standard":
        return SimpleImputer(strategy="median")
    if kind == "iterative":
        return IterativeImputer(max_iter=10, random_state=SEED)
    if kind == "knn":
        return KNNImputer(n_neighbors=5)
    raise ValueError(kind)


def make_preprocessor(num_cols, cat_cols, income_cols, imputer="standard"):
    inc = [c for c in num_cols if c in income_cols]
    other = [c for c in num_cols if c not in income_cols]
    transformers = []
    if other:
        transformers.append(("num", Pipeline([("scale", StandardScaler()),
                                              ("impute", make_imputer(imputer))]), other))
    if inc:
        transformers.append(("income", Pipeline([("cap", QuantileCapper()),
                                                 ("scale", StandardScaler()),
                                                 ("impute", make_imputer(imputer))]), inc))
    if cat_cols:
        transformers.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                              ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                                       sparse_output=False))]), cat_cols))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


# =============================================================================
# 4. METRICS AND STATISTICAL TESTS
# =============================================================================
def metric_row(y, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "auc_roc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "accuracy": accuracy_score(y, pred),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "brier": brier_score_loss(y, prob),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def bootstrap_ci(y, prob, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    keys = ["recall", "precision", "f1", "auc_roc", "pr_auc", "accuracy"]
    draws = {k: [] for k in keys}
    y = np.asarray(y)
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        m = metric_row(y[idx], prob[idx])
        for k in keys:
            draws[k].append(m[k])
    return {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in draws.items()}


def _midrank(x):
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1)
        i = j
    out = np.empty(n)
    out[order] = t + 1
    return out


def delong_test(y, p1, p2):
    """DeLong test for two correlated AUCs (fast algorithm of Sun and Xu, 2014)."""
    y = np.asarray(y)
    order = np.argsort(-y, kind="mergesort")      # positives first
    m = int(y.sum())
    n = len(y) - m
    preds = np.vstack([np.asarray(p1), np.asarray(p2)])[:, order]
    k = preds.shape[0]
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(preds[r, :m])
        ty[r] = _midrank(preds[r, m:])
        tz[r] = _midrank(preds[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / np.sqrt(var) if var > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    return aucs[0], aucs[1], z, p


def mcnemar_test(y, pred1, pred2):
    c1 = pred1 == y
    c2 = pred2 == y
    b = int(np.sum(c1 & ~c2))
    c = int(np.sum(~c1 & c2))
    if b + c == 0:
        return b, c, 0.0, 1.0
    if b + c < 25:
        p = stats.binomtest(min(b, c), b + c, 0.5).pvalue
        return b, c, np.nan, p
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, chi2, stats.chi2.sf(chi2, 1)


def cohens_h(p1, p2):
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


# =============================================================================
# 5. MODELS
# =============================================================================
def lr_pipe(prep):
    return Pipeline([("prep", prep), ("clf", LogisticRegression(solver="lbfgs", max_iter=2000,
                                                                class_weight="balanced"))])


def rf_pipe(prep):
    return Pipeline([("prep", prep), ("clf", RandomForestClassifier(random_state=SEED, n_jobs=N_JOBS,
                                                                    class_weight="balanced"))])


def xgb_pipe(prep, spw):
    from xgboost import XGBClassifier
    return Pipeline([("prep", prep), ("clf", XGBClassifier(random_state=SEED, n_jobs=N_JOBS,
                                                           eval_metric="logloss",
                                                           scale_pos_weight=spw,
                                                           tree_method="hist"))])


def mlp_pipe(prep):
    from imblearn.over_sampling import RandomOverSampler
    from imblearn.pipeline import Pipeline as ImbPipeline
    return ImbPipeline([("prep", prep), ("over", RandomOverSampler(random_state=SEED)),
                        ("clf", MLPClassifier(solver="adam", early_stopping=True,
                                              validation_fraction=0.1, max_iter=500,
                                              random_state=SEED))])


GRIDS = {
    "lr": {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100]},
    "rf": {"clf__n_estimators": [100, 200, 300, 500],
           "clf__max_depth": [None, 5, 10, 15, 20, 30],
           "clf__min_samples_leaf": [1, 2, 5, 10],
           "clf__max_features": ["sqrt", "log2", 0.3]},
    "xgb": {"clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "clf__max_depth": [3, 5, 7, 9],
            "clf__n_estimators": [100, 200, 300],
            "clf__subsample": [0.7, 0.8, 1.0],
            "clf__colsample_bytree": [0.7, 0.8, 1.0],
            "clf__reg_lambda": [0, 1, 5]},
    "mlp": {"clf__hidden_layer_sizes": [(64, 32), (128, 64), (128, 64, 32)],
            "clf__activation": ["relu", "tanh"],
            "clf__learning_rate": ["constant", "adaptive"],
            "clf__alpha": [0.0001, 0.001, 0.01]},
}


def pretty(name):
    return {"lr": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost",
            "mlp": "Neural Network (MLP)"}[name]


# =============================================================================
# 6. MAIN
# =============================================================================
def main(quick=False):
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    t0 = time.time()
    log("UKHLS pipeline started" + ("  (QUICK TEST MODE)" if quick else ""))
    write_environment()
    n_iter = {k: (3 if quick else v) for k, v in N_ITER.items()}
    n_boot = 100 if quick else N_BOOT

    # ---------------- data ----------------
    df, counts, missing_vars = load_and_merge()
    feats, sets, income_cols = build_features(df)
    y = df["target"].values
    ids = df[ID_VAR].values

    # ---------------- shared split + fold files ----------------
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    Xtr, Xte, ytr, yte = feats.iloc[tr], feats.iloc[te], y[tr], y[te]
    f10 = np.empty(len(tr), dtype=int)
    f5 = np.empty(len(tr), dtype=int)
    for k, (_, v) in enumerate(StratifiedKFold(10, shuffle=True, random_state=SEED).split(Xtr, ytr)):
        f10[v] = k
    for k, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr, ytr)):
        f5[v] = k
    pd.DataFrame({ID_VAR: ids[tr], "fold10": f10, "fold5": f5}).to_csv(PRIVATE / "split_train_folds.csv", index=False)
    pd.DataFrame({ID_VAR: ids[te]}).to_csv(PRIVATE / "split_test_ids.csv", index=False)
    cv10, cv5 = PredefinedSplit(f10), PredefinedSplit(f5)
    counts.update({"train_n": len(tr), "test_n": len(te),
                   "train_at_risk_pct": round(100 * ytr.mean(), 2),
                   "test_at_risk_pct": round(100 * yte.mean(), 2)})
    log(f"Split: train {len(tr):,} / test {len(te):,} (seed {SEED}); fold files saved privately")

    # sample description and missingness (aggregated only)
    save_table(pd.DataFrame([counts]), "01_sample_flow")
    miss = (feats.iloc[tr].isna().mean() * 100).round(2).rename("pct_missing_train").reset_index()
    miss.columns = ["feature", "pct_missing_train"]
    save_table(miss.sort_values("pct_missing_train", ascending=False), "02_missingness_train")
    (SHARE / "variables_not_found.json").write_text(json.dumps({str(k): v for k, v in missing_vars.items()}, indent=1))

    num_full, cat = sets["full"]
    prep_std = make_preprocessor(num_full, cat, income_cols, "standard")
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))

    # ---------------- RQ3 step A: tune baselines ----------------
    log("RQ3: tuning Logistic Regression (grid over C, 10-fold)")
    lr_s = GridSearchCV(lr_pipe(prep_std), GRIDS["lr"], scoring="roc_auc", cv=cv10, n_jobs=N_JOBS)
    lr_s.fit(Xtr, ytr)
    log(f"   best LR {lr_s.best_params_}  CV AUC {lr_s.best_score_:.4f}")
    log(f"RQ3: tuning Random Forest (random search, {n_iter['rf']} settings, 10-fold)")
    rf_s = RandomizedSearchCV(rf_pipe(prep_std), GRIDS["rf"], n_iter=n_iter["rf"], scoring="roc_auc",
                              cv=cv10, random_state=SEED, n_jobs=N_JOBS)
    rf_s.fit(Xtr, ytr)
    log(f"   best RF {rf_s.best_params_}  CV AUC {rf_s.best_score_:.4f}")
    ref_params = {"lr": {k.replace("clf__", ""): v for k, v in lr_s.best_params_.items()},
                  "rf": {k.replace("clf__", ""): v for k, v in rf_s.best_params_.items()}}
    (SHARE / "reference_model_settings.json").write_text(json.dumps(ref_params, indent=1, default=str))

    def reference_models(prep):
        lr = lr_pipe(clone(prep))
        lr.set_params(**{f"clf__{k}": v for k, v in ref_params["lr"].items()})
        rf = rf_pipe(clone(prep))
        rf.set_params(**{f"clf__{k}": v for k, v in ref_params["rf"].items()})
        return {"lr": lr, "rf": rf}

    scoring = {"auc_roc": "roc_auc", "f1": "f1", "recall": "recall", "precision": "precision",
               "pr_auc": "average_precision"}

    def evaluate_reference(prep, Xa, ya, Xb, yb, cv, label, setting):
        rows = []
        for m, est in reference_models(prep).items():
            cvres = cross_validate(est, Xa, ya, cv=cv, scoring=scoring, n_jobs=N_JOBS)
            est.fit(Xa, ya)
            prob = est.predict_proba(Xb)[:, 1]
            test = metric_row(yb, prob)
            row = {label: setting, "model": pretty(m)}
            for k in scoring:
                row[f"cv_{k}_mean"] = cvres[f"test_{k}"].mean()
                row[f"cv_{k}_sd"] = cvres[f"test_{k}"].std()
            row.update({f"test_{k}": v for k, v in test.items() if k in ("auc_roc", "pr_auc", "f1",
                                                                           "recall", "precision", "accuracy", "brier")})
            rows.append(row)
            log(f"   {setting:12s} {pretty(m):22s} CV AUC {row['cv_auc_roc_mean']:.4f}  test AUC {test['auc_roc']:.4f}")
        return rows

    # ---------------- RQ1: imputation comparison ----------------
    log("RQ1: imputation comparison (reference LR and RF, full feature set)")
    rq1 = []
    for kind in ("standard", "iterative", "knn"):
        prep = make_preprocessor(num_full, cat, income_cols, kind)
        rq1 += evaluate_reference(prep, Xtr, ytr, Xte, yte, cv10, "imputation", kind)
    cc_tr = Xtr[num_full + cat].notna().all(axis=1).values
    cc_te = Xte[num_full + cat].notna().all(axis=1).values
    lw = {"train_complete_cases": int(cc_tr.sum()), "train_total": len(cc_tr),
          "train_pct_lost": round(100 * (1 - cc_tr.mean()), 2),
          "test_complete_cases": int(cc_te.sum()), "test_total": len(cc_te)}
    save_table(pd.DataFrame([lw]), "03b_listwise_deletion_loss")
    log(f"   listwise deletion would remove {lw['train_pct_lost']}% of training records")
    if cc_tr.sum() > 100 and len(np.unique(ytr[cc_tr])) == 2 and len(np.unique(yte[cc_te])) == 2:
        cv_cc = StratifiedKFold(10, shuffle=True, random_state=SEED)
        rq1 += evaluate_reference(prep_std, Xtr[cc_tr], ytr[cc_tr], Xte[cc_te], yte[cc_te], cv_cc,
                                  "imputation", "listwise_ref")
    save_table(pd.DataFrame(rq1), "03_rq1_imputation_comparison")

    # ---------------- RQ2: ablation ----------------
    log("RQ2: feature-set ablation (reference LR and RF, standard imputation)")
    rq2 = []
    for setname, (ncols, ccols) in sets.items():
        prep = make_preprocessor(ncols, ccols, income_cols, "standard")
        rq2 += evaluate_reference(prep, Xtr[ncols + ccols], ytr, Xte[ncols + ccols], yte, cv10,
                                  "feature_set", setname)
    save_table(pd.DataFrame(rq2), "04_rq2_feature_set_ablation")
    pd.DataFrame([{"feature_set": k, "n_numeric": len(v[0]), "n_categorical_raw": len(v[1]),
                   "numeric_features": "; ".join(v[0])} for k, v in sets.items()]).to_csv(
        SHARE / "04b_feature_set_definitions.csv", index=False)

    # ---------------- RQ3 step B: advanced models ----------------
    log(f"RQ3: tuning XGBoost (random search, {n_iter['xgb']} settings, 5-fold)")
    xgb_s = RandomizedSearchCV(xgb_pipe(prep_std, spw), GRIDS["xgb"], n_iter=n_iter["xgb"],
                               scoring="roc_auc", cv=cv5, random_state=SEED, n_jobs=N_JOBS)
    xgb_s.fit(Xtr, ytr)
    log(f"   best XGB {xgb_s.best_params_}  CV AUC {xgb_s.best_score_:.4f}")
    log(f"RQ3: tuning MLP (random search, {n_iter['mlp']} settings, 5-fold, oversampling in folds)")
    mlp_s = RandomizedSearchCV(mlp_pipe(prep_std), GRIDS["mlp"], n_iter=n_iter["mlp"],
                               scoring="roc_auc", cv=cv5, random_state=SEED, n_jobs=N_JOBS)
    mlp_s.fit(Xtr, ytr)
    log(f"   best MLP {mlp_s.best_params_}  CV AUC {mlp_s.best_score_:.4f}")

    models = {"lr": lr_s.best_estimator_, "rf": rf_s.best_estimator_,
              "xgb": xgb_s.best_estimator_, "mlp": mlp_s.best_estimator_}
    searches = {"lr": lr_s, "rf": rf_s, "xgb": xgb_s, "mlp": mlp_s}
    pd.DataFrame([{"model": pretty(k), "cv_auc_best": s.best_score_,
                   "best_params": json.dumps(s.best_params_, default=str)}
                  for k, s in searches.items()]).to_csv(SHARE / "05a_tuning_results.csv", index=False)

    # ---------------- RQ3 step C: test-set comparison ----------------
    log("RQ3: final model comparison on the test set")
    probs, preds, rows = {}, {}, []
    for k, m in models.items():
        probs[k] = m.predict_proba(Xte)[:, 1]
        preds[k] = (probs[k] >= 0.5).astype(int)
        r = {"model": pretty(k), **metric_row(yte, probs[k])}
        for metric, (lo, hi) in bootstrap_ci(yte, probs[k], n_boot).items():
            r[f"{metric}_ci_low"], r[f"{metric}_ci_high"] = lo, hi
        rows.append(r)
        log(f"   {pretty(k):22s} AUC {r['auc_roc']:.4f}  recall {r['recall']:.4f}  F1 {r['f1']:.4f}")
    save_table(pd.DataFrame(rows), "05_rq3_test_set_performance")

    pairs = [("lr", "rf"), ("lr", "xgb"), ("lr", "mlp"), ("rf", "xgb"), ("rf", "mlp"), ("xgb", "mlp")]
    tests = []
    for a, b in pairs:
        auc_a, auc_b, z, p_d = delong_test(yte, probs[a], probs[b])
        bb, cc, chi2, p_m = mcnemar_test(yte, preds[a], preds[b])
        tests.append({"model_a": pretty(a), "model_b": pretty(b), "auc_a": auc_a, "auc_b": auc_b,
                      "delong_z": z, "delong_p": p_d, "delong_p_bonferroni": min(1.0, p_d * len(pairs)),
                      "mcnemar_b_a_right_b_wrong": bb, "mcnemar_c_a_wrong_b_right": cc,
                      "mcnemar_chi2": chi2, "mcnemar_p": p_m,
                      "mcnemar_p_bonferroni": min(1.0, p_m * len(pairs)),
                      "cohens_h_accuracy": cohens_h(accuracy_score(yte, preds[a]), accuracy_score(yte, preds[b]))})
    save_table(pd.DataFrame(tests), "06_rq3_statistical_tests")

    # ---------------- figures: ROC, PR, confusion matrices ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11})

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for k in models:
        fpr, tpr, _ = roc_curve(yte, probs[k])
        ax.plot(fpr, tpr, label=f"{pretty(k)} (AUC {roc_auc_score(yte, probs[k]):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the test set"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "fig_roc_curves.png", dpi=200); plt.close(fig)

    from sklearn.metrics import precision_recall_curve
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for k in models:
        pr, rc, _ = precision_recall_curve(yte, probs[k])
        ax.plot(rc, pr, label=f"{pretty(k)} (PR-AUC {average_precision_score(yte, probs[k]):.3f})")
    ax.axhline(yte.mean(), linestyle="--", color="grey", linewidth=1, label="Prevalence")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves on the test set"); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "fig_pr_curves.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, k in zip(axes, models):
        cm = confusion_matrix(yte, preds[k], labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}\n({100 * v / cm.sum():.1f}%)", ha="center", va="center", fontsize=11)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Not at risk", "At risk"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Not at risk", "At risk"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(pretty(k))
    fig.tight_layout(); fig.savefig(FIG / "fig_confusion_matrices.png", dpi=200); plt.close(fig)

    # ---------------- RQ4: SHAP and permutation importance ----------------
    log("RQ4: SHAP values and permutation importance")
    import shap
    rng = np.random.default_rng(SEED)
    samp = rng.choice(len(Xte), size=min(SHAP_SAMPLE, len(Xte)), replace=False)
    shap_rows = []
    for k, m in models.items():
        try:
            prep = m.named_steps["prep"]
            clf = m.named_steps["clf"]
            names = list(prep.get_feature_names_out())
            Xs = prep.transform(Xte.iloc[samp])
            if k in ("rf", "xgb"):
                sv = shap.TreeExplainer(clf).shap_values(Xs)
            elif k == "lr":
                bg = prep.transform(Xtr.sample(min(500, len(Xtr)), random_state=SEED))
                sv = shap.LinearExplainer(clf, bg).shap_values(Xs)
            else:
                bg = shap.kmeans(prep.transform(Xtr.sample(min(2000, len(Xtr)), random_state=SEED)), 30)
                Xk = Xs[:SHAP_KERNEL_SAMPLE]
                sv = shap.KernelExplainer(lambda a: clf.predict_proba(a)[:, 1], bg).shap_values(Xk, nsamples=200)
                Xs = Xk
            if isinstance(sv, list):
                sv = sv[1]
            sv = np.asarray(sv)
            if sv.ndim == 3:
                sv = sv[:, :, 1]
            mean_abs = np.abs(sv).mean(axis=0)
            for nm, val in zip(names, mean_abs):
                shap_rows.append({"model": pretty(k), "feature": nm, "mean_abs_shap": val})
            plt.figure()
            shap.summary_plot(sv, Xs, feature_names=names, max_display=20, show=False)
            plt.title(f"SHAP summary: {pretty(k)}")
            plt.tight_layout(); plt.savefig(FIG / f"fig_shap_{k}.png", dpi=200, bbox_inches="tight"); plt.close("all")
            log(f"   SHAP done for {pretty(k)}")
        except Exception as exc:
            log(f"   SHAP FAILED for {pretty(k)}: {exc}")
    if shap_rows:
        shap_df = pd.DataFrame(shap_rows)
        shap_df["rank"] = shap_df.groupby("model")["mean_abs_shap"].rank(ascending=False)
        save_table(shap_df.sort_values(["model", "rank"]), "07_rq4_shap_mean_abs")

    perm = permutation_importance(models["rf"], Xte, yte, scoring="roc_auc", n_repeats=5 if quick else 10,
                                  random_state=SEED, n_jobs=N_JOBS)
    save_table(pd.DataFrame({"feature": Xte.columns, "importance_mean": perm.importances_mean,
                             "importance_sd": perm.importances_std}).sort_values("importance_mean", ascending=False),
               "07b_rq4_permutation_importance_rf")
    gini = pd.DataFrame({"feature": models["rf"].named_steps["prep"].get_feature_names_out(),
                         "gini_importance": models["rf"].named_steps["clf"].feature_importances_})
    save_table(gini.sort_values("gini_importance", ascending=False), "07c_rq4_gini_importance_rf")
    lr_coef = pd.DataFrame({"feature": models["lr"].named_steps["prep"].get_feature_names_out(),
                            "std_coefficient": models["lr"].named_steps["clf"].coef_[0]})
    lr_coef["abs"] = lr_coef["std_coefficient"].abs()
    save_table(lr_coef.sort_values("abs", ascending=False).drop(columns="abs"), "07d_rq4_lr_coefficients")

    # ---------------- RQ5: calibration ----------------
    log("RQ5: calibration before and after isotonic recalibration (fitted on training data only)")
    cal_rows, cal_models = [], {}
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1, label="Perfect calibration")
    for k, m in models.items():
        cal = CalibratedClassifierCV(estimator=clone(m), method="isotonic", cv=5)
        cal.fit(Xtr, ytr)
        cal_models[k] = cal
        p_cal = cal.predict_proba(Xte)[:, 1]
        frac, mean_pred = calibration_curve(yte, p_cal, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", label=pretty(k))
        cal_rows.append({"model": pretty(k), "brier_before": brier_score_loss(yte, probs[k]),
                         "brier_after": brier_score_loss(yte, p_cal),
                         "auc_before": roc_auc_score(yte, probs[k]), "auc_after": roc_auc_score(yte, p_cal),
                         "mean_predicted_before": probs[k].mean(), "mean_predicted_after": p_cal.mean(),
                         "observed_rate": yte.mean()})
        log(f"   {pretty(k):22s} Brier {cal_rows[-1]['brier_before']:.4f} -> {cal_rows[-1]['brier_after']:.4f}")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed proportion at risk")
    ax.set_title("Calibration after recalibration (test set)"); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "fig_calibration_after.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1, label="Perfect calibration")
    for k in models:
        frac, mean_pred = calibration_curve(yte, probs[k], n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", label=pretty(k))
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed proportion at risk")
    ax.set_title("Calibration before recalibration (test set)"); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "fig_calibration_before.png", dpi=200); plt.close(fig)
    save_table(pd.DataFrame(cal_rows), "08_rq5_calibration")

    # ---------------- fairness: performance by sex ----------------
    sexcol = f"{SEX_VAR}_w14"
    if sexcol in Xte:
        log("Subgroup check: performance by sex on the test set")
        sub = []
        for code, label in ((1, "male"), (2, "female")):
            mask = (Xte[sexcol] == code).values
            if mask.sum() < 30 or len(np.unique(yte[mask])) < 2:
                continue
            for k in models:
                r = metric_row(yte[mask], probs[k][mask])
                sub.append({"sex": label, "n": int(mask.sum()), "at_risk_pct": 100 * yte[mask].mean(),
                            "model": pretty(k), **{x: r[x] for x in ("recall", "precision", "f1", "auc_roc")}})
        save_table(pd.DataFrame(sub), "09_subgroup_by_sex")

    # ---------------- save models for the dashboard (private) ----------------
    import joblib
    for k, cal in cal_models.items():
        joblib.dump(cal, PRIVATE / f"model_{k}_calibrated.joblib")
    joblib.dump({"feature_sets": sets, "income_cols": income_cols}, PRIVATE / "feature_spec.joblib")
    log("Calibrated models saved to private_do_not_share/ for the dashboard")

    log(f"FINISHED in {(time.time() - t0) / 60:.1f} minutes. Share the folder: {SHARE}")


if __name__ == "__main__":
    # Works both from the command line and inside Jupyter / VS Code notebooks.
    # In a notebook, set QUICK_TEST below (True for a fast test run, False for the full run).
    QUICK_TEST = False
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small searches to test the pipeline end to end")
    args, _unknown = ap.parse_known_args()   # ignores the extra '-f kernel.json' argument Jupyter adds
    in_notebook = "ipykernel" in sys.modules
    main(quick=QUICK_TEST if in_notebook else args.quick)