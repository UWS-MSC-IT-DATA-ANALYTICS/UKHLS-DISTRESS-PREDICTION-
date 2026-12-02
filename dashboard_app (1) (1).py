"""dashboard_app.py - local Streamlit dashboard. Reads aggregated outputs and the saved calibrated models only."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import BaseEstimator, TransformerMixin

PROJECT = Path(os.environ.get("UKHLS_PROJECT",
               r"PATH\TO\Mental Health Prediction Project"))
OUT = PROJECT / "pipeline_outputs"
SHARE = OUT / "outputs_to_share"
FIG = SHARE / "figures"
PRIVATE = OUT / "private_do_not_share"

CASENESS_THRESHOLD = 4
MODEL_KEYS = {"Logistic Regression": "lr", "Random Forest": "rf", "XGBoost": "xgb", "Neural Network (MLP)": "mlp"}


# The pipeline's income capper. The saved models refer to it, so it must exist here, under
# the same name, before the models are loaded (the pipeline was run as __main__).
class QuantileCapper(BaseEstimator, TransformerMixin):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float).copy(), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


sys.modules["__main__"].QuantileCapper = QuantileCapper

NICE = {
    "age_dv": "Age (years)", "fimnnet_dv": "Net monthly personal income (£)",
    "nchild_dv": "Number of own children in household", "sclfsato": "Life satisfaction (1–7)",
    "sclonely": "Loneliness (1–3)", "sf12mcs_dv": "SF-12 mental component score",
    "sf12pcs_dv": "SF-12 physical component score", "scsf1": "Self-rated general health (1–5)",
    "scghq1_dv": "GHQ-12 Likert score (0–36)", "scghq2_dv": "GHQ-12 caseness score (0–12)",
    "sex_dv": "Sex", "ethn_dv": "Ethnic group", "gor_dv": "Region", "urban_dv": "Urban or rural",
    "marstat_dv": "Marital status", "jbstat": "Employment status", "hiqual_dv": "Highest qualification",
    "smoker": "Smokes nowadays", "health": "Long-standing illness or disability",
    "persistent_risk": "Screening positive at all of Waves 12–14", "new_onset_w14": "New onset at Wave 14",
    "recovery": "Recovered by Wave 14", "ghq_trend": "GHQ-12 Likert trend (per wave)",
    "income_change": "Income change (W14 − W12)", "loneliness_change": "Loneliness change (W14 − W12)",
    "lifesat_change": "Life satisfaction change (W14 − W12)",
}
CODE_LABELS = {
    "sex_dv": {1: "Male", 2: "Female"},
    "urban_dv": {1: "Urban", 2: "Rural"},
    "health": {1: "Yes", 2: "No"},
    "smoker": {1: "Yes", 2: "No"},
    "gor_dv": {1: "North East", 2: "North West", 3: "Yorkshire and the Humber", 4: "East Midlands",
               5: "West Midlands", 6: "East of England", 7: "London", 8: "South East", 9: "South West",
               10: "Wales", 11: "Scotland", 12: "Northern Ireland"},
}
HELP = {
    "sclfsato": "1 = completely dissatisfied … 7 = completely satisfied",
    "sclonely": "1 = hardly ever or never, 2 = some of the time, 3 = often",
    "scsf1": "1 = excellent … 5 = poor",
}


def pretty_feature(col):
    for base in sorted(NICE, key=len, reverse=True):
        if col.startswith(base):
            rest = col[len(base):]
            wave = ""
            if rest.startswith("_w"):
                wave, rest = f" (W{rest[2:4]})", rest[4:]
            code = rest.lstrip("_")
            if code:
                try:
                    c = int(float(code))
                    code = CODE_LABELS.get(base, {}).get(c, f"code {c}")
                except ValueError:
                    pass
                return f"{NICE[base]}{wave}: {code}"
            return f"{NICE[base]}{wave}"
    return col


@st.cache_data
def table(name):
    p = SHARE / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_resource
def load_models():
    import joblib
    models, missing = {}, []
    for label, k in MODEL_KEYS.items():
        p = PRIVATE / f"model_{k}_calibrated.joblib"
        if p.exists():
            models[label] = joblib.load(p)
        else:
            missing.append(p.name)
    return models, missing


def inner_pipeline(cal):
    return cal.calibrated_classifiers_[0].estimator


@st.cache_resource
def learned_defaults(_cal):
    prep = inner_pipeline(_cal).named_steps["prep"]
    defaults = {}
    for name, trans, cols in prep.transformers_:
        if name == "remainder" or not hasattr(trans, "named_steps"):
            continue
        steps = trans.named_steps
        stats = np.asarray(steps["impute"].statistics_)
        if "scale" in steps:
            sc = steps["scale"]
            stats = stats.astype(float) * sc.scale_ + sc.mean_
        for c, v in zip(cols, stats):
            defaults[c] = v
    return list(prep.feature_names_in_), defaults


def predict(cal, row, columns):
    X = pd.DataFrame([row]).reindex(columns=columns).astype(float)
    return float(cal.predict_proba(X)[:, 1][0])


def derive(raw):
    f = dict(raw)
    risk = {}
    for w in (12, 13, 14):
        v = raw.get(f"scghq2_dv_w{w}", np.nan)
        risk[w] = np.nan if pd.isna(v) else float(v >= CASENESS_THRESHOLD)
    allobs = all(not pd.isna(risk[w]) for w in (12, 13, 14))
    f["persistent_risk"] = float(risk[12] == 1 and risk[13] == 1 and risk[14] == 1) if allobs else np.nan
    f["new_onset_w14"] = float(risk[12] == 0 and risk[13] == 0 and risk[14] == 1) if allobs else np.nan
    f["recovery"] = (float(risk[12] == 1 and risk[14] == 0)
                     if not (pd.isna(risk[12]) or pd.isna(risk[14])) else np.nan)
    f["ghq_trend"] = (raw.get("scghq1_dv_w14", np.nan) - raw.get("scghq1_dv_w12", np.nan)) / 2
    for v, name in (("fimnnet_dv", "income_change"), ("sclonely", "loneliness_change"),
                    ("sclfsato", "lifesat_change")):
        f[name] = raw.get(f"{v}_w14", np.nan) - raw.get(f"{v}_w12", np.nan)
    return f


st.set_page_config(page_title="Distress Risk Dashboard", layout="wide")
st.sidebar.title("Distress risk dashboard")
page = st.sidebar.radio("Page", ["Overview", "Risk estimator", "Model comparison",
                                 "Contributing factors", "Calibration", "Fairness by sex", "About"])
st.sidebar.warning("Research and teaching use only. These estimates must not guide clinical or "
                   "personal decisions.")

if not SHARE.exists():
    st.error(f"Results folder not found:\n\n{SHARE}\n\nRun the pipeline first, or edit PROJECT at the top of this file.")
    st.stop()


def show_table(df, rename=None, digits=3):
    if df is None:
        st.info("This table has not been produced yet. Run the pipeline to create it.")
        return
    d = df.copy()
    num = d.select_dtypes("number").columns
    d[num] = d[num].round(digits)
    st.dataframe(d.rename(columns=rename or {}), hide_index=True, width="stretch")


def show_fig(name, caption):
    p = FIG / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"Figure {name} not found in the figures folder.")


if page == "Overview":
    st.title("Predicting psychological distress from Understanding Society")
    st.write("The models forecast whether a respondent screens positive on the GHQ-12 at Wave 15 "
             "(caseness score of 4 or more), using information from Waves 12 to 14 only.")
    flow = table("01_sample_flow")
    perf = table("05_rq3_test_set_performance")
    c1, c2, c3, c4 = st.columns(4)
    if flow is not None:
        r = flow.iloc[0]
        c1.metric("Balanced panel", f"{int(r['present_all_four_waves']):,}")
        c2.metric("Analytic sample", f"{int(r['analytic_sample']):,}")
        c3.metric("Screening positive at Wave 15", f"{r['at_risk_pct']:.1f}%")
        c4.metric("Training / test", f"{int(r['train_n']):,} / {int(r['test_n']):,}")
    if perf is not None:
        top = perf["auc_roc"].round(3).max()
        best = " and ".join(perf.loc[perf["auc_roc"].round(3) == top, "model"])
        st.success(f"Highest test AUC-ROC: {best} ({top:.3f}). "
                   "Differences among Logistic Regression, Random Forest and XGBoost were not "
                   "statistically significant after Bonferroni correction.")
    st.subheader("How to use this dashboard")
    st.markdown("- **Risk estimator**: enter a hypothetical person's answers and see the calibrated risk.\n"
                "- **Model comparison**: test-set performance and statistical tests (research question 3).\n"
                "- **Contributing factors**: which measures drive the forecasts (research question 4).\n"
                "- **Calibration**: whether predicted risks match observed rates (research question 5).\n"
                "- **Fairness by sex**: performance for men and women separately.")

elif page == "Risk estimator":
    st.title("Risk estimator")
    st.caption("Enter values for a hypothetical person. Fields start at the typical value the model "
               "learned (median or most common category). Tick N/A to treat a value as unknown, so the model imputes it.")
    models, missing = load_models()
    if not models:
        st.error("No calibrated models found in private_do_not_share. Run the pipeline first.\n\n"
                 + ", ".join(missing))
        st.stop()
    label = st.selectbox("Model", list(models), index=list(models).index("XGBoost") if "XGBoost" in models else 0)
    cal = models[label]
    columns, defaults = learned_defaults(cal)
    defaults = dict(defaults)
    for v in ("fimnnet_dv", "sclonely", "sclfsato"):
        if f"{v}_w14" in defaults:
            defaults.setdefault(f"{v}_w12", defaults[f"{v}_w14"])
    prep = inner_pipeline(cal).named_steps["prep"]
    cat_cats = {}
    for name, trans, cols in prep.transformers_:
        if name == "cat":
            for c, cats in zip(cols, trans.named_steps["onehot"].categories_):
                cat_cats[c] = [x for x in cats if not pd.isna(x)]

    raw, STEP = {}, {}

    def num_input(col, lo, hi, step=1.0, where=st):
        base = col.rsplit("_w", 1)[0]
        d = defaults.get(col, (lo + hi) / 2)
        d = float(np.clip(d, lo, hi))
        STEP[col] = step
        cols_ = where.columns([3, 2])
        val = cols_[0].number_input(pretty_feature(col), min_value=float(lo), max_value=float(hi),
                                    value=float(round(d / step) * step), step=float(step),
                                    format="%.0f" if step >= 1 else "%.1f",
                                    help=HELP.get(base), key=f"n_{col}")
        cols_[1].write("")
        unknown = cols_[1].checkbox("N/A", key=f"u_{col}", help="Unknown: let the model impute it")
        raw[col] = np.nan if unknown else val

    def cat_input(col, where=st):
        base = col.rsplit("_w", 1)[0]
        cats = cat_cats.get(col, [])
        if not cats:
            return
        lab = lambda c: CODE_LABELS.get(base, {}).get(int(c), f"UKHLS code {int(c)}")
        d = defaults.get(col, cats[0])
        idx = cats.index(d) if d in cats else 0
        val = where.selectbox(pretty_feature(col), cats, index=idx, format_func=lab, key=f"c_{col}")
        raw[col] = float(val)

    t1, t2, t3 = st.tabs(["Wellbeing history (W12–W14)", "Health and wellbeing (W14)", "Demographics (W14)"])
    with t1:
        a, b, c = st.columns(3)
        for w, colw in zip((12, 13, 14), (a, b, c)):
            colw.markdown(f"**Wave {w}**")
            num_input(f"scghq1_dv_w{w}", 0, 36, 1, colw)
            num_input(f"scghq2_dv_w{w}", 0, 12, 1, colw)
        a, b = st.columns(2)
        a.markdown("**Wave 12 (for change features)**")
        num_input("fimnnet_dv_w12", -5000, 15000, 50, a)
        num_input("sclonely_w12", 1, 3, 1, a)
        num_input("sclfsato_w12", 1, 7, 1, a)
    with t2:
        a, b = st.columns(2)
        num_input("sf12mcs_dv_w14", 0, 80, 0.5, a)
        num_input("sf12pcs_dv_w14", 0, 80, 0.5, a)
        num_input("scsf1_w14", 1, 5, 1, a)
        num_input("sclonely_w14", 1, 3, 1, b)
        num_input("sclfsato_w14", 1, 7, 1, b)
        cat_input("health_w14", b)
        cat_input("smoker_w14", b)
    with t3:
        a, b = st.columns(2)
        num_input("age_dv_w14", 16, 100, 1, a)
        num_input("fimnnet_dv_w14", -5000, 15000, 50, a)
        num_input("nchild_dv_w14", 0, 10, 1, a)
        for c in ("sex_dv_w14", "ethn_dv_w14", "gor_dv_w14"):
            cat_input(c, a)
        for c in ("urban_dv_w14", "marstat_dv_w14", "jbstat_w14", "hiqual_dv_w14"):
            cat_input(c, b)
        b.caption("Categories without a label are shown by their UKHLS code; see the UKHLS codebook.")

    row = derive(raw)
    risk = predict(cal, row, columns)
    flow = table("01_sample_flow")
    base_rate = float(flow.iloc[0]["at_risk_pct"]) / 100 if flow is not None else np.nan

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted risk of screening positive at Wave 15", f"{risk:.1%}")
    if not np.isnan(base_rate):
        m2.metric("Rate in the analytic sample", f"{base_rate:.1%}")
        m3.metric("Compared with that rate", f"{risk / base_rate:.1f} ×")
    st.progress(min(max(risk, 0.0), 1.0))
    st.caption("A calibrated probability: among many people with these values, roughly this share "
               "would be expected to screen positive. It is not a diagnosis.")

    st.subheader("What moves this estimate")
    st.caption("Each bar shows how the estimate would change if that one input were set back to the "
               "typical value. This describes the model's behaviour, not a cause of distress.")
    effects = []
    for col, v in raw.items():
        if pd.isna(v) or col not in defaults:
            continue
        alt = dict(raw)
        alt[col] = defaults[col]
        if alt[col] == v or abs(v - defaults[col]) <= STEP.get(col, 0) / 2:
            continue
        effects.append({"input": pretty_feature(col),
                        "change in risk (percentage points)": round(100 * (risk - predict(cal, derive(alt), columns)), 1)})
    effects = [e for e in effects if abs(e["change in risk (percentage points)"]) >= 0.1]
    if effects:
        import altair as alt_chart
        eff = (pd.DataFrame(effects).assign(a=lambda d: d.iloc[:, 1].abs())
               .sort_values("a", ascending=False).drop(columns="a").head(10))
        chart = (alt_chart.Chart(eff).mark_bar()
                 .encode(x=alt_chart.X("change in risk (percentage points):Q"),
                         y=alt_chart.Y("input:N", sort=None, axis=alt_chart.Axis(labelLimit=420, title=None)),
                         color=alt_chart.condition("datum['change in risk (percentage points)'] > 0",
                                                   alt_chart.value("#d62728"), alt_chart.value("#1f77b4"))))
        st.altair_chart(chart, width="stretch")
        st.caption("Red bars: this input raises the estimate above the typical person. Blue bars: it lowers it.")
        st.dataframe(eff, hide_index=True, width="stretch")
    else:
        st.info("All inputs are at (or very close to) their typical values, so no single input moves the estimate yet.")
    if label == "Neural Network (MLP)":
        st.warning("The neural network discriminated less well than the other models on the test set "
                   "(see Model comparison).")

elif page == "Model comparison":
    st.title("Model comparison on the test set (research question 3)")
    perf = table("05_rq3_test_set_performance")
    if perf is not None:
        cols = [c for c in ["model", "auc_roc", "auc_roc_ci_low", "auc_roc_ci_high", "pr_auc", "recall",
                            "precision", "f1", "specificity", "accuracy", "brier"] if c in perf]
        show_table(perf[cols], {"model": "Model", "auc_roc": "AUC-ROC", "auc_roc_ci_low": "AUC 95% CI low",
                                "auc_roc_ci_high": "AUC 95% CI high", "pr_auc": "PR-AUC", "recall": "Recall",
                                "precision": "Precision", "f1": "F1", "specificity": "Specificity",
                                "accuracy": "Accuracy", "brier": "Brier"})
    a, b = st.columns(2)
    with a:
        show_fig("fig_roc_curves.png", "ROC curves")
    with b:
        show_fig("fig_pr_curves.png", "Precision-recall curves")
    show_fig("fig_confusion_matrices.png", "Confusion matrices (threshold 0.5)")
    st.subheader("Pairwise tests (Bonferroni-corrected)")
    tests = table("06_rq3_statistical_tests")
    if tests is not None:
        cols = [c for c in ["model_a", "model_b", "auc_a", "auc_b", "delong_z", "delong_p_bonferroni",
                            "mcnemar_chi2", "mcnemar_p_bonferroni", "cohens_h_accuracy"] if c in tests]
        tests = tests[cols].copy()
        for pc in ("delong_p_bonferroni", "mcnemar_p_bonferroni"):
            if pc in tests:
                tests[pc] = tests[pc].map(lambda x: "<0.0001" if x < 0.0001 else f"{x:.4f}")
        show_table(tests, {"model_a": "Model A", "model_b": "Model B", "auc_a": "AUC A", "auc_b": "AUC B",
                                 "delong_z": "DeLong z", "delong_p_bonferroni": "DeLong p (corr.)",
                                 "mcnemar_chi2": "McNemar χ²", "mcnemar_p_bonferroni": "McNemar p (corr.)",
                                 "cohens_h_accuracy": "Cohen's h"}, digits=4)

elif page == "Contributing factors":
    st.title("Contributing factors (research question 4)")
    shap_df = table("07_rq4_shap_mean_abs")
    if shap_df is not None:
        m = st.selectbox("Model", sorted(shap_df["model"].unique()))
        n = st.slider("Number of factors", 5, 25, 12)
        d = (shap_df[shap_df["model"] == m].sort_values("mean_abs_shap", ascending=False).head(n)
             .assign(factor=lambda x: x["feature"].map(pretty_feature)))
        import altair as alt_chart
        st.altair_chart(alt_chart.Chart(d).mark_bar().encode(
            x=alt_chart.X("mean_abs_shap:Q", title="Mean absolute SHAP value"),
            y=alt_chart.Y("factor:N", sort="-x", axis=alt_chart.Axis(labelLimit=420, title=None))), width="stretch")
        st.caption("Mean absolute SHAP value: the average size of each factor's push on predicted risk. "
                   "Larger means more influential; it does not show direction or cause.")
        key = MODEL_KEYS.get(m)
        if key:
            show_fig(f"fig_shap_{key}.png", f"SHAP summary plot, {m}")
    else:
        show_table(None)

elif page == "Calibration":
    st.title("Calibration of predicted risks (research question 5)")
    cal = table("08_rq5_calibration")
    show_table(cal, {"model": "Model", "brier_before": "Brier before", "brier_after": "Brier after",
                     "auc_before": "AUC before", "auc_after": "AUC after",
                     "mean_predicted_before": "Mean risk before", "mean_predicted_after": "Mean risk after",
                     "observed_rate": "Observed rate"})
    a, b = st.columns(2)
    with a:
        show_fig("fig_calibration_before.png", "Before isotonic recalibration")
    with b:
        show_fig("fig_calibration_after.png", "After isotonic recalibration")
    st.caption("Points on the dashed diagonal mean predicted risk equals the observed rate. "
               "The risk estimator uses the recalibrated models.")

elif page == "Fairness by sex":
    st.title("Performance by sex")
    sub = table("09_subgroup_by_sex")
    show_table(sub, {"sex": "Sex", "n": "n", "at_risk_pct": "Screening positive (%)", "model": "Model",
                     "recall": "Recall", "precision": "Precision", "f1": "F1", "auc_roc": "AUC-ROC"})
    if sub is not None:
        import altair as alt_chart
        st.altair_chart(alt_chart.Chart(sub).mark_bar(clip=True).encode(
            x=alt_chart.X("model:N", title=None, axis=alt_chart.Axis(labelAngle=0, labelLimit=200)),
            xOffset="sex:N",
            y=alt_chart.Y("auc_roc:Q", title="AUC-ROC", scale=alt_chart.Scale(domain=[0.5, 1.0])),
            color=alt_chart.Color("sex:N", title="Sex")), width="stretch")
        st.caption("Discrimination was somewhat lower for women than for men in the three stronger models; the neural network performed almost equally for both.")

elif page == "About":
    st.title("About this dashboard")
    st.markdown(
        "- **Data**: Understanding Society (UKHLS), Waves 12 to 15, used under the UK Data Service "
        "End User Licence. No survey records are stored in or shown by this dashboard.\n"
        "- **Outcome**: GHQ-12 caseness score of 4 or more at Wave 15 (screening positive).\n"
        "- **Models**: Logistic Regression, Random Forest, XGBoost and a neural network, each "
        "recalibrated with isotonic regression on training data.\n"
        "- **Limits**: the sample is a balanced panel, so people who left the survey are missing; "
        "the neural network was weakened by oversampling before early stopping; associations shown "
        "here are not causes.\n"
        "- **Use**: research and teaching only. Not a clinical tool.")
