"""checks_c4_c5.py  -  C4 (MLP diagnostics) and C5 (wider LR grid). Aggregated outputs only."""
import importlib.util, json, time
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = Path(r"PATH\TO\Mental Health Prediction Project")
SCRIPTS = PROJECT / "06_Scripts"
PIPELINE_PATH = SCRIPTS / "ukhls_pipeline.py"          # same name as in the repository
if not PIPELINE_PATH.exists():
    found = sorted(SCRIPTS.glob("ukhls_pipeline*.py"))
    if not found:
        raise FileNotFoundError(f"No ukhls_pipeline*.py in {SCRIPTS}")
    raise FileNotFoundError(
        f"{PIPELINE_PATH.name} not found. Rename {found[0].name} to ukhls_pipeline.py "
        "so the local copy matches the repository, then rerun.")
N_JOBS = 2

spec = importlib.util.spec_from_file_location("pipe", PIPELINE_PATH)
pipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipe)
pipe.N_JOBS = N_JOBS
CHECKS = pipe.SHARE / "checks"
CHECKS.mkdir(parents=True, exist_ok=True)
pipe.LOG_PATH = CHECKS / "checks_c4_c5_log.txt"
log = pipe.log

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import (train_test_split, StratifiedKFold, PredefinedSplit,
                                     GridSearchCV, cross_val_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler


def save(df, name):
    df.to_csv(CHECKS / f"{name}.csv", index=False)
    log(f"   saved checks/{name}.csv")
    print(df.to_string(index=False))


t0 = time.time()
log("CHECKS C4 and C5 started")
df, _, _ = pipe.load_and_merge()
feats, sets, income_cols = pipe.build_features(df)
y = df["target"].values
tr, te = train_test_split(np.arange(len(df)), test_size=pipe.TEST_SIZE, stratify=y, random_state=pipe.SEED)
Xtr, Xte, ytr, yte = feats.iloc[tr], feats.iloc[te], y[tr], y[te]
f10 = np.empty(len(tr), dtype=int)
for k, (_, v) in enumerate(StratifiedKFold(10, shuffle=True, random_state=pipe.SEED).split(Xtr, ytr)):
    f10[v] = k
cv10 = PredefinedSplit(f10)
num_full, cat = sets["full"]
prep_std = pipe.make_preprocessor(num_full, cat, income_cols, "standard")
log(f"Rebuilt split: train {len(tr):,} / test {len(te):,} (should be 16,664 / 2,941)")

# ---------------- C4: MLP diagnostics ----------------
tun = pd.read_csv(pipe.SHARE / "05a_tuning_results.csv")
mp = json.loads(tun.loc[tun["model"].str.contains("MLP"), "best_params"].iloc[0])
mp = {k: (tuple(v) if isinstance(v, list) else v) for k, v in mp.items()}
log(f"C4: best MLP settings {mp}")


def mlp(over=True, early=True, seed=pipe.SEED):
    clf = MLPClassifier(solver="adam", early_stopping=early, validation_fraction=0.1,
                        max_iter=500, random_state=seed)
    steps = [("prep", clone(prep_std))]
    if over:
        steps.append(("over", RandomOverSampler(random_state=pipe.SEED)))
    steps.append(("clf", clf))
    p = (ImbPipeline if over else Pipeline)(steps)
    p.set_params(**mp)
    return p


# C4a: oversampling and early stopping
rows = []
for name, kw in {"as tuned (oversampling + early stopping)": dict(over=True, early=True),
                 "oversampling, no early stopping": dict(over=True, early=False),
                 "no oversampling, early stopping": dict(over=False, early=True),
                 "no oversampling, no early stopping": dict(over=False, early=False)}.items():
    cvs = cross_val_score(mlp(**kw), Xtr, ytr, cv=cv10, scoring="roc_auc", n_jobs=N_JOBS)
    m = mlp(**kw).fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    rows.append({"variant": name, "cv10_auc_mean": round(cvs.mean(), 4), "cv10_auc_sd": round(cvs.std(), 4),
                 "cv10_auc_min": round(cvs.min(), 4), "cv10_auc_max": round(cvs.max(), 4),
                 "test_auc": round(roc_auc_score(yte, p), 4), "epochs_trained": int(m.named_steps["clf"].n_iter_)})
    log(f"   {name:42s} CV {cvs.mean():.4f}  test {rows[-1]['test_auc']}")
save(pd.DataFrame(rows), "C4a_mlp_variants")

# C4b: seed stability
rows = [{"seed": s, "test_auc": round(roc_auc_score(yte, mlp(seed=s).fit(Xtr, ytr).predict_proba(Xte)[:, 1]), 4)}
        for s in (1, 7, 42, 123, 2024)]
save(pd.DataFrame(rows), "C4b_mlp_seed_stability")

# C4c: why AUC rose after recalibration
rows = []
p_base = mlp().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
rows.append({"version": "single tuned MLP (uncalibrated)", "test_auc": roc_auc_score(yte, p_base),
             "brier": brier_score_loss(yte, p_base)})
fold_probs = [mlp().fit(Xtr.iloc[a], ytr[a]).predict_proba(Xte)[:, 1]
              for a, _ in StratifiedKFold(5, shuffle=True, random_state=pipe.SEED).split(Xtr, ytr)]
p_avg = np.mean(fold_probs, axis=0)
rows.append({"version": "average of 5 fold MLPs (uncalibrated)", "test_auc": roc_auc_score(yte, p_avg),
             "brier": brier_score_loss(yte, p_avg)})
p_c5 = CalibratedClassifierCV(estimator=mlp(), method="isotonic", cv=5).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
rows.append({"version": "CalibratedClassifierCV cv=5 (as in pipeline)", "test_auc": roc_auc_score(yte, p_c5),
             "brier": brier_score_loss(yte, p_c5)})
a, b = train_test_split(np.arange(len(ytr)), test_size=0.2, stratify=ytr, random_state=pipe.SEED)
m80 = mlp().fit(Xtr.iloc[a], ytr[a])
iso = IsotonicRegression(out_of_bounds="clip").fit(m80.predict_proba(Xtr.iloc[b])[:, 1], ytr[b])
p80 = m80.predict_proba(Xte)[:, 1]
rows.append({"version": "single MLP on 80% (uncalibrated)", "test_auc": roc_auc_score(yte, p80),
             "brier": brier_score_loss(yte, p80)})
rows.append({"version": "same MLP + isotonic on held-out 20%", "test_auc": roc_auc_score(yte, iso.predict(p80)),
             "brier": brier_score_loss(yte, iso.predict(p80))})
save(pd.DataFrame(rows).round(4), "C4c_mlp_recalibration_auc")

# ---------------- C5: wider C grid for Logistic Regression ----------------
log("C5: Logistic Regression with a wider C grid (10-fold, training data only)")
gs = GridSearchCV(pipe.lr_pipe(clone(prep_std)), {"clf__C": [0.00001, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 1]},
                  scoring="roc_auc", cv=cv10, n_jobs=N_JOBS).fit(Xtr, ytr)
save(pd.DataFrame({"C": [p["clf__C"] for p in gs.cv_results_["params"]],
                   "cv10_auc_mean": gs.cv_results_["mean_test_score"].round(4),
                   "cv10_auc_sd": gs.cv_results_["std_test_score"].round(4)}), "C5_lr_wider_C_grid")
log(f"   best C = {gs.best_params_['clf__C']}  CV AUC {gs.best_score_:.4f}  (final run: C = 0.001)")
log(f"FINISHED in {(time.time() - t0) / 60:.1f} minutes. Results in {CHECKS}")
