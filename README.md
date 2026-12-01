# A Machine Learning Approach to Forecasting Mental Health Risk from Socioeconomic and Demographic Indicators: Evidence from the UK Household Longitudinal Study

MSc group project, University of the West of Scotland, School of Computing, Engineering and Physical Sciences (2026–27).

This repository holds the **code only**. It contains no survey data, no trained models and no record-level output, as the UK Data Service End User Licence requires.

---

## What the project does

The code forecasts whether a respondent to Understanding Society (UKHLS) will screen positive for psychological distress at Wave 15. Screening positive means a GHQ-12 caseness score of 4 or more. The forecast uses only information from Waves 12 to 14.

| Research question | What the code compares | Where in the code |
|---|---|---|
| 1. Missing data | Median, iterative and KNN imputation (listwise deletion as a reference) | `ukhls_pipeline.py`, RQ1 block |
| 2. Feature sets | Full, static-only and no-GHQ feature sets | `ukhls_pipeline.py`, RQ2 block |
| 3. Models | Logistic Regression, Random Forest, XGBoost, neural network (MLP); DeLong and McNemar tests | `ukhls_pipeline.py`, RQ3 blocks |
| 4. Contributing factors | SHAP values, Gini and permutation importance, LR coefficients | `ukhls_pipeline.py`, RQ4 block |
| 5. Calibration | Brier score and reliability plots before and after isotonic recalibration | `ukhls_pipeline.py`, RQ5 block |

All models share one protocol: a stratified 85/15 split, random seed 42, and fold files built from the training portion. Every preprocessing step is refitted inside each training fold, and the test set is never used for tuning or selection. Test results are reported for each comparison (imputation, feature sets and final models). Recall, precision, F1-score, the confusion matrices and McNemar's test use a threshold of 0.5 on the probabilities before recalibration.

## Files

| File | Purpose |
|---|---|
| `ukhls_pipeline.py` | Full pipeline: load, merge, clean, build features, split, tune, evaluate, explain, recalibrate, and save outputs |
| `checks_c4_c5.py` | Diagnostic checks on the neural network and the Logistic Regression penalty (reported in Section 5.3 of the report) |
| `make_figure_4_1.py` | Draws the pipeline diagram (Figure 4.1) |
| `dashboard_app.py` | Local Streamlit dashboard that presents the results and a risk estimator |
| `requirements.txt` | Package versions used in the final run |

## How to reproduce

### 1. Get the data (each user registers separately)
1. Register with the [UK Data Service](https://ukdataservice.ac.uk/) and accept the End User Licence.
2. Download **Understanding Society: Waves 1–15, 2009–2024 and Harmonised BHPS (SN 6614)** in Stata format.
3. Keep the files on your own computer. Do not upload them anywhere.

The pipeline uses `l_indresp.dta`, `m_indresp.dta`, `n_indresp.dta` and `o_indresp.dta` (Waves 12 to 15).

### 2. Install the packages
Python 3.14 was used for the final run.
```bash
pip install -r requirements.txt
```

### 3. Set your folders
Open `ukhls_pipeline.py` and replace the `PATH\TO\...` placeholders in the CONFIG section:
- `DATA_DIR`: the folder that holds the `.dta` files (subfolders are searched too)
- `OUT_DIR`: where the outputs should go

### 4. Run the pipeline
```bash
python ukhls_pipeline.py            # full run (about 30 minutes)
python ukhls_pipeline.py --quick    # small searches, to test the set-up first
```
The pipeline writes two folders:

| Folder | Contents | Share? |
|---|---|---|
| `pipeline_outputs/outputs_to_share/` | Aggregated tables (CSV), figures and `run_log.txt` | Yes, within the group |
| `pipeline_outputs/private_do_not_share/` | Split identifiers and the calibrated models | **No**, keep it local |

### 5. Run the dashboard
Replace the `PATH\TO\...` placeholder for `PROJECT` at the top of `dashboard_app.py` with your project folder, or set the `UKHLS_PROJECT` environment variable. Then run:
```bash
streamlit run dashboard_app.py --server.address localhost
```
Open `http://localhost:8501`. The `--server.address localhost` setting keeps the dashboard reachable from your own computer only.

## Data protection

- The `.gitignore` blocks `.dta` files, the `private_do_not_share` folder and all `.joblib` model files.
- Trained models are not published, because they were fitted on licensed survey records.
- The dashboard reads only aggregated outputs and locally saved models. Its default input values are medians and most common categories learned by the models, not individual records.
- The dashboard is for research and teaching only. Its estimates must not guide clinical or personal decisions.

## Citation of the data

University of Essex, Institute for Social and Economic Research (2024) *Understanding Society: Waves 1–15, 2009–2024 and Harmonised BHPS: Waves 1–18, 1991–2009* [data collection]. 19th edn. UK Data Service. SN: 6614.

## Group members (Group 9)

- Eric Anamoo Ebbah
- Sarah Gurah
- Saif Ud Din Khan
- Eugene Owuraku Baah Quardson
- Ayesha Rafique
