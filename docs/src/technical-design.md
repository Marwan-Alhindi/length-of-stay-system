# Length of stay system: technical design

As built, 2026-12-26. The numbers every model reached are in *Results*.
This document covers the data and the model. Its companion, *System design*, covers serving, auto retrain and publishing.

## 1. Overview

- We build a system that predicts hospital length of stay (LOS: days from admission to discharge) and keeps its model fresh by itself.
- When new data arrives, a new model is trained in the background, tested against the model in production, and published only if it passes. Production keeps answering the whole time.
- Code and data live in `Mo'eentech/length-of-stay-system/`. Aayah's files in `healora-length-of-stay/` stay untouched and are the baseline to beat.
- Stack: Python, LightGBM, MLflow, FastAPI, Docker Compose. The database is SQLite on a laptop and Postgres in Docker.

## 2. Goals and non-goals

**Goals for v1**

- Download every open LOS dataset we can get (section 4) and train all of them through one shared pipeline.
- A model that does well on a locked test set, where "well" is defined before training (section 5.3).
- Auto retrain with a champion, a challenger and a promotion gate (see *System design*).
- An API that the Healora app, or anything else, can call.

**Non-goals for v1**

- Use on real patients. Public data proves the system works, not that it is clinically accurate.
- A new web interface. The Healora PHP app already exists.
- Cloud deployment. v1 runs on one machine with Docker Compose.
- Deep learning or time-series models.
- Datasets that need personal credentialing (full MIMIC-IV, full eICU). See decision 3 in section 7.
- Kaggle-only datasets. They need an account token.

## 3. Core concepts

- **Model family**: a group of datasets that share the same columns. Each family has its own model. Example: the `sparcs` family has age group and diagnosis, the `clinical` family has lab values.
- **Baseline**: the simplest possible predictor, used as the bar to clear. Example: always predict the median stay for that diagnosis.
- **Leakage**: training on something that is not known at prediction time. Example: the total cost of the stay is only known after discharge, so using it to predict the stay is cheating.
- **Locked test set**: rows set aside once and never used for training or tuning, so the final score is honest.

## 4. Data

### 4.1 Sources

Everything below is downloaded and stored as Parquet, except the last two rows. "Open" means a direct download with no account.

| Source | Real data? | In the store | LOS column | Main inputs | Access |
| --- | --- | --- | --- | --- | --- |
| New York SPARCS inpatient discharges, 2009 to 2024 | Yes | 37,557,456 rows in 16 yearly files, every year matches the source count | `Length of Stay`, days, capped at `120+` | Age group, gender, admission type, emergency flag, diagnosis group, procedure, APR DRG, severity, payer, facility | Open (health.data.ny.gov) |
| Microsoft Hospital Length of Stay | No, simulated | 100,000 rows | `lengthofstay`, 1 to 17 days | Labs, vitals, 11 condition flags, readmission count, facility | Open (Microsoft GitHub) |
| UCI Diabetes 130-US hospitals, 1999 to 2008 | Yes | 101,766 rows, 71,518 patients | `time_in_hospital`, 1 to 14 days | Age, admission type and source, diagnoses, medications, counts of labs and procedures | Open, CC BY 4.0 |
| CDC National Hospital Discharge Survey, 1996 to 2010 | Yes, national sample | 4,448,125 rows in 15 yearly files, every year matches the documented count | Days of care | Age, sex, diagnoses (ICD-9), procedures, region, hospital size, payer | Open (CDC public-use files) |
| PhysioNet Challenge 2012 | Yes, ICU only | 11,833 ICU stays in three sets (167 of the 12,000 have no recorded stay) | `Length_of_stay`, days | First 48 hours of vitals and labs | Open |
| MIMIC-IV demo, MIMIC-III demo, eICU demo | Yes, ICU | 275, 129 and 2,174 hospital stays | Admission and discharge times | Age, gender, admission type and source, insurance | Open, ODbL licence |
| Kaggle AV Healthcare Analytics II | Unclear origin | Not downloaded | `Stay`, in bins | Department, ward, severity, age | Needs a Kaggle account |
| Full MIMIC-IV, full eICU | Yes | Not downloaded | Yes | Real labs and vitals | Needs PhysioNet credentialing |

SPARCS is the centre of this design: it is the only source that is real, large and open. Its one gap is that it has no lab values.

SPARCS changed over the years, and the adapter handles it: column names differ between years, the same value is spelled differently ("0 to 17" and "0-17"), and the diagnosis coding scheme changed from CCS to CCSR in 2018.

### 4.2 Why one model per family and not one big table

The datasets do not share columns, so they cannot be stacked into one table. Example: SPARCS knows the diagnosis but no lab value, the Microsoft set knows glucose and creatinine but no diagnosis. A single model over both would be mostly empty cells and would learn each source separately anyway.

So every source goes through the same pipeline (same code, same gate, same registry) but trains its own model:

| Family | Datasets | Role |
| --- | --- | --- |
| `sparcs` | New York SPARCS | The main real-data model, and the data we replay to test the retrain loop |
| `clinical` | Microsoft | Same inputs as the Healora app. Its first champion is a reproduction of Aayah's second model |
| `diabetes` | UCI | Real-data benchmark |
| `nhds` | CDC survey | Real-data benchmark from an older period |
| `icu` | Challenge 2012 | Small ICU benchmark. Prediction time is 48 hours after ICU admission, and its buckets are 7 and 14 days |
| `mimic_demo` | The three demos | Too small to train on. A tested adapter that is ready for the full versions. Not served |

We ran the pooled model once as an experiment, so the choice rests on a number and not on my opinion. The result is in *Results*, section 5.

### 4.3 Leakage rule

Prediction time is admission. A column is allowed only if it is known then.

- SPARCS drops `Total Charges`, `Total Costs` and `Patient Disposition`, all known only at discharge.
- SPARCS `APR DRG`, severity, risk of mortality and procedure are assigned by coders after the stay. They are excluded from the real model (feature set `admission`) and used only in a reference model (feature set `coded`) that shows the upper bound.
- The SPARCS diagnosis group is kept as a stand-in for the admitting diagnosis. This is slightly optimistic and is stated in every report.
- Calendar year is never a feature. A model that depends on the year cannot serve a year it never saw (an open item in the Healora notes).

### 4.4 Splits

Every row gets one role, and a row keeps its role forever.

| Role | Share | Used for |
| --- | --- | --- |
| `holdout` | 20% of every period | Never used for training by any model version. The gate scores on these rows |
| `val` | 5 to 10% | Early stopping and tuning |
| `cal` | 5 to 10% | Calibrating the buckets and the range |
| `fit` | The rest | Training |

- The holdout is chosen by a hash of the row id, so it is the same rows every time we retrain. Where a family has a patient id (UCI), the hash is on the patient, so one patient never appears in both train and test.
- For SPARCS and NHDS (one period per year), a model "as of 2023" trains on the last four years including 2023, and takes its `val` and `cal` rows from 2023 only, so it is calibrated on the newest data. The whole next year (2024) is an honest look ahead that is reported but never used.
- The Microsoft set keeps Aayah's recipe (stratified 60/20/20, seed 42) so our numbers can be compared with hers. Her 20% validation part is split in two for `val` and `cal`. Her 20% test part is our holdout.

This differs from the draft, which trained on 2019 to 2022 and only validated on 2023. Training on the newest year as well lets a new model adapt when the data shifts.

## 5. Model

### 5.1 What the model outputs

- A number of days, from a regression model (the approach of Aayah's second model).
- A range, from two extra quantile models, widened or narrowed on calibration rows until it covers 80% of them. Example: "3 days, likely between 2 and 6".
- A bucket, derived from the days by a small decision layer whose cut points are tuned on calibration rows. When a champion exists, the cut points may not produce more dangerous errors than the champion does.
- Default buckets are Healora's three (within 1 day, within 2 days, 3+ days) plus a long-stay flag for 7 days or more, because "3+ days" covers most patients and says little.

### 5.2 Candidates

- Baselines first: the overall median, and the median per diagnosis group. A model that cannot beat these is not worth publishing.
- LightGBM as the default, with XGBoost and CatBoost as alternatives. Tuned with Optuna under a time budget, except SPARCS, whose settings come from a direct comparison (see *Results*).
- The target is trained on a log scale because stays are skewed: many short ones, few very long ones.

### 5.3 What "does well on the test set" means

| Metric | Meaning | Why it matters |
| --- | --- | --- |
| MAE in days (main metric) | Average size of the error | Easy to read: "off by 1.2 days on average" |
| Macro-F1 on the buckets | Accuracy averaged over buckets | Comparable with Healora's reports |
| Long-stay recall | Share of the 7+ day stays that we flag | Long stays are what bed planning needs |
| Dangerous errors | Predicted within 1 day, actually 3+ days | The costly mistake |
| Range coverage | How often the true value falls in the predicted range | Checks that the range is honest (target 80%) |
| Subgroup gap | MAE per age group, gender and facility | No group should be much worse |

Acceptance targets, and what happened (details in *Results*):

- `clinical`: at least match Aayah's second model on the same test split (macro-F1 0.90, MAE 0.29 days).
- `sparcs` and the other real families: beat the best baseline. My starting guess of 10% lower MAE turned out to be too optimistic for inputs known at admission.
- Real data scores far below the simulated set, as expected.

## 6. Risks and limits

- Public data is not Saudi hospital data. Scores here do not carry over. What carries over is the pipeline: once real data flows in, the same system retrains on it.
- No open dataset has both real patients and lab values. SPARCS is real without labs, the Microsoft set has labs but is simulated. Only credentialed MIMIC-IV closes that gap.
- The SPARCS diagnosis is coded after discharge, so using it as the admitting diagnosis flatters the model a little.
- This laptop has 18 GB of memory and 35 GB of free disk. Training uses a window of recent years, not all 37.6 million rows at once.

## 7. Decisions taken

You said to build with the defaults, so these are what was built. Each one is a setting that can be changed later.

| # | Decision | What was built |
| --- | --- | --- |
| 1 | Which family is "production" first | Both `clinical` and `sparcs` are served, and so are `diabetes`, `nhds` and `icu` |
| 2 | Kaggle-only datasets | Skipped |
| 3 | Full MIMIC-IV (real patients with labs) | Not included. It needs your PhysioNet credentialing. The adapter is ready and tested on the demo |
| 4 | SPARCS scope | All 16 years downloaded, training window of 4 years, 2018 to 2024 replayed |
| 5 | Buckets | Healora's three plus a long-stay flag at 7 days (ICU: 7 and 14 days, flag at 21) |
