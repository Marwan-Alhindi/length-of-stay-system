# Length of stay system: results

Built and run on 2026-12-26. Every number in the tables is read from the model registry and the database by `scripts/results_tables.py`, not typed by hand.
Companion documents: *Technical design* (data and model) and *System design* (serving and auto retrain).

## 1. Summary

- The system is built and running: data store, training pipeline, model registry, API, worker with auto retrain, reports, Docker Compose.
- 42.2 million rows from six open sources are in the store. Five model families have a published model.
- On the simulated Healora data the model is off by 0.24 days on average, against 0.29 for Aayah's second model.
- On real hospital data the models beat the simple baseline by 3% to 11%. That is honest and modest: with only what is known at admission, a stay is hard to predict.
- The auto retrain loop was replayed on seven years of real New York data. It published five new models and rejected two, with no manual step, and it caught two real changes in the data on its own.

**Verdict.** The system does what you asked: it retrains in the background, tests the new model against the one in production, and publishes only when it is better and not less safe. The models themselves are as good as open data allows. The next gain will come from real hospital data with lab values, not from more tuning.

## 2. What is in the store

| Family | Source | Rows | Periods |
| --- | --- | --- | --- |
| `sparcs` | New York SPARCS inpatient discharges (real) | 37,557,456 | 16 years, 2009 to 2024 |
| `nhds` | CDC National Hospital Discharge Survey (real) | 4,448,125 | 15 years, 1996 to 2010 |
| `diabetes` | UCI Diabetes 130-US hospitals (real) | 101,766 | 1 batch |
| `clinical` | Microsoft Hospital Length of Stay (simulated) | 100,000 | 1 batch |
| `icu` | PhysioNet Challenge 2012 (real, ICU) | 11,833 | 3 batches |
| `mimic_demo` | MIMIC-IV, MIMIC-III and eICU demos (real, tiny) | 2,578 | 3 batches, not trained |

For SPARCS and NHDS every yearly file matches the row count the source publishes. Not downloaded: the Kaggle-only set (needs an account token) and full MIMIC-IV and eICU (need your PhysioNet credentialing).

## 3. How each model scored

"Test rows" are holdout rows that no version of the model has ever trained on. "Baseline" is the best simple rule: the median stay per group (per diagnosis and age group for SPARCS and NHDS, per diagnosis for UCI, per readmission count and facility for the Microsoft set, per ICU type for ICU).

| Family | Published version | Test rows | MAE (days) | Baseline MAE | Better than baseline | Macro-F1 | Long-stay recall | Range coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `clinical` | v1 | 20,000 | 0.236 | 0.910 | 74.1% | 0.895 | 0.971 | 0.825 |
| `sparcs` | v7 | 400,000 | 3.357 | 3.506 | 4.3% | 0.539 | 0.694 | 0.801 |
| `nhds` | v1 | 30,398 | 2.430 | 2.518 | 3.5% | 0.522 | 0.598 | 0.793 |
| `diabetes` | v1 | 20,353 | 2.034 | 2.087 | 2.6% | 0.472 | 0.507 | 0.798 |
| `icu` | v1 | 791 | 6.035 | 6.761 | 10.7% | 0.496 | 0.669 | 0.803 |

How to read it:

- MAE is the average size of the error in days. "Range coverage" is how often the true stay fell inside the predicted range, which is built to be 80%. All five are honest (between 79% and 83%).
- "Long-stay recall" is the share of long stays (7 days or more, 21 for ICU) that the model flagged.
- ICU has only 791 test rows, so its numbers are the least certain.

### 3.1 The clinical model against Aayah's second model

Same data, same split recipe (stratified 60/20/20, seed 42; the test set has the same 3,596 / 2,565 / 13,839 rows per bucket as her report).

| Model | MAE (days) | Macro-F1 | R² |
| --- | --- | --- | --- |
| Aayah's second model (her report) | 0.2915 | 0.9016 | 0.9719 |
| Our published model | 0.2356 | 0.8948 | 0.9684 |
| Our pipeline with her recipe (class weights, Huber loss) | 0.2927 | 0.8973 | not recorded |

- The target was "at least match" on both numbers. It is met on MAE (19% lower) and missed on macro-F1 by 0.007.
- This is a trade-off, not a tuning accident. Her model gives every bucket the same weight in training, which lifts macro-F1 and costs accuracy in days. Ours minimises the error in days. When our pipeline uses her recipe it lands on her numbers (third row).
- I tested whether better cut points could close the gap: even the best possible cut points for our model give 0.8955. So the gap comes from the training objective.
- I kept the lower-error model because days of error is the main metric of the design. To switch, set `balance_buckets: true` and `objective: huber` in `configs/clinical.yaml`.

### 3.2 Why the real-data numbers are modest

- A stay depends mostly on things that are not known at admission: complications, procedures, how the patient responds. Our SPARCS model sees age group, sex, admission type, diagnosis group, payer and hospital. That explains about 12% of the variation in stay length (R² 0.117).
- The baseline is strong on purpose. "The median stay for this diagnosis and age group" is already a good guess, and the median is exactly the guess that minimises MAE within a group. The model can only add what the other inputs know.
- My starting guess of 10% better than baseline was too optimistic. The measured gain is 3% to 4% on the three large real datasets.
- Section 6 shows what the same model reaches with the codes that are assigned after the stay.

## 4. The retrain loop on real data

The replay started with an empty registry at 2018 and fed one SPARCS year at a time as "new data". It calls the same trigger check and the same retrain the worker uses. Both models are scored on the new year's holdout rows, which neither has trained on.

| Year that arrived | Challenger | Champion MAE on the new year | Challenger MAE | Champion coverage | Challenger coverage | Drift (max PSI) | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2018 | v1 | (no champion) | 2.985 | | 0.803 | | published |
| 2019 | v2 | 3.025 | 2.991 | 0.796 | 0.801 | 2.32, diagnosis code | published |
| 2020 | v3 | 3.252 | 3.217 | 0.772 | 0.802 | 1.12, diagnosis code | published |
| 2021 | v4 | 3.322 | 3.303 | 0.796 | 0.801 | 0.34, diagnosis code | rejected: only 0.6% better |
| 2022 | v5 | 3.369 | 3.335 | 0.791 | 0.803 | 0.32, diagnosis code | published |
| 2023 | v6 | 3.377 | 3.360 | 0.797 | 0.802 | 0.02 | rejected: only 0.5% better |
| 2024 | v7 | 3.397 | 3.357 | 0.793 | 0.801 | 2.01, hospital county | published |

What it shows:

- **2019.** The drift alarm fired at PSI 2.32 on the diagnosis code. The cause is real: New York switched its diagnosis coding scheme (CCS to CCSR) in 2018, and the first model had been trained mostly on the old codes.
- **2020, the COVID year.** The champion had scored 2.99 days on 2019. On 2020 its error jumped to 3.25 days, and its 80% range covered only 77.2% of real stays, so it was no longer honest. The challenger had seen 2020 data, including the new COVID diagnosis code: error 3.22, coverage back to 80.2%, more long stays caught (recall 0.709 against 0.682). Published.
- **2021 and 2023.** The challenger was better, but by less than the 1% the gate asks for. It was rejected and the champion stayed. Not every retrain is a publish, which is the point of having a gate.
- **2024.** The drift alarm fired at PSI 2.01 on hospital county. The cause: in the 2024 file the state labels the county "New York" where earlier years say "Manhattan" (389,375 rows). The old champion treated the new label as unknown. The challenger learned it and was published. Nobody told the system about this change; it found it.
- **Safety held every time.** In every publish the challenger's dangerous error rate was no higher than the champion's beyond noise (for example 1.80% against 1.82% in 2024).

### 4.1 What the first replay taught

The first run of the replay rejected the 2019 challenger, although it had lower error in 100% of resamples and higher macro-F1. Its own bucket cut points gave 2.13% dangerous errors against the champion's 1.94%. The model was better; its cut points had traded a little safety for accuracy.

The fix is now part of the system: before the gate, a challenger's cut points and long-stay flag are tuned for accuracy only inside two limits taken from the champion (no more dangerous errors, no fewer long stays caught). With that, the same challenger came out at 1.93% against 1.94% and was published. All results in this document are from the run after the fix.

### 4.2 An honest look ahead

Each model was also scored on the whole following year, which it never saw in any form. This is the number to trust most.

| Trained as of | Scored on | MAE (days) | Baseline MAE | Better than baseline | Range coverage |
| --- | --- | --- | --- | --- | --- |
| 2018 | 2019 | 3.022 | 3.123 | 3.2% | 0.796 |
| 2019 | 2020 | 3.238 | 3.357 | 3.5% | 0.771 |
| 2020 | 2021 | 3.313 | 3.431 | 3.4% | 0.796 |
| 2021 | 2022 | 3.423 | 3.553 | 3.7% | 0.792 |
| 2022 | 2023 | 3.347 | 3.476 | 3.7% | 0.797 |
| 2023 | 2024 | 3.384 | 3.515 | 3.7% | 0.795 |

The model keeps its edge over the baseline one year ahead (3.2% to 3.7%), and its range stays close to 80% in every year except 2020, when COVID arrived.

## 5. One model for everything?

The design said each dataset family gets its own model, and promised to test that choice. The test: put all five families into one wide table (513,599 rows, 251 columns; each family fills its own columns and is empty in the others, plus a column naming the source) and train one model on it. Each family is then scored on its own test rows, next to a model trained on that family alone with the same settings and the same rows.

| Family | Test rows | Own model MAE | Pooled model MAE | Pooled against own |
| --- | --- | --- | --- | --- |
| `sparcs` | 30,006 | 3.383 | 3.386 | 0.1% worse |
| `clinical` | 20,000 | 0.237 | 0.251 | 5.8% worse |
| `diabetes` | 20,353 | 2.031 | 2.034 | 0.2% worse |
| `nhds` | 30,064 | 2.460 | 2.471 | 0.5% worse |
| `icu` | 2,312 | 6.489 | 6.537 | 0.7% worse |

The pooled model is worse for every family, never better. The datasets share no columns, so the pooled model can only learn each source on its own, with less capacity for each. One model per family stays. (This experiment uses a sample of up to 150,000 rows per family and no tuning, so its MAE values differ slightly from section 3.)

## 6. What the codes assigned after the stay would add

The real SPARCS model may only use what is known at admission. As a reference, the same model was trained once more with the codes that coders assign after the stay (APR DRG, severity of illness, risk of mortality, procedure). It is not registered and not served. Both were trained as of 2023.

| Inputs | Scored on | MAE (days) | Baseline MAE | Better than baseline | R² | Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Known at admission | 2023 holdout | 3.360 | 3.503 | 4.1% | 0.111 | 0.543 |
| Known at admission | all of 2024 | 3.384 | 3.515 | 3.7% | 0.110 | 0.533 |
| Plus codes assigned after the stay | 2023 holdout | 2.817 | 3.503 | 19.6% | 0.377 | 0.601 |
| Plus codes assigned after the stay | all of 2024 | 2.835 | 3.515 | 19.3% | 0.373 | 0.592 |

- With the after-the-stay codes the error drops by 16% and the explained variation more than triples (R² 0.11 to 0.38). The most important inputs become the DRG, the procedure and the severity code.
- This is the price of the leakage rule, and it is the right price: those codes do not exist when the prediction is needed.
- It also shows where real gains are: information about severity and planned procedures that a hospital does have at admission (triage score, vitals, labs, the planned operation). Open data does not carry it; a hospital's own records do.

## 7. Checks that were run

- **Test suite: 56 tests pass.** 32 check the four smaller real datasets in the store (unique ids, clean target, every configured column exists). The rest run the whole loop on a small synthetic family: first model, a retrain on unchanged data is rejected, bad input is refused, a new batch with an unseen diagnosis code gets a new champion, the API swaps to it with no restart, rollback, a bad file goes to quarantine, matured outcomes become training rows, automatic rollback after repeated failures.
- **API on the real models.** Every endpoint was called against the five published models. The Healora endpoint was called with the `patient_example.json` from Aayah's package and answered "Within 2 Days" at 81.2% confidence with an estimated discharge time, in the shape her app expects. A field that is only known at discharge was refused by name.
- **Docker.** The four containers (postgres, mlflow, api, worker) were started on a small synthetic dataset. The worker trained and published a first model, a new batch file was dropped in, the worker retrained and published version 2, and the API was answering with version 2 about 20 seconds later with no restart. A rollback call put version 1 back.

## 8. What differs from the design

| Topic | Design draft | As built | Why |
| --- | --- | --- | --- |
| Split | Train on 2019 to 2022, validate on 2023, test on 2024 | A hash picks 20% of every year as holdout forever; the model also trains on the newest year | A model that never trains on the newest year cannot adapt to a shift such as 2020 |
| SPARCS tuning | Optuna search | Fixed settings from a direct comparison of objectives | One SPARCS fit takes minutes; the comparison answered the main question (L1 objective: 3.008 days against 3.042) |
| Gate, guard metrics | "Not worse than the champion" | "Not worse beyond noise", plus long-stay precision | On small samples a strict rule rejects on chance alone |
| Safety | Only checked by the gate | Also built into calibration (section 4.1) | Found by the first replay |
| Database | Postgres | Postgres in Docker, SQLite file on a laptop | No database server to install for local use |
| Acceptance, real data | Guess of 10% better than baseline | 3% to 4% measured | Section 3.2 |

## 9. Limits and next steps

- **Public data is not your hospital's data.** These scores do not carry over. What carries over is the loop: point it at real admissions and outcomes and it retrains on them.
- **No open dataset has both real patients and lab values.** SPARCS is real without labs; the Microsoft set has labs but is simulated. Full MIMIC-IV closes that gap and needs your PhysioNet credentialing. The adapter is ready and tested on the demo.
- **The SPARCS diagnosis is coded after discharge.** Using it as the admitting diagnosis flatters the model a little.
- **Publishing is automatic.** That is right for a sandbox. For clinical use set `auto_promote: false` so a person approves each publish; the gate report is the evidence they would read.
- **Upstream relabels** such as Manhattan to New York could be normalised in the adapter. I left this one in because it shows the drift alarm working.
- **One machine.** Good for a sandbox, and the first thing to change for real use.

How to run everything is in `README.md`.
