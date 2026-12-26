# Length of stay system: system design

As built, 2026-12-26. What the system did when it ran is in *Results*.
This document covers how the system runs: serving, auto retrain and publishing. Its companion, *Technical design*, covers the data and the model.

## 1. Overview

- The system serves length of stay predictions from an API and retrains its own model when new data arrives.
- The model in production keeps answering while a new one is trained and tested in a separate process. The new one is published only if it passes a fixed list of checks.
- There is one model per dataset family (`sparcs`, `clinical` and others, see *Technical design* section 4.2). Every family uses the same loop described here.
- It runs on one machine, either as two plain processes (API and worker) or with Docker Compose: four services (api, worker, mlflow, postgres). Both ways were run and checked.

## 2. Core concepts

- **Champion**: the model version that production is using now.
- **Challenger**: a newly trained version that is not published yet.
- **Promotion gate**: the list of checks a challenger must pass to replace the champion (section 4.3).
- **Registry**: the store of all model versions and of which one is the champion. We use MLflow.
- **Drift**: new data looks different from the data the champion was trained on. Example: in 2020 COVID changed who was admitted and for how long.
- **Label maturity**: the true LOS is only known at discharge. A patient admitted yesterday who will stay 20 days has no label yet (section 4.5).

## 3. Architecture

```mermaid
flowchart TB
    APP[Healora app or any client]
    SRC[Open datasets]
    NEW[New data batch]
    subgraph serving [Serving: always on]
        API[FastAPI API]
        PG[("Postgres: predictions and outcomes")]
    end
    subgraph training [Training: in the background]
        RAW[("Raw data as Parquet")]
        IN[Incoming folder]
        W[Worker: validate, train, gate, publish]
        REP[Reports]
    end
    REG[("MLflow registry: model versions and the champion pointer")]
    APP -->|predict, report actual LOS| API
    API -->|log| PG
    SRC -->|download| RAW
    NEW --> IN
    RAW --> W
    IN --> W
    PG -->|matured labels| W
    W --> REP
    W -->|register challenger, move champion| REG
    REG -->|champion model| API
```

- The API answers predictions with the champion model, logs every prediction to Postgres, and receives the actual LOS when a patient is discharged.
- The worker validates new data, trains, runs the gate and publishes. It is a separate container, so heavy training never slows the API.
- The MLflow registry stores every model version with its metrics, its training data version and the code version. It also holds the `champion` pointer.
- The database stores predictions, actual outcomes, training runs and gate decisions. It is Postgres in Docker and a SQLite file on a laptop.
- Raw data is stored as Parquet files and never edited. Each training run records exactly which files it used.
- Reports are HTML pages written by the worker: one per retrain with every gate check, a status page with live accuracy per week, and the replay summary. The API serves them under `/reports/`.

## 4. Auto retrain

### 4.1 What starts a retrain

| Trigger | Default rule |
| --- | --- |
| No champion | A family has data but no published model yet |
| New data | At least 5,000 new rows the champion has never seen, or 5% of its training set |
| Schedule | The champion is older than 90 days |
| Drift | In the last two weeks of requests, one of the champion's ten most important inputs moved past PSI 0.2 against its training data |
| Accuracy drop | Live MAE over two weeks is 10% worse than the MAE the gate measured |
| Manual | `los retrain sparcs`, or `POST /admin/retrain` |

PSI (population stability index) is a standard score for how far a distribution has moved. Under 0.1 is stable and over 0.2 is a real shift.

### 4.2 The loop

```mermaid
sequenceDiagram
    participant D as New data
    participant W as Worker
    participant R as Registry
    participant A as API
    Note over A: serves champion v7 the whole time
    D->>W: 1. batch arrives
    Note over W: 2. validate columns, ranges, leakage
    Note over W: 3. snapshot the data, split by time
    Note over W: 4. train and tune the challenger
    W->>R: 5. register challenger v8
    Note over W: 6. gate: v8 against v7 on the same unseen rows
    alt gate passes
        W->>R: 7. champion = v8, previous = v7
        R-->>A: 8. API sees it, loads v8
        Note over A: 9. swaps to v8, open requests finish on v7
    else gate fails
        W->>R: v8 rejected, v7 stays
    end
```

A bad batch stops at step 2 and is moved to a quarantine folder with the reason. Nothing is trained on it.

### 4.3 Promotion gate

Both models are scored on the same rows that neither has trained on: the holdout rows of the periods the champion has never seen. All checks must pass. A first model, with no champion to compare with, only has to pass the checks that need no champion.

| Check | Default rule |
| --- | --- |
| Better on the main metric | Challenger MAE at least 1% lower, and the difference holds in a bootstrap test |
| No harm on guard metrics | Macro-F1, long-stay recall, long-stay precision and dangerous errors are not worse than the champion beyond noise (a small fixed tolerance, or two standard errors when the sample is small) |
| No subgroup left behind | No age, gender or facility group gets more than 5% worse |
| Honest range | Coverage between 77% and 83% |
| Does not forget | MAE on the holdout rows of older periods is not more than 1% worse than the champion's |
| Beats the baselines | Still better than the per-diagnosis median |
| Technically sound | Saves and reloads to the same predictions, same input columns as the champion, repeatable output, under 50 ms for one prediction (95th percentile) |

The version that passed the gate is the exact version that ships. We do not refit on extra data after testing, because the refitted model would be untested.

**Safety first.** A challenger is calibrated to be at least as safe as the champion before it reaches the gate. On the calibration rows we measure the champion's dangerous error rate and its long-stay recall. The challenger's bucket cut points and long-stay flag are then tuned for accuracy only inside those two limits. The gate checks the result on unseen rows. Without this step a better model could be rejected just because its own cut points happened to trade a little safety for accuracy. The first replay showed exactly that, which is why the step exists (see *Results*, section 4).

### 4.4 Publish and rollback

- Publishing is moving the `champion` pointer in the registry. The API checks the pointer every 30 seconds, loads the new model beside the old one, then swaps. No restart and no dropped request.
- Every response carries the model version, so any prediction can be traced to the model that made it.
- The old champion stays in the registry as `previous`, and its bundle stays in the API's memory cache. `los rollback sparcs` moves the pointer back in seconds.
- Automatic rollback in the first 6 hours after a publish, if the new champion fails on 5 predictions or its live predictions move abnormally far from what it produced in training (PSI above 0.5).
- A switch, `auto_promote`, decides whether a passing challenger is published at once or waits for a person (`los approve` or `POST /admin/approve`). It is on by default (decision 6).

### 4.5 Label maturity

The newest admissions only have labels for patients who already left, which are the short stays. Training on them would teach the model that everyone leaves quickly.

Rule: an admission is used for training only once it is older than the maturity window (default 30 days, when nearly all patients have been discharged). Patients still in hospital after the window enter with their stay so far and a `censored` mark, which means "at least this long". Censored rows count as long stays but are left out of the error numbers, because their true stay is not known yet.

### 4.6 Model states

```mermaid
stateDiagram-v2
    [*] --> challenger: training finished
    challenger --> rejected: gate fails
    challenger --> champion: gate passes
    champion --> previous: a newer champion is published
    previous --> champion: rollback
    previous --> archived: two versions later
```

### 4.7 Testing the loop itself

We replay history with SPARCS. Start with an empty registry at 2018, then reveal 2019, 2020, 2021 and so on as "new data" and let the system run. The replay has no logic of its own: it calls the same trigger check and the same retrain the worker uses. This shows whether the triggers fire, whether the gate promotes the right models, and what happens in 2020 when COVID shifts the data. The outcome is in *Results*, section 4.

A second proof is the test suite: a small synthetic family runs the whole loop (train, gate, publish, serve, swap, roll back, ingest, quarantine, automatic rollback) in seconds.

## 5. API

| Method and path | Purpose |
| --- | --- |
| `POST /predict/{family}` | One patient in, days, range, bucket, bucket probabilities, long-stay flag and model version out |
| `POST /predict/{family}/batch` | Many patients at once. A bad row gets its own error and does not block the others |
| `POST /outcomes` | Report the actual LOS at discharge. This is how new training data is born |
| `GET /models` | Which version is champion per family, with its metrics and its input fields |
| `GET /health` | Is the service up and which models are loaded |
| `POST /admin/retrain`, `POST /admin/rollback`, `POST /admin/approve` | Manual controls. They need a token when `LOS_ADMIN_TOKEN` is set |
| `POST /healora/predict` | Takes the JSON the Healora app sends and answers in the shape its own engine returns |
| `GET /reports/` | The HTML reports |

Invalid input is rejected with every problem listed and is never silently filled with defaults. The Healora notes list silent defaults as a past problem. An input that is only known at discharge is refused by name. A category the model has never seen is accepted with a warning.

## 6. Monitoring

- Every prediction is stored with its inputs, output and model version.
- When outcomes arrive they are joined to the predictions, giving live accuracy per week.
- A drift report compares each week's inputs with the training data.
- Every gate decision is stored with the result of each check, so "why was v8 rejected" always has an answer.

## 7. Data model

| Table | Key columns | Purpose |
| --- | --- | --- |
| `predictions` | id, family, model_version, encounter_id, inputs, predicted_days, low, high, bucket, admitted_at | Audit and monitoring |
| `outcomes` | prediction_id, actual_days, discharged_at | Labels, joined to predictions |
| `datasets` | id, family, files, content hash, row count | The exact data a run used |
| `training_runs` | id, family, dataset_id, trigger, status, model_version, mlflow_run_id | One row per retrain |
| `gate_results` | training_run_id, check name, champion value, challenger value, passed | Why a model was published or rejected |
| `promotions` | family, from_version, to_version, mode (bootstrap, auto, manual, rollback, auto_rollback), at | History of what was in production |
| `retrain_requests` | family, reason, status | Manual requests waiting for the worker |
| `ingested_batches` | family, source, period, rows, status, detail | Every batch accepted or quarantined |
| `model_errors` | family, model_version, error, at | Failed predictions, read by the automatic rollback |

## 8. Tech stack and repo layout

| Need | Choice | Why |
| --- | --- | --- |
| Models | LightGBM, with XGBoost and CatBoost as alternatives | What Healora already uses, fast on a laptop, handles missing values |
| Tuning | Optuna | Already used in Aayah's notebooks |
| Data | Parquet files read with DuckDB and pandas | 37.6 million rows do not fit comfortably in 18 GB of memory as CSV |
| Validation | pandera | Declares allowed columns and ranges in one place |
| Tracking and registry | MLflow | Standard, runs locally, has the champion pointer built in |
| API | FastAPI | Typed requests, automatic docs |
| Storage | Postgres in Docker, SQLite on a laptop | API and worker write at the same time |
| Running it | Docker Compose: api, worker, mlflow, postgres | One command, and it can move to a server unchanged |

```
length-of-stay-system/
├── docs/            these documents
├── data/            raw, incoming, quarantine, parquet (not in git)
├── src/los/
│   ├── data/        download, one adapter per source, validation, store, split
│   ├── features/    preprocessing, engineered features
│   ├── models/      training, tuning, decision layer, model bundle
│   ├── evaluation/  metrics, baselines, gate
│   ├── registry/    champion, challenger, promote, rollback
│   ├── serving/     FastAPI app, hot swap
│   ├── worker/      ingest, triggers, retrain loop, automatic rollback
│   ├── monitoring/  drift, live accuracy, reports
│   ├── pipeline.py  one retrain from start to finish
│   └── replay.py    replays stored periods as new data
├── configs/         one file per family (columns, split, gate thresholds)
├── tests/
├── Dockerfile, docker-compose.yml
└── README.md
```

## 9. Milestones

All six are done.

- **M1, data**: every open source downloaded, one adapter per source, validation, Parquet store.
- **M2, training**: baselines, locked holdouts, tuned models, MLflow tracking. The first `clinical` champion follows the recipe of Aayah's second model.
- **M3, serving**: API with the champion, prediction log, outcomes endpoint.
- **M4, auto retrain**: worker, triggers, gate, publish, hot swap, rollback, automatic rollback.
- **M5, proof**: the SPARCS replay and the reports.
- **M6, packaging**: Docker Compose, README, and the Healora-compatible endpoint.

## 10. Risks and limits

- Publishing a model with no human in the loop is risky in a clinical setting. The gate reduces that risk, the approval switch removes it.
- The gate is only as good as the fresh rows it scores on. A small or unrepresentative batch can let a worse model through, which is why the locked test set and the minimum batch size exist.
- One machine means one point of failure. That is acceptable for a sandbox and is the first thing to change for real use.

## 11. Decisions taken

| # | Decision | What was built |
| --- | --- | --- |
| 6 | Publish mode | Automatic when the gate passes. Set `auto_promote: false` in a family's config to require a person |
| 7 | Healora-compatible endpoint | Built: `POST /healora/predict` |
