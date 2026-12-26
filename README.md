# Length of stay system

Predicts how long a patient will stay in hospital, and keeps its own model fresh: when new data arrives a new model is trained in the background, tested against the one in production, and published only if it passes. Production keeps answering the whole time.

## Documents

| File | What it covers |
|---|---|
| `docs/summary.pdf` | Two-page summary of all the work in diagrams, including what was collected from Aayah and the foot ulcer project |
| `docs/results.pdf` | What was built, how every model scored, and what the replay of the retrain loop showed |
| `docs/technical-design.pdf` | Data sources, model families, leakage rule, splits, model outputs |
| `docs/system-design.pdf` | Architecture, auto retrain loop, promotion gate, publish and rollback, API |

The PDFs are built from the Markdown files in `docs/src/` with `python3 docs/src/build_pdf.py`.

## Layout

```
src/los/
├── data/         download, one adapter per source, validation, the Parquet store, the split
├── features/     preprocessing, engineered features
├── models/       training, the decision layer, the model bundle
├── evaluation/   metrics, baselines, the promotion gate
├── registry/     champion, previous, challenger on top of MLflow
├── serving/      the FastAPI app and the hot swap
├── worker/       ingest, triggers, the retrain loop, automatic rollback
├── monitoring/   drift, live accuracy, HTML reports
├── pipeline.py   one retrain from start to finish
├── replay.py     replays stored periods as "new data" to test the loop
└── cli.py        the `los` command
configs/          one YAML file per model family
tests/            pytest suite (a synthetic family runs the whole loop in seconds)
data/             raw files and the Parquet store (not in git)
reports/          HTML reports written by the worker
```

## Run it on this machine

Everything runs from the project root with the virtual environment in `.venv`.

```
.venv/bin/los data list                      what is in the store
.venv/bin/los status                         champion, previous and every version per family
.venv/bin/los serve                          API on http://127.0.0.1:8000 (docs at /docs, reports at /reports/)
.venv/bin/los worker                         the retrain loop, checks every 60 seconds
.venv/bin/python -m pytest                   the tests
```

The API and the worker are two separate processes. Start each in its own terminal.

One prediction:

```
curl -s http://127.0.0.1:8000/predict/clinical -H 'content-type: application/json' -d '{
  "patient": {"gender": "F", "facid": "B", "rcount": 1, "glucose": 136.4, "bmi": 29.8, "pulse": 72,
              "creatinine": 1.03, "sodium": 136.5, "hematocrit": 40, "neutrophils": 9.4,
              "bloodureanitro": 12, "respiration": 16, "secondarydiagnosisnonicd9": 2},
  "encounter_id": "demo-1"}'
```

Report what really happened, once the patient is discharged:

```
curl -s http://127.0.0.1:8000/outcomes -H 'content-type: application/json' -d '{"encounter_id": "demo-1", "actual_days": 3}'
```

## How new data gets in

1. Drop a CSV or Parquet file with the family's columns into `data/incoming/<family>/`. The worker validates it. A good file becomes a new period in the store. A bad file is moved to `data/quarantine/<family>/` with a text file that says why.
2. Outcomes reported to the API. A prediction plus its actual stay becomes a training row once the admission is older than the maturity window.

Either way the worker then checks the triggers, trains a challenger, runs the gate, and publishes or rejects.

## Useful commands

```
.venv/bin/los retrain sparcs                 train a challenger now and run the gate
.venv/bin/los rollback sparcs                swap champion and previous
.venv/bin/los approve sparcs                 publish a waiting challenger (when auto_promote is off)
.venv/bin/los replay sparcs 2018             replay stored years as new data (needs an empty registry for that family)
.venv/bin/los data download all              fetch every open source again
.venv/bin/los data build all                 rebuild the Parquet store from the raw files
sh scripts/train_all.sh                      build every model from an empty registry (about an hour)
```

To start again from nothing, stop the API and the worker and delete `los.db`, `mlflow.db`, `mlartifacts/` and `reports/`. The data in `data/` is not touched.

## Run it with Docker

```
docker compose up --build
```

Four services start: `postgres`, `mlflow` (http://localhost:5001), `api` (http://localhost:8000) and `worker`. The worker reads the store from `./data`, so build the store first with the commands above. On first start there is no champion, so the worker trains one for each family in `LOS_FAMILIES` (default `clinical,sparcs`). Set `LOS_ADMIN_TOKEN` to protect the `/admin` calls, and `POSTGRES_PASSWORD` to change the database password.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `LOS_DATABASE_URL` | SQLite file `los.db` | Predictions, outcomes, retrain history |
| `MLFLOW_TRACKING_URI` | SQLite file `mlflow.db` | Model versions and the champion pointer |
| `LOS_MODEL_POLL_SECONDS` | 30 | How often the API looks for a new champion |
| `LOS_WORKER_INTERVAL_SECONDS` | 60 | How often the worker wakes up |
| `LOS_ADMIN_TOKEN` | not set | When set, `/admin` calls need the header `X-Admin-Token` |

Per-family settings (features, split, gate thresholds, triggers, `auto_promote`) are in `configs/<family>.yaml`.

Aayah's original Healora files are in `../healora-length-of-stay/` and are not changed by this project.
