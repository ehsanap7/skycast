# SkyCast

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/)
[![uv](https://img.shields.io/badge/packaging-uv-de5fe9.svg)](https://docs.astral.sh/uv/)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://docs.astral.sh/ruff/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**SkyCast** is an end-to-end MLOps weather forecasting platform. It covers the full machine
learning lifecycle (data collection, feature engineering, training, deployment, and monitoring
with automated feedback loops) using local, open-source tools.

The architecture follows the
[AWS Well-Architected Machine Learning Lens](https://docs.aws.amazon.com/wellarchitected/latest/machine-learning-lens/machine-learning-lens.html)
lifecycle, implemented without AWS.

> **Status:** 🚧 Early development (Phase 0, project setup). See the [roadmap](#roadmap).

## Highlights

- **Multi-city by design.** Cities (name, coordinates, timezone) are configuration, not code.
  The first target city is Toronto.
- **Two data sources merged.** 10+ years of historical observations plus an hourly, rate-limited
  recent-observations API, with overlap handling and timestamp deduplication.
- **Leakage-safe modelling.** Time-based splits only, and every model must beat a baseline
  (persistence / seasonal average).
- **Reproducible lineage.** Data + code + parameters → model → prediction is fully traceable.
- **Closed loop.** Drift and performance monitoring trigger retraining automatically.

## Architecture

```mermaid
flowchart LR
    subgraph P1["1 · Process Data"]
        direction TB
        H[(Historical dataset)] --> C[Collect & merge]
        A[(Hourly API)] --> C
        C --> PP[Preprocess] --> FE[Engineer features]
        FE --> FS[(Feature store<br/>offline + online)]
    end

    subgraph P2["2 · Develop Model"]
        direction TB
        T[Train & tune] --> E[Evaluate vs. baseline]
        E --> R[(Model registry)]
    end

    subgraph P3["3 · Deploy"]
        direction TB
        B[Batch inference] --> APP[Application]
        RT[Real-time API] --> APP
    end

    subgraph P4["4 · Monitor"]
        direction TB
        M[Drift · performance · health] --> AL[Alarm manager] --> S[Scheduler]
    end

    FS --> T
    R --> B
    R --> RT
    APP --> M
    S -. retrain .-> T
    E -. performance feedback .-> C
```

| Phase | What happens |
|---|---|
| **1. Process Data** | Collect historical and recent observations, preprocess, engineer features (lags, rolling stats, cyclical time encoding, dew point, wind u/v, pressure change), and store them in an offline + online feature store. |
| **2. Develop Model** | Train and tune with time-series cross-validation, evaluate against baselines, and register model artifacts with full lineage. |
| **3. Deploy** | Serve the registered model through scheduled batch inference and a real-time API, consumed by a web app. |
| **4. Monitor** | Track data drift, forecast accuracy against observed weather, and system health. Alerts and the scheduler close the retraining loop. |

## Tech stack

| Component | Tool |
|---|---|
| Environment & packaging | [uv](https://docs.astral.sh/uv/), `pyproject.toml`, `src/` layout |
| Data processing | pandas / Polars |
| Feature store | Feast, or Parquet (offline) + Redis/SQLite (online) |
| Training & tuning | scikit-learn, XGBoost / LightGBM, Optuna |
| Registry & lineage | MLflow, DVC, Git |
| Serving | FastAPI, Docker |
| Application | Streamlit |
| Monitoring | Evidently AI (optional: Prometheus / Grafana) |
| Scheduling | Prefect |
| Code quality | Ruff, pytest, pre-commit, GitHub Actions |

> Tools beyond Phase 0 are planned and may change as Python 3.14 compatibility is verified.

## Quickstart

**Prerequisites:** [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git.
uv installs the pinned Python version (3.14) automatically.

```bash
git clone https://github.com/ehsanap7/skycast.git
cd skycast

uv sync                       # create .venv and install the project + dev tools
uv run pre-commit install     # enable the git pre-commit hooks (once per clone)

uv run skycast                # → Hello from SkyCast v0.1.0!
```

### Build the datasets

The configured backend is `s3`, so SeaweedFS must be running and `.env` must hold its keys:

```bash
docker compose up -d seaweedfs
uv run --env-file .env skycast data build
```

This validates bronze and writes clean hourly Parquet to silver and model-ready Parquet to gold.
Dataset files are ignored by git. The command is safe to rerun.

Gold has two parts:

- `training.parquet` (offline features): full history from archive data, only days whose future
  targets are known.
- `latest.parquet` (online features): one row with the newest complete day's features, built
  from archive and recent data. Prediction uses this row, and every data build refreshes it.

### Update the data

The Docker scheduler normally runs updates. To run both update jobs now, up to the current time,
while the scheduler keeps running:

```bash
uv run --env-file .env skycast data refresh
```

This asks the scheduler to run the archive job, then the recent job, and waits for both. While it
waits it prints each run's state, every step's log lines, a link to the run in the Prefect UI, and
a status line that counts the seconds in place.
Runs still happen one at a time and the schedules do not change. It needs `PREFECT_API_URL` in
`.env` (see `.env.example`).

To run one update without the scheduler, stop it first:

```bash
docker compose stop skycast-scheduler
uv run --env-file .env skycast data update --source recent
uv run --env-file .env skycast data update --source archive
docker compose start skycast-scheduler
```

Scheduled runs execute one at a time. Do not run a manual update while the scheduler is active.

### Train the model

```bash
uv run --env-file .env skycast model train
```

Model version 1 predicts tomorrow's high temperature with a linear model. It trains on gold rows
before `test_start` in `config/model.yaml`, then prints its MAE on the test rows next to
persistence ("tomorrow = today"), the baseline it must beat.

Only a model that beats persistence is registered in the dataset store:

```
models/city=<slug>/<version>/model.joblib       # the trained model
models/city=<slug>/<version>/model_card.json    # scores, settings, gold hashes, git commit
models/city=<slug>/latest.json                  # the version prediction jobs use
```

A version is the UTC training time and is never overwritten. `latest.json` is updated last, so
readers always see a complete model.

### Make a forecast

The scheduler runs the `predict-weather` job daily at `predict_cron` (08:30 UTC by default, after
the morning data update has completed the previous local day). To run it now:

```bash
uv run --env-file .env skycast model predict
```

It loads the latest registered model and `gold/city=<slug>/latest.parquet`, predicts the target,
and saves one JSON file per target day:

```
predictions/city=<slug>/<target>/<target_date>.json
```

Each file holds the forecast, the model version, the feature date, and the exact feature values,
so every prediction can be traced back to its model and inputs. A rerun for the same day
replaces the earlier forecast.

### Real-time forecast API

```bash
uv sync --extra serving
uv run --env-file .env skycast serve
```

```bash
curl http://127.0.0.1:8000/forecast/toronto
```

`GET /forecast/{city}` predicts now from the latest registered model and the latest features of
a configured city. It returns the value, target, target date, feature date, and model version.
An unknown city answers 404; a missing model or features answers 503. `GET /health` checks
that the API is up, and interactive docs are at <http://127.0.0.1:8000/docs>.

In Docker Compose the API runs as the `skycast-api` service on port 8000
(`SKYCAST_API_PORT` changes it).

### Monitoring and retraining

```bash
uv run --env-file .env skycast model monitor
```

This pairs every stored forecast with the high that was later observed (from silver, with the
same daily rules as the features), takes the latest `window_days` with observations, and
computes the MAE. Settings live in `config/monitoring.yaml`:

| Setting | Meaning |
|---|---|
| `window_days` | How many recent target days are scored |
| `max_mae` | Alert when the MAE in °C is above this |
| `min_forecasts` | No alert with fewer scored forecasts than this |

The report is saved to `monitoring/city=<slug>/<target>/report.json`. The scheduler runs the
`monitor-weather` job daily at `monitor_cron` (09:00 UTC by default). On an alert it logs a
warning and retrains; the new model is registered only if it still beats persistence.

### Web app

```bash
uv sync --extra app
uv run skycast app
```

Open <http://127.0.0.1:8501>, pick a configured city, and the page shows the forecast from the
API with the day it is for, the weather date it is based on, and the model version. It only talks
to the API (`SKYCAST_API_URL`, default `http://127.0.0.1:8000`), so start `skycast serve` first.
If the forecast is for a past day, the page says the data is not up to date.

In Docker Compose the app runs as the `skycast-app` service on port 8501
(`SKYCAST_APP_PORT` changes it).

### Run with Docker

Only one scheduler should use the dataset store at a time.

```bash
docker compose up -d --build     # build and start in the background
docker compose ps                # check service health
docker compose logs -f           # follow logs
docker compose up -d --build     # rebuild after code changes
docker compose down              # stop, keeping data and run history
```

The Prefect UI is available at <http://127.0.0.1:4200>, the forecast API at
<http://127.0.0.1:8000>, and the web app at <http://127.0.0.1:8501>. `config/` is mounted read-only, so changes
to it affect the next run. Prefect history is stored in a Docker volume.

### Object storage

SeaweedFS is the active dataset store. It runs through the `storage` Compose profile and keeps its
files in the git-ignored `object-store/` folder. Keep `COMPOSE_PROFILES=storage` in `.env`.

To set up a new machine, or migrate a `data/` folder into an empty store:

```bash
cp .env.example .env             # then fill in both keys with: openssl rand -hex 24
docker compose stop skycast-scheduler
docker compose up -d seaweedfs
uv run --env-file .env skycast data migrate   # copy and verify every file
uv run --env-file .env skycast data build
docker compose up -d --build
```

The migration never deletes `data/` and never overwrites a different file in the store.

### Recovery

- **SeaweedFS is down:** run `docker compose up -d seaweedfs`. Jobs fail while it is down, and the
  next successful run continues from the saved checkpoint.
- **Roll back to local files:** stop the scheduler, set `storage.backend` to `local`, and start it
  again. `data/` is a backup from the switch, so updates made on `s3` stay only in object storage.
- **Keep the backup:** do not delete `data/` or `object-store/`. Together they hold the only copies
  of the raw data.

### Development commands

```bash
uv run pytest                       # run the test suite
uv run ruff check .                 # lint
uv run ruff format .                # format
uv run pre-commit run --all-files   # run every pre-commit hook
```

## Project structure

```
skycast/
├── src/skycast/            # application package
│   ├── __init__.py         # package version
│   └── cli.py              # `skycast` command-line entry point
├── tests/                  # pytest test suite
├── .pre-commit-config.yaml # git hooks (ruff, file hygiene, secret detection)
├── .python-version         # pinned Python version for uv
├── pyproject.toml          # metadata, dependencies, ruff & pytest config
└── uv.lock                 # locked dependency versions
```

## Roadmap

- [x] **Phase 0: Setup.** Project skeleton, tooling, CI, contributor guide
- [x] **Phase 1: Process Data.** Collection (historical + hourly API), preprocessing, feature engineering, feature store
- [ ] **Phase 2: Develop Model.** v1 done (linear model for tomorrow's high, persistence baseline, registry with model cards); next: 7-day targets, backtest, tuning, MLflow
- [x] **Phase 3: Deploy.** Batch + real-time inference (FastAPI), Streamlit app, Docker
- [ ] **Phase 4: Monitor.** v1 done (forecast accuracy, alert, scheduled retraining); next: data drift and system health
- [ ] *Optional:* cloud deployment

## Development workflow

All work follows **Issue → Branch → Commits → Pull Request → Review → Squash-merge**:

- Each task starts as a GitHub issue with a checklist and acceptance criteria.
- Branches are named `<type>/<issue#>-<short-name>` (e.g. `chore/1-project-setup`).
- Commits follow [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `chore:`, `docs:`, `refactor:`, `test:`, `ci:`).
- `main` is protected: changes land only through reviewed pull requests.
- Secrets live in a git-ignored `.env` file; never commit credentials.

## Data attribution

Weather data is provided by [Open-Meteo](https://open-meteo.com/) under the
[CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/). Historical data comes from the
ERA5 reanalysis. Generated using Copernicus Climate Change Service information 2022.

SkyCast modifies this data by validating and cleaning values, aggregating hours into local days,
and deriving forecasting features and targets. The MIT License below covers this project's code,
not the weather data.

- Zippenfenig, P. (2023). *Open-Meteo.com Weather API*. Zenodo.
  <https://doi.org/10.5281/ZENODO.7970649>
- Hersbach, H. et al. (2023). *ERA5 hourly data on single levels from 1940 to present*. Copernicus
  Climate Change Service (C3S) Climate Data Store. <https://doi.org/10.24381/cds.adbb2d47>

## License

Released under the [MIT License](LICENSE).
