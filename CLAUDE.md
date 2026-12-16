# CLAUDE.md

Guidance for anyone (human or AI agent) working in this repository. These rules are mandatory.

## Project overview

SkyCast is an end-to-end MLOps weather forecasting platform following the AWS Well-Architected
Machine Learning Lens lifecycle, built with local / open-source tools:

1. **Process Data**: collect (historical dataset + hourly API) → preprocess → engineer features
   → feature store (offline = full history, online = latest values).
2. **Develop Model**: train, tune, evaluate against a baseline → model registry.
3. **Deploy**: batch inference (scheduled) + real-time inference (FastAPI) → Streamlit app.
4. **Monitor**: data drift, performance vs. observed weather, system health → alerts → scheduler.

Feedback loops (monitor → retrain, evaluation → data processing) and full lineage
(data + code + params → model → prediction) are first-class requirements.

**Multi-city rule:** the first city is Toronto, but cities are configuration (name, lat/lon,
timezone). Never put a city name in package, module, class, or function names, or in logic.

## Repository structure

```
src/skycast/          # application package (src layout)
tests/                # pytest suite, mirrors src/skycast/
.github/workflows/    # CI
.claude/              # shared tool permissions and hooks
pyproject.toml        # metadata, dependencies, ruff + pytest config
uv.lock               # locked dependencies (always committed)
```

## Commands

```bash
uv sync                             # install project + dev tools into .venv
uv run pre-commit install           # once per clone
uv run skycast                      # run the CLI
uv run pytest                       # tests
uv run ruff check . && uv run ruff format .   # lint + format
uv run pre-commit run --all-files   # everything CI runs
```

## Workflow (mandatory)

`Issue → Branch → Commits → Pull Request → CI → Squash-merge → Delete branch`

- **Issue first.** Every task starts as a GitHub issue with a clear explanation, label,
  task checklist, and acceptance criteria.
- **Separate branch per issue:** `<type>/<issue#>-<short-kebab-name>`, created with
  `gh issue develop <#> --name <branch> --checkout`.
- **One task at a time.** Do not combine several tasks into one step, unless they are listed
  under [Approved task groups](#approved-task-groups).
- **Commits:** Conventional Commits (`feat:`, `fix:`, `chore:`, `docs:`, `refactor:`, `test:`,
  `ci:`, `build:`), small and logical, each leaving the repo in a working state.
  Subject line (+ optional body) only: **no trailers.**
- **PRs:** conventional-style title; description with Summary, Changes, How to test, and
  `Closes #<n>`. CI (`Lint & test`) must pass.
- **Merge:** squash-merge only, delete the branch, switch to `main`, pull, `git fetch --prune`.

Tool permissions (allowed, confirmed, and blocked actions) are defined in `.claude/settings.json`.

### Approved task groups

Task bundles that may run together without separate approvals. Anything not listed here needs
its own approval.

- _None yet._

## Code standards

- **Small, single-purpose functions.** If a function does two things, split it.
- **Type hints everywhere** (parameters and return values).
- **One-line docstring at the top of every function/class**, plain and human: what it does.
  No comments inside functions unless the logic is genuinely non-obvious.
- **Design patterns when they solve a real problem** (e.g. Strategy for interchangeable data
  sources, Factory for building them from config, Repository for storage). Never for show.
- **Logging, not `print`**, in library code (`logging.getLogger(__name__)`). `print` is only
  for CLI output.
- **Configuration over hard-coding:** cities, paths, URLs, and parameters come from config
  or environment variables.
- Ruff (lint + format) is the source of truth for style; line length 100.

## Error handling

- **Handle expected failures at boundaries**: network/API calls, file I/O, parsing, config
  loading. Catch specific exceptions there and retry, wrap, or log with context.
- **Raise domain exceptions** from a `SkyCastError` base class (e.g. `DataSourceError`,
  `ConfigError`), chaining the cause with `raise ... from err`.
- **Let unexpected errors propagate** to the entry point (CLI/API/scheduler), which logs them
  and exits or responds cleanly.
- **Never swallow errors** (no bare `except:`, no `except Exception: pass`).

## Testing & ML rules

- Every piece of new logic gets tests; external services (APIs) are mocked.
- **Time-based splits only** (no random splits) to avoid leakage.
- Every model must beat a baseline (persistence / seasonal average) to be registered.

## Dependencies & CI

- The project targets **Python 3.14**. Before adding a dependency, verify it supports 3.14;
  if not, report it and propose options. Never change the Python version silently.
- Add dependencies with `uv add` (runtime) or `uv add --dev` (tooling); commit `uv.lock`.
- Keep the ruff version in `.pre-commit-config.yaml` in sync with `uv.lock`.
- **GitHub Actions:** pin third-party actions to a full commit SHA with a version comment,
  and verify the tag/ref actually exists before using it.

## Security

- Secrets (API keys) live only in `.env` (git-ignored); keep `.env.example` up to date.
- Never commit secrets, data dumps, or model binaries (data/models will be tracked with DVC).

## Decision log

| Decision | Choice | Reason |
|---|---|---|
| Packaging / env | uv + `pyproject.toml` | Fast, single tool, lockfile |
| Build backend | `uv_build` | Zero-config for `src/` layout, same toolchain |
| Layout | `src/` | Tests run against the installed package |
| Version source | `importlib.metadata` | Single source of truth in `pyproject.toml` |
| CI | GitHub Actions, required check `Lint & test` | Nothing broken reaches `main` |
| Branch protection | Ruleset: PR required, squash-only, 0 approvals, no bypass | Solo repo that still follows its own rules |
| Data boundary | One package, `skycast.data`; models read only the gold contract | Storage and ingestion can change without touching model code |
| Data layers | Bronze CSV → silver Parquet → gold Parquet | Raw stays immutable and every later layer can be rebuilt |
| Historical source | Open-Meteo ERA5, hourly, UTC, wind speed in m/s | Consistent hourly history from 2010 |
| Current scope | One configured city (Toronto) | Start small while keeping cities as configuration |
| Prediction target | Daily high and low temperature for days 1 to 7 | Useful, explainable, and easy to compare with a baseline |
| Forecast origin | End of each city-local day, using only data available then | Prevents future data from leaking into features |
| Missing data | Report gaps in silver, fill only short gaps in gold, drop incomplete targets | Keeps data problems visible and labels real |
| Data library | pandas + PyArrow, subject to a Python 3.14 check | Standard ML tooling; about 150k rows per city is small |
| Ingestion jobs | Recent API every 4 hours, ERA5 archive daily | Fresh live inputs plus consistent training history |
| Raw API format | One immutable JSON file per fetch | A bad batch can be traced, removed, and rebuilt |
| Orchestration | Prefect in Docker Compose | Retries, schedules, run history, and automatic restarts |
| Prefect dependency | Optional `orchestration` extra, installed in the scheduler image | Keeps core and future serving installs small |
| Object storage | SeaweedFS through the S3 API, behind `DatasetStore` | Maintained and free; the MinIO community repository is archived |
| Active data store | `storage.backend: s3`; local `data/` kept as a migration backup | Jobs and models share one store, with a verified way to roll back |
| Model evaluation | Expanding rolling-origin backtest, scoring each year 2019 to 2024, with a 7-day purge before each scored year | Several yearly scores show both accuracy and stability without leakage |
| Final test | From 2025-01-01, used once before registering; split dates live in config | Tuning on test results would make the reported score too optimistic |
| Metrics | MAE (main) and RMSE for each target and horizon, plus overall mean MAE | MAE is in °C and easy to explain; RMSE shows large misses |
| Baselines | Persistence, and a day-of-year average fitted on training years with ±7-day smoothing | Persistence is strong for day 1, the seasonal average for day 7 |
| Registration rule | Overall mean MAE must beat the better baseline; per-horizon scores are reported | A clear pass/fail gate that does not block on a single far horizon |
| Model v1 (current) | Tomorrow's high (`temp_max_d1`), scikit-learn linear regression on all gold features | Finish a simple end-to-end ML process first; the rows above are the target for later versions |
| Model v1 evaluation | One time split from `test_start` in `config/model.yaml`, purge = days ahead; must beat persistence MAE | Easy to explain; the full backtest (#45) is parked |
| Model registry | Versioned folders in the dataset store (`models/city=<slug>/<UTC time>/`) with a JSON model card and a `latest.json` pointer | Lineage from gold and code to model without another service; MLflow can replace it later |
| Online features | `gold/city=<slug>/latest.parquet`: one row for the newest complete day, from archive and recent hours, written by every data build | Live prediction needs today's inputs; training gold stops days earlier and uses archive data only |
| Batch prediction | Daily Prefect job (`predict_cron`) writes `predictions/city=<slug>/<target>/<target_date>.json` with model version, feature date, and input values | Stored forecasts feed the app and monitoring, and each one is traceable |
| Real-time inference | FastAPI `GET /forecast/{city}` in an optional `serving` extra, run by `skycast serve` and the `skycast-api` Compose service | Small, typed, self-documenting API; predicts from the same latest model and features as the batch job |
| Web app | One Streamlit page in an optional `app` extra that reads forecasts only through the API; `skycast app` and the `skycast-app` Compose service | Fast to build in Python, and the API stays the single way to get forecasts |
| Monitoring v1 | Daily `monitor-weather` job: MAE of stored forecasts vs observed values over `window_days`, alert above `max_mae` (with `min_forecasts`), retrain on alert | Closes the monitor → retrain loop simply; drift and system health come later |

**Open decisions** (ask the maintainer, do not assume): Open-Meteo usage limits and key needs,
preprocessing design patterns (to be adopted from the maintainer's existing project).
