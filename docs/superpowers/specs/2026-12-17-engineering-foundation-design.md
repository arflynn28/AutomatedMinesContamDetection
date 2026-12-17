# Engineering foundation: design

Date: 2026-12-17
Status: draft for approval

## 1. Intent

Minewatch currently lives as two standalone scripts (`build_registry.py`, `s2_sites.py`) that are copied to the server with `scp`. Copying caused most operating errors so far, nothing tests the flag logic, results carry no record of the code or settings that produced them, and a run that never starts (server off, battery empty) goes unnoticed.

This project gives Minewatch a reproducible base before the validation set (project 2) and the subsidence pilot (project 3) are built on it. Science, thresholds and outputs do not change.

## 2. Goals

1. Code in the GitHub repository `arflynn28/AutomatedMinesContamDetection`, deployed to the server with `git pull`.
2. A Python package `minewatch` holding all shared logic, with thin command scripts.
3. Automated tests for the index math, zonal statistics, flag rules and registry mapping.
4. A pinned environment that can be rebuilt on a new machine.
5. A run manifest written by every run.
6. An external check-in (healthchecks.io) that alerts when a scheduled run fails or does not happen.
7. systemd unit files kept in the repository.
8. The Build and Operations Manual updated to match.

## 3. Non-goals

1. No change to thresholds, indices, flag rules or output schemas.
2. No new monitoring modules.
3. Enabling the daily timer. The unit files are written and documented; switching the timer on waits for the validation set (project 2), as set by the considerations of 2026-12-17.
4. No website, licence choice or public release work.

## 4. Anti-goals (failure even if the code runs)

1. Any change in results: the refactored code must reproduce the existing `sites.parquet` and flag lists exactly.
2. Any secret (ping URL, ntfy topic, credentials) or any output naming flagged sites committed to the public repository.
3. A scheduled run that fails or does not start without an alert.

## 5. Constraints

1. Server: Lenovo Legion 5, Ubuntu Server 26.04.1, 7.3 GB RAM, Python 3.12 in the micromamba environment `geo`, user `arflynn28`, home `/home/arflynn28`.
2. The repository is public.
3. The server pulls over HTTPS with no credentials; it never pushes.
4. Claude's workspace has numpy and pandas but no geopandas, rasterio or odc-stac. Tests that need those libraries run only on the server.
5. Existing data must keep working: `~/minewatch/data/registry`, `data/state/s2_days_done.json`, `data/labels/labels.csv`, `outputs/s2/obs`, `outputs/s2/reports`, `logs`.
6. Documentation follows the owner's style rules: numbered lists only, no bullets, no first person, no contractions.

## 6. Approaches considered

### 6.1 Code layout

1. A1, package: shared logic in `minewatch/`, one short command script per job, tests against the package. Benefit: Modules 2 and 4 reuse zonal statistics, flags and input/output without copying. Drawback: one-time reorganisation of 882 lines.
2. A2, scripts unchanged: commit both scripts, add tests that import them. Benefit: least work now. Drawback: each new module copies code from `s2_sites.py`.

Chosen by the owner: A1.

### 6.2 Failure alerts

1. B1, external check-in: each run pings healthchecks.io at start and end; the service alerts when no success ping arrives on schedule. Benefit: detects a server that is off or out of battery, the failure seen on 2026-12-09. Drawback: needs a free account and a stored ping URL.
2. B2, ntfy on failure: systemd sends an ntfy message when the service exits with an error. Benefit: no account. Drawback: a server that is off sends nothing.

Chosen by the owner: B1. The existing ntfy report (manual Part 8.3) stays as the daily content message.

## 7. Decisions

### 7.1 Repository layout

```
AutomatedMinesContamDetection/
  README.md
  pyproject.toml            package metadata; installs `minewatch` in editable mode
  environment.yml           top-level conda-forge dependencies
  environment.lock.yml      exact versions exported from the server
  .gitignore                data/, outputs/, logs/, *.parquet, *.gpkg, *.env
  minewatch/
    __init__.py
    config.py               all settings and thresholds now at the top of the scripts; root path
    arcgis.py               ArcGIS REST lookup and download (from build_registry.py)
    registry.py             SOURCES, field mapping, to_sites, build
    indices.py              safe_ratio, compute_indices, zonal_sums, finalize (numpy and pandas only)
    geo.py                  utm_epsg, make_cells, prepare_sites, rasterize_groups, transform_from_coords, near_water_flags
    s2.py                   STAC search, baseline offset, cell loading, process_day
    flags.py                seasonal_baselines, build_flags, describe
    report.py               write_report, ntfy notify
    runlog.py               run manifest and healthchecks.io pings
  scripts/
    build_registry.py       same command-line options as today
    s2_sites.py             same command-line options as today
  tests/
    test_indices.py
    test_flags.py
    test_registry.py
    test_runlog.py
  deploy/
    minewatch-s2.service
    minewatch-s2.timer
    minewatch.env.example
  docs/
    superpowers/specs/      design documents
```

### 7.2 Server layout

1. Repository clone: `~/minewatch/repo`.
2. Data and outputs stay where they are (`~/minewatch/data`, `~/minewatch/outputs`, `~/minewatch/logs`). The root defaults to `~/minewatch` and can be overridden with `--root` or the environment variable `MINEWATCH_ROOT`.
3. Install: `pip install -e ~/minewatch/repo` inside `geo`.
4. Update: `git -C ~/minewatch/repo pull`.
5. The old `~/minewatch/scripts` folder is retired after the regression check passes.

### 7.3 Command scripts

Both scripts keep every current option (`--root`, `--list`, `--only`, `--rebuild`, `--start`, `--end`, `--bbox`, `--types`, `--max-cloud`, `--force`, `--report-only`), so commands in the manual change only in their path.

### 7.4 Tests

1. Framework: pytest.
2. Pure tests (numpy and pandas only) run anywhere: index formulas, zonal sums, finalize, iron reference flag, water/surface/other classification, vegetation same-day shift, seasonal baseline windows, report text, manifest contents.
3. Geospatial tests use `pytest.importorskip("geopandas")` and run on the server: registry field mapping, near-water proximity, site buffering.
4. Fixtures are small synthetic arrays and tables; no network access in tests.

### 7.5 Environment pinning

1. `environment.yml` lists top-level packages from manual Part 4.2 plus `pytest`.
2. `environment.lock.yml` is produced on the server with `micromamba env export -n geo > environment.lock.yml`. The server cannot push, so the owner pastes the file into the conversation and Claude commits it.

### 7.6 Run manifest

Each run of either script writes `outputs/runs/<script>_<UTC timestamp>.json` with:

1. Script name, command-line arguments, start and end time (UTC), exit status.
2. Git commit of `~/minewatch/repo` and whether the working tree had local changes.
3. Python version and versions of numpy, pandas, geopandas, rasterio, odc-stac, pystac-client.
4. Every setting from `config.py`.
5. For `s2_sites.py`: dates processed, scenes found, observation rows written, flag counts by type.
6. For `build_registry.py`: feature counts per layer.

### 7.7 Check-in

1. The ping URL is read from the environment variable `HC_PING_URL`; when unset, pinging is skipped. Only the systemd service loads this variable, so manual runs never report to the check (builder call).
2. Pings: `<url>/start` at start, `<url>` on success, `<url>/fail` on error with the last 50 log lines as the body.
3. Ping failures are logged and never stop a run.
4. The check is created by the owner at healthchecks.io with a daily period and a grace time of 2 hours, notifying the owner's phone.
5. Secrets live in `/etc/minewatch.env` on the server (`HC_PING_URL`, `NTFY_TOPIC`), loaded by the service with `EnvironmentFile=`; only `deploy/minewatch.env.example` with placeholder values is committed.

### 7.8 Unit files

`deploy/minewatch-s2.service` and `deploy/minewatch-s2.timer` match manual Part 8.2, with these changes: working directory `~/minewatch/repo`, `EnvironmentFile=/etc/minewatch.env`, `Environment=MALLOC_ARENA_MAX=2`, `ConditionACPower=true`, and `OnCalendar=*-*-* 03:00:00 America/New_York`. Installing them is documented; enabling the timer is not part of this project.

### 7.9 Regression check (acceptance)

Before switching, the old script produces the reference outputs: `~/minewatch/scripts/s2_sites.py --bbox -79.1 40.2 -78.6 40.6 --report-only`, keeping its flags CSV, and a copy of the current `sites.parquet` (builder call).

On the server, with the new code:

1. `scripts/build_registry.py --rebuild` produces a `sites.parquet` identical in rows and values to the current one.
2. `scripts/s2_sites.py --bbox -79.1 40.2 -78.6 40.6 --report-only` produces a flags CSV identical, after sorting rows, to the reference CSV.
3. One new statewide day processed with the new code completes within the memory seen on 2026-12-09 (about 1.8 GB).
4. `pytest` passes on the server with no skipped geospatial tests.

### 7.10 Manual update

Parts 4.2, 4.3, 4.4, 5.3, 7.6, 8.2, 8.3, the roadmap and the troubleshooting table are updated to the repository workflow, and the roadmap order is changed to the order of 2026-12-17: foundation, validation set, subsidence, then timer and the other modules.

## 8. Calls made during the design check

1. Manual runs do not ping the check (7.7).
2. Reference outputs from the old script are saved before switching (7.9).
3. The packaging backend is setuptools via `pyproject.toml`.
4. The healthchecks.io notification channel (phone app, email or ntfy) is the owner's setting in that service, outside the code.

## 9. Left to the builder

1. Exact function boundaries inside each module, as long as the public names in 7.1 exist.
2. Test case details beyond the cases named in 7.4.
3. Wording of log lines.
