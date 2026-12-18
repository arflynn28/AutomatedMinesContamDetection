# Automated Mines Contam Detection

## Purpose

Minewatch monitors the environmental impact of Pennsylvania coal mines using free satellite data. The Sentinel-2 site monitor is running. Subsidence, thermal and methane monitoring are planned.

## Installation on the server

1. Clone the repository to `~/minewatch/repo`.
2. Change to the repository directory: `cd ~/minewatch/repo`
3. Create the environment with micromamba from `environment.yml`: `micromamba create -n geo -f environment.yml`
4. Activate the environment: `micromamba activate geo`
5. Install the package in editable mode: `pip install -e .`

## Commands

Both commands accept `--root`, which sets the data root. When the option is absent, the environment variable `MINEWATCH_ROOT` is used, and when that is also absent, `~/minewatch` is used.

### scripts/build_registry.py

Downloads the source layers and builds the site registry. Options:

1. `--root`: data root.
2. `--list`: only list the discovered layers.
3. `--only KEY [KEY ...]`: download only these keys and reuse saved files for the rest.
4. `--rebuild`: download nothing and rebuild the registry from saved layer files.

### scripts/s2_sites.py

Processes new Sentinel-2 scenes for the registered sites, writes the flags, a report and a run manifest. Options:

1. `--root`: data root.
2. `--start`: first day to process, as YYYY-MM-DD. The default is 5 days ago.
3. `--end`: last day to process, as YYYY-MM-DD. The default is today.
4. `--bbox W S E N`: bounding box of the search area. The default is the Pennsylvania box set in `minewatch/config.py`.
5. `--types TYPE [TYPE ...]`: site_type values to include. The default is all types.
6. `--max-cloud`: maximum scene cloud cover. The default is set in `minewatch/config.py`.
7. `--force`: reprocess days that are already done.
8. `--report-only`: write the report without processing scenes.

## Labelling

Labels come from aerial imagery checked in QGIS, the design is in `docs/superpowers/specs/2026-12-17-validation-set-design.md`, and labels and batches stay under `data/labels/` in the data root and are never committed.

### scripts/label_batch.py

Draws one blind labelling batch and writes `batch_<NNN>.gpkg` for QGIS and `batch_<NNN>.json` with the strata, groups, periods and seed, which stays on the server. Pairs drawn into an earlier batch are not drawn again, even before that batch is imported. Initials are read without case, so `af` and `AF` are the same labeller. Options:

1. `--root`: data root. The default is set by `MINEWATCH_ROOT`, and when that is absent, `~/minewatch`.
2. `--size`: number of site and flag type pairs in the batch. The default is 30.
3. `--seed`: random seed. The default is the current time.
4. `--labeller`: initials of the labeller. Repeat pairs are drawn from this labeller's earlier labels, and repeats need this option: without it no repeats are drawn.
5. `--review-for`: initials of a labeller. Pairs labelled by others and not yet labelled by these initials are drawn.
6. `--adjudicate`: draws pairs whose labels conflict, with a positive label against a negative one.
7. `--resnapshot`: rebuilds `data/labels/strata.json` and starts a new sample.

### scripts/label_import.py

Imports a returned batch GeoPackage into `labels.csv`. It lists every problem and writes nothing when any exists, and it skips empty values, so a partly labelled batch can be imported and the rest imported later. Options:

1. `path`: path to the returned batch GeoPackage. The batch record `batch_<NNN>.json` must sit beside it.
2. `--root`: data root. The default is set by `MINEWATCH_ROOT`, and when that is absent, `~/minewatch`.

### scripts/score_labels.py

Scores the Sentinel-2 flags against the labels and writes a score file and a text report to `outputs/validation/`. Options:

1. `--root`: data root. The default is set by `MINEWATCH_ROOT`, and when that is absent, `~/minewatch`.
2. `--test`: also scores the held-out test group. Every run with this option is logged in `data/labels/test_log.csv`.
3. `--seed`: bootstrap seed. The default is 0.

### Batch round trip

1. On the server, draw a batch with `python scripts/label_batch.py`.
2. In PowerShell on the Windows laptop, copy the batch to the laptop with `scp <user>@<server>:~/minewatch/data/labels/batches/batch_001.gpkg .`, replacing `<user>` and `<server>` with the login and host of the server.
3. Label the batch in QGIS and save the edits to the label columns only. Before copying the file back, remove the layer from the project or close QGIS: until then QGIS keeps the edits in a `-wal` file beside the GeoPackage, and a copy of the `.gpkg` alone can miss them.
4. In PowerShell, copy the returned file back to the server with `scp .\batch_001.gpkg <user>@<server>:~/minewatch/data/labels/batches/batch_001.gpkg`.
5. On the server, import the returned batch with `python scripts/label_import.py ~/minewatch/data/labels/batches/batch_001.gpkg`.
6. On the server, score the labels with `python scripts/score_labels.py`.

## Running tests

1. Run `python -m pytest` from the repository directory.
2. Tests that need geopandas, shapely or rasterio are skipped when those packages are missing. Run the full suite inside the geo environment.
3. No test uses the network.

## Data location

1. Data, outputs and logs are stored outside the repository, under the data root (`~/minewatch/data`, `~/minewatch/outputs` and `~/minewatch/logs` by default).
2. The data root is set with `--root` or the environment variable `MINEWATCH_ROOT`.
3. These files are never committed. The repository is public, and `.gitignore` excludes `data/`, `outputs/`, `logs/`, `*.parquet`, `*.gpkg` and `*.env`.

## Scheduled service

The `deploy` directory holds a systemd service, a timer and an example environment file.

1. Copy `deploy/minewatch-s2.service` and `deploy/minewatch-s2.timer` to `/etc/systemd/system/`.
2. Copy `deploy/minewatch.env.example` to `/etc/minewatch.env`, fill in the values of `HC_PING_URL` and `NTFY_TOPIC` and set the permissions with `chmod 600 /etc/minewatch.env`. The example file ships both values empty, and an empty value means the matching notification is skipped.
3. Run `systemctl daemon-reload`.
4. Check the unit files with `systemd-analyze verify /etc/systemd/system/minewatch-s2.service /etc/systemd/system/minewatch-s2.timer`.
5. The timer stays disabled until the validation set (project 2) is complete and a manual run of the service has been validated. After that, enable it with `systemctl enable --now minewatch-s2.timer`.
6. The service appends its output to `~/minewatch/logs/s2.log`. The timer starts the service daily at 03:00 America/New_York.

## Project documents

1. Design specifications are in `docs/superpowers/specs`.
2. Implementation plans are in `docs/superpowers/plans`.
