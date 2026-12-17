# Automated Mines Contam Detection

## Purpose

Minewatch monitors the environmental impact of Pennsylvania coal mines using free satellite data. The Sentinel-2 site monitor is running. Subsidence, thermal and methane monitoring are planned.

## Installation on the server

1. Clone the repository to `~/minewatch/repo`.
2. Change to the repository directory: `cd ~/minewatch/repo`
3. Check out the `foundation` branch until it is merged: `git checkout foundation`
4. Create the environment with micromamba from `environment.yml`: `micromamba create -n geo -f environment.yml`
5. Activate the environment: `micromamba activate geo`
6. Install the package in editable mode: `pip install -e .`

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
