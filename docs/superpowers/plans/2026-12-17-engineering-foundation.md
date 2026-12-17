# Engineering Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move Minewatch from two copied scripts into a tested `minewatch` package in the repository, with run manifests, a healthchecks.io check-in and versioned unit files, without changing any result.

**Architecture:** Shared logic moves out of `build_registry.py` and `s2_sites.py` into focused modules under `minewatch/`; the two scripts become thin command-line wrappers with unchanged options. Pure numpy/pandas logic is tested anywhere; geospatial code is tested on the server.

**Tech Stack:** Python 3.12, numpy, pandas, geopandas, rasterio, odc-stac, pystac-client, planetary-computer, requests, pytest, setuptools.

**Spec:** `docs/superpowers/specs/2026-12-17-engineering-foundation-design.md`

**Current code (source of every port):** `/home/claude/minewatch/scripts/build_registry.py` and `/home/claude/minewatch/scripts/s2_sites.py` in the Claude workspace; the same files are at `~/minewatch/scripts/` on the server.

## Global Constraints

1. No change to thresholds, indices, flag rules or output schemas; every constant keeps its current value.
2. Command-line options stay exactly: `build_registry.py --root --list --only --rebuild`; `s2_sites.py --root --start --end --bbox --types --max-cloud --force --report-only`.
3. Root path: `--root`, else environment variable `MINEWATCH_ROOT`, else `~/minewatch`.
4. Nothing under `data/`, `outputs/`, `logs/`, no `*.parquet`, `*.gpkg`, `*.env` committed; the repository is public.
5. `HC_PING_URL` and `NTFY_TOPIC` come only from the environment; unset means skip.
6. Tests never use the network.
7. Geospatial tests start with `pytest.importorskip("geopandas")` (or `shapely`, `rasterio`).
8. Commit messages end with the session attribution lines.
9. Documentation follows the owner's style: numbered lists only, no bullets, no first person, no contractions.

## Review Focus

1. A run that finds no new scenes must finish normally, write a report with "Days processed: none", write a manifest and send the success ping (Task 7 test `test_run_with_no_scenes`).
2. An area whose sites have no AML columns (`feature_type`, `flow_gpm` absent) must still build flags (Task 3 test `test_flags_without_aml_columns`).
3. A day with fewer than 30 reference sites must produce no iron flags for that day and no error (Task 3 test `test_iron_skipped_when_reference_too_small`).
4. A healthchecks.io outage or timeout must never stop or fail a run (Task 6 test `test_ping_failure_is_swallowed`).
5. Missing git, or a repository with local edits, must still produce a manifest (`git_commit` "unknown", `git_dirty` true or null) (Task 6 test `test_manifest_without_git`).

---

### Task 1: Package skeleton, configuration, environment files

**Files:**
- Create: `pyproject.toml`, `environment.yml`, `.gitignore`, `minewatch/__init__.py`, `minewatch/config.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `minewatch.config` module holding every constant now at the top of both scripts, with identical names and values (`STAC_URL`, `COLLECTION`, `BANDS`, `VALID_SCL`, `PA_BBOX`, `CELL_DEG`, `RESOLUTION`, `LOAD_THREADS`, `MAX_CLOUD`, `POINT_BUFFER_M`, `MIN_POLY_AREA_M2`, `SMALL_POLY_BUFFER_M`, `IRON_RATIO`, `IRON_NDVI_MAX`, `FLAG_IRON_FRAC`, `REF_SOURCES`, `REF_QUANTILE`, `MIN_REF_SITES`, `MIN_VALID_PX_IRON`, `WATER_TYPES`, `SURFACE_TYPES`, `NEAR_WATER_M`, `FLAG_NDVI_DROP`, `MIN_VALID_FRAC_VEG`, `MIN_SITES_DAY_SHIFT`, `MIN_VALID_PX`, `SEASON_WINDOW_DAYS`, `MIN_BASELINE_OBS`, `DEP_DMO`, `PASDA_DEP`, `SOURCES`, `NAME_FIELDS`, `ID_FIELDS`, `EXTRA_FIELDS`, `HEADERS`, `TIMEOUT`, `CHUNK`).
- Produces: `resolve_root(arg: str | None) -> pathlib.Path`.
- Produces: `settings_dict() -> dict` returning every upper-case constant, sets and tuples converted to sorted lists.

- [ ] **Step 1: Write the failing tests** in `tests/test_config.py`

```python
def test_root_default(monkeypatch):
    monkeypatch.delenv("MINEWATCH_ROOT", raising=False)
    assert config.resolve_root(None) == Path.home() / "minewatch"

def test_root_env(monkeypatch):
    monkeypatch.setenv("MINEWATCH_ROOT", "/tmp/mw")
    assert config.resolve_root(None) == Path("/tmp/mw")

def test_root_arg_wins(monkeypatch):
    monkeypatch.setenv("MINEWATCH_ROOT", "/tmp/mw")
    assert config.resolve_root("/data/x") == Path("/data/x")

def test_values_unchanged():
    assert config.IRON_RATIO == 1.5 and config.IRON_NDVI_MAX == 0.4
    assert config.FLAG_IRON_FRAC == 0.05 and config.REF_QUANTILE == 0.99
    assert config.NEAR_WATER_M == 250 and config.FLAG_NDVI_DROP == 0.20
    assert config.CHUNK == 250 and config.LOAD_THREADS == 4

def test_settings_dict_is_json_serialisable():
    json.dumps(config.settings_dict())
```

- [ ] **Step 2: Run to verify failure:** `pytest tests/test_config.py -v` → FAIL, `ModuleNotFoundError: minewatch`.
- [ ] **Step 3: Implement** the package files. `pyproject.toml` uses setuptools, package `minewatch`, `requires-python = ">=3.12"`, no runtime dependencies listed (conda provides them). `environment.yml`: channel conda-forge, the packages of manual Part 4.2 plus `pytest`. `.gitignore`: `data/`, `outputs/`, `logs/`, `*.parquet`, `*.gpkg`, `*.env`, `__pycache__/`, `*.egg-info/`. Constants copied verbatim from both scripts.
- [ ] **Step 4: Run:** `pip install -e . && pytest tests/test_config.py -v` → 5 passed.
- [ ] **Step 5: Commit** `pyproject.toml environment.yml .gitignore minewatch tests/test_config.py`.

### Task 2: Index math and zonal statistics

**Files:**
- Create: `minewatch/indices.py`, `tests/test_indices.py`

**Interfaces:**
- Produces: `safe_ratio(a, b) -> np.ndarray`, `compute_indices(b02, b03, b04, b08, b11, scl) -> dict`, `zonal_sums(labels, idx, n_sites) -> dict[str, np.ndarray]`, `finalize(df: pd.DataFrame) -> pd.DataFrame`, ported unchanged from `s2_sites.py`, reading thresholds from `minewatch.config`.

- [ ] **Step 1: Write the failing tests** using the synthetic 20 × 30 scene already validated in this session: site a (5 × 5 iron patch, B04 0.12, B02 0.04, B08 0.13, SCL 5), site b (half SCL 9), site c (columns 28–29 SCL 0).

```python
def test_iron_patch_fully_iron():      assert f.loc[f.site_id=="a","iron_px_frac"].item() == 1.0
def test_half_cloud_valid_frac():      assert f.loc[f.site_id=="b","valid_frac"].item() == pytest.approx(0.5)
def test_nodata_excluded_from_scene(): assert f.loc[f.site_id=="c","n_scene"].item() == 15
def test_ndvi_formula():               # B08 0.35, B04 0.05 -> 0.75
    assert f.loc[f.site_id=="b","ndvi_mean"].item() == pytest.approx(0.75, abs=1e-6)
def test_zero_blue_masked():           # B02 0.004 -> iron NaN, pixel invalid
    assert not compute_indices(*one_pixel(b02=0.004))["valid"].any()
```

- [ ] **Step 2: Run:** `pytest tests/test_indices.py -v` → FAIL, import error.
- [ ] **Step 3: Implement** by moving the four functions; no logic change.
- [ ] **Step 4: Run:** `pytest tests/test_indices.py -v` → 5 passed.
- [ ] **Step 5: Commit.**

### Task 3: Flags and report

**Files:**
- Create: `minewatch/flags.py`, `minewatch/report.py`, `tests/test_flags.py`, `tests/test_report.py`

**Interfaces:**
- Consumes: `minewatch.config`.
- Produces: `seasonal_baselines(obs, hist) -> pd.DataFrame` (columns `site_id, date, ndvi_base, n_base`), `build_flags(new_obs, hist, sites_meta) -> pd.DataFrame` (columns `site_id, name, site_type, feature_type, problem, flow_gpm, near_water, lon, lat, date, flag, value, baseline`), `describe(r) -> str` in `flags.py`; `write_report(report_dir, days_done, new_obs, flags) -> tuple[str, Path]`, `notify(text) -> None` in `report.py`. `sites_meta` columns: `site_id, source, name, site_type, status` and, when present, `feature_type, problem, flow_gpm, near_water, lon, lat`.

- [ ] **Step 1: Write the failing tests** (cases already verified in this session):

```python
def test_iron_above_reference_flagged():        # 60 reference sites ~N(1.0,0.08); p1 ratio 2.6, frac 0.14 -> flagged
def test_iron_vegetated_not_flagged():          # ratio 2.2, iron_px_frac 0.0 -> not flagged
def test_iron_categories():                     # Entry Point + flow 40 -> iron_water; Refuse Pile -> iron_bare_surface; Structure -> iron_other
def test_near_water_entry_is_water():           # Entry Point, near_water True -> iron_water
def test_near_water_spoil_stays_surface():      # Spoil Area, near_water True -> iron_bare_surface
def test_iron_skipped_when_reference_too_small(): # 29 reference sites -> no iron flags, no error
def test_flags_without_aml_columns():           # sites_meta lacks feature_type/flow_gpm -> returns DataFrame with the 13 columns
def test_vegetation_day_shift_removed():        # 50 sites, all drop 0.25; s0 drops 0.50 -> only s0 flagged, baseline 0.55
def test_vegetation_needs_clear_site():         # s0 valid_frac 0.7 -> not flagged
def test_seasonal_window_excludes_recent():     # obs 2026-05-01 (<60 days before 2026-06-10) not in baseline; 6 June obs -> n_base 6, ndvi_base 0.8
def test_report_persistent_section():           # one site flagged on 2 dates -> "Persistent (flagged on >= 2 dates): 1" and coordinates in line
def test_report_no_days():                      # days_done [] -> text contains "Days processed: none" and "Flags: 0"
def test_notify_skipped_without_topic(monkeypatch): # NTFY_TOPIC unset -> requests.post never called
```

- [ ] **Step 2: Run:** `pytest tests/test_flags.py tests/test_report.py -v` → FAIL, import error.
- [ ] **Step 3: Implement** by moving `seasonal_baselines`, `build_flags`, `describe` and `write_report`, `notify`; `near_water` stays a column supplied in `sites_meta`.
- [ ] **Step 4: Run:** same command → 13 passed.
- [ ] **Step 5: Commit.**

### Task 4: Geometry helpers

**Files:**
- Create: `minewatch/geo.py`, `tests/test_geo.py`

**Interfaces:**
- Produces: `utm_epsg(lon, lat) -> int`, `make_cells(bbox, step=CELL_DEG) -> list[Polygon]`, `prepare_sites(sites, epsg) -> GeoDataFrame`, `transform_from_coords(ds) -> Affine`, `rasterize_groups(sites_utm, shape, transform) -> list[tuple[np.ndarray, np.ndarray]]`, `near_water_flags(sites) -> pd.Series`, ported unchanged.

- [ ] **Step 1: Write the failing tests:**

```python
def test_utm_zone():                 assert utm_epsg(-79.0, 40.4) == 32617 and utm_epsg(-77.9, 40.4) == 32618
def test_cells_cover_bbox():         # shapely; bbox (-79.1,40.2,-78.6,40.6) -> 4 cells, union bounds equal bbox
def test_point_buffered_30m():       # geopandas; point -> area within 1% of pi*30^2
def test_small_polygon_buffered():   # 10 x 10 m square -> buffered, area > 400
def test_near_water_within_250m():   # entry 150 m from discharge -> True; 400 m -> False; aml_sites boundary -> False
```

- [ ] **Step 2: Run on server:** `pytest tests/test_geo.py -v` → FAIL, import error. (In the Claude workspace geospatial tests skip.)
- [ ] **Step 3: Implement** by moving the six functions.
- [ ] **Step 4: Run on server:** → 5 passed.
- [ ] **Step 5: Commit.**

### Task 5: Registry download and mapping, `scripts/build_registry.py`

**Files:**
- Create: `minewatch/arcgis.py`, `minewatch/registry.py`, `scripts/build_registry.py`, `tests/test_registry.py`

**Interfaces:**
- Produces: `arcgis.get_json(url, params=None, retries=4, post=False) -> dict`, `find_service(folder, match) -> str | None`, `find_layer(service_url, match) -> tuple[str | None, str | None]`, `download_layer(layer_url) -> GeoDataFrame`; `registry.resolve(src)`, `registry.to_sites(gdf, src, layer_name) -> GeoDataFrame`, `registry.build(root: Path, list_only=False, only=None) -> dict` (returns the manifest summary: features per key).
- Produces: `scripts/build_registry.py` with the same options and output as today.

- [ ] **Step 1: Write the failing tests:**

```python
def test_queries_use_post(monkeypatch):     # fake requests.post records calls; download_layer posts objectIds in batches of 250 for 600 ids -> 3 calls
def test_ids_request_posted(monkeypatch):   # returnIdsOnly call goes through post
def test_to_sites_maps_aml_fields():        # geopandas; columns sf_name, sf_type, sf_probl_1, sf_prior_1, flow_gpm "12" -> name, feature_type, problem, priority, flow_gpm 12.0
def test_to_sites_site_id_from_objectid():  # OBJECTID 7 in key aml_points -> "aml_points-7"
def test_cli_options():                      # parser accepts --root --list --only a b --rebuild
```

- [ ] **Step 2: Run:** `pytest tests/test_registry.py -v` → FAIL.
- [ ] **Step 3: Implement** by moving code; `--rebuild` sets `only=[]`; the script calls `registry.build` then `runlog` (Task 6) once that exists.
- [ ] **Step 4: Run** → 5 passed (geopandas tests on server).
- [ ] **Step 5: Commit.**

### Task 6: Run manifest and check-in

**Files:**
- Create: `minewatch/runlog.py`, `tests/test_runlog.py`

**Interfaces:**
- Consumes: `config.settings_dict()`.
- Produces: `class Run` used as a context manager: `Run(script: str, args: dict, root: Path, repo_dir: Path)`; attributes `summary: dict` filled by the caller; on enter pings `<HC_PING_URL>/start`; on clean exit writes the manifest and pings `<HC_PING_URL>`; on exception writes the manifest with `status "failed"`, pings `<HC_PING_URL>/fail` with the last 50 lines of the traceback and log, then re-raises.
- Produces: manifest at `root/outputs/runs/<script>_<YYYYmmddTHHMMSSZ>.json` with keys `script, args, start_utc, end_utc, status, git_commit, git_dirty, python, packages, settings, summary`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_manifest_written(tmp_path):            # keys exactly as listed; status "ok"; settings["IRON_RATIO"] == 1.5
def test_manifest_on_failure(tmp_path):         # body raises ValueError -> status "failed", exception re-raised
def test_pings_sequence(monkeypatch, tmp_path): # HC_PING_URL set -> calls to /start then base URL
def test_fail_ping(monkeypatch, tmp_path):      # failure -> /fail called with body containing "ValueError"
def test_no_ping_without_url(monkeypatch, tmp_path): # unset -> requests never called
def test_ping_failure_is_swallowed(monkeypatch, tmp_path): # requests raises ConnectionError -> run completes, status "ok"
def test_manifest_without_git(tmp_path):        # repo_dir not a git repo -> git_commit "unknown", git_dirty None
```

- [ ] **Step 2: Run:** `pytest tests/test_runlog.py -v` → FAIL.
- [ ] **Step 3: Implement** with `subprocess.run(["git","-C",repo_dir,"rev-parse","HEAD"])` and `git status --porcelain`, `importlib.metadata.version` for packages (missing package → `null`), `requests` with a 10 s timeout for pings.
- [ ] **Step 4: Run** → 7 passed.
- [ ] **Step 5: Commit**, then wrap `scripts/build_registry.py` in `Run` and commit again.

### Task 7: Sentinel-2 processing and `scripts/s2_sites.py`

**Files:**
- Create: `minewatch/s2.py`, `scripts/s2_sites.py`, `tests/test_s2.py`

**Interfaces:**
- Consumes: Tasks 1–4 and 6.
- Produces: `s2.search_items(bbox, start, end, max_cloud) -> list`, `baseline_offset(items) -> int`, `load_cell(items, cell, epsg)`, `process_day(day, items, sites, cells, sindex) -> pd.DataFrame`, `load_history(obs_dir) -> pd.DataFrame`, `run(args) -> dict` (summary: days, scenes, obs rows, flag counts by type).
- Produces: `scripts/s2_sites.py`, unchanged options, wrapping `s2.run` in `runlog.Run`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_offset_new_baseline():   # items with s2:processing_baseline "05.11" -> -1000
def test_offset_old_baseline():   # "03.01" -> 0
def test_offset_missing():        # no property -> -1000
def test_cli_options():           # parser accepts every option in Global Constraints 2
def test_run_with_no_scenes(monkeypatch, tmp_path): # search_items patched to [] ; registry fixture of 3 point sites -> report "Days processed: none", manifest status "ok"
```

- [ ] **Step 2: Run:** `pytest tests/test_s2.py -v` → FAIL.
- [ ] **Step 3: Implement** by moving `search_items`, `baseline_offset`, `load_cell`, `process_day`, `load_history` and the body of `main` into `s2.run`; memory settings (`GDAL_CACHEMAX`, `gc.collect`, `flush=True`) kept.
- [ ] **Step 4: Run** → 5 passed.
- [ ] **Step 5: Commit.**

### Task 8: Unit files and README

**Files:**
- Create: `deploy/minewatch-s2.service`, `deploy/minewatch-s2.timer`, `deploy/minewatch.env.example`
- Modify: `README.md`

- [ ] **Step 1: Write** the service per spec 7.8: `User=arflynn28`, `WorkingDirectory=/home/arflynn28/minewatch/repo`, `EnvironmentFile=/etc/minewatch.env`, `Environment=MALLOC_ARENA_MAX=2`, `ConditionACPower=true`, `ExecStart=/home/arflynn28/micromamba/envs/geo/bin/python -u scripts/s2_sites.py`, output appended to `/home/arflynn28/minewatch/logs/s2.log`. Timer: `OnCalendar=*-*-* 03:00:00 America/New_York`, `Persistent=true`. Example env: `HC_PING_URL=https://hc-ping.com/REPLACE` and `NTFY_TOPIC=REPLACE`.
- [ ] **Step 2: Verify on server:** `systemd-analyze verify deploy/minewatch-s2.service deploy/minewatch-s2.timer` → no errors.
- [ ] **Step 3: Write** README: purpose, install (clone, `pip install -e .`), the two commands, test command, data-not-in-repo note, owner style rules.
- [ ] **Step 4: Commit.**

### Task 9: Server migration and regression check (owner runs, Claude verifies)

- [ ] **Step 1: Save reference outputs with the old script:**

```
cd ~/minewatch/scripts && micromamba activate geo
cp ../data/registry/sites.parquet ../data/registry/sites_reference.parquet
python s2_sites.py --bbox -79.1 40.2 -78.6 40.6 --report-only
ls -t ../outputs/s2/reports/s2_flags_*.csv | head -1
```

- [ ] **Step 2: Install the repository:** `git clone https://github.com/arflynn28/AutomatedMinesContamDetection ~/minewatch/repo && cd ~/minewatch/repo && git checkout foundation && pip install -e .`
- [ ] **Step 3: Run tests:** `pytest -v` → all passed, 0 skipped.
- [ ] **Step 4: Registry regression:** `python scripts/build_registry.py --rebuild`, then compare with `pandas.testing.assert_frame_equal` against `sites_reference.parquet` (geometry compared as WKB) → no assertion error.
- [ ] **Step 5: Flag regression:** `python scripts/s2_sites.py --bbox -79.1 40.2 -78.6 40.6 --report-only`; compare newest flags CSV with the reference after sorting by `site_id, date, flag` → identical.
- [ ] **Step 6: Memory check:** process one new statewide day with `MALLOC_ARENA_MAX=2 python -u scripts/s2_sites.py --start <day> --end <day>`; peak `RES` in `top` at or below about 2 GB.
- [ ] **Step 7: Lock file:** owner pastes `micromamba env export -n geo`; commit as `environment.lock.yml`.
- [ ] **Step 8: Retire** `~/minewatch/scripts` by renaming it `~/minewatch/scripts_old`.

### Task 10: Manual update

- [ ] **Step 1:** In the Build and Operations Manual, update Parts 4.2, 4.3, 4.4, 5.3, 7.6, 8.2, 8.3, the roadmap and the troubleshooting table to the repository workflow and the 2026-12-17 order (foundation, validation set, subsidence, then timer and the other modules).
- [ ] **Step 2:** Merge `foundation` into the default branch after Task 9 passes.
