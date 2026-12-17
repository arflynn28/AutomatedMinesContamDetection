# Validation Set Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tools to draw blind labelling batches for QGIS, import the labels, and score the Sentinel-2 flags against them with a geographic hold-out.

**Architecture:** One new module `minewatch/validation.py` (split, strata, periods, batches, label table, scoring math) and three thin scripts wrapped in `runlog.Run`. Two small refactors expose existing logic without changing results: `flags.iron_category` and `s2.site_metadata`.

**Tech Stack:** Python 3.12, pandas, numpy, geopandas, shapely, pyogrio/fiona (GeoPackage), pytest.

**Spec:** `docs/superpowers/specs/2026-12-17-validation-set-design.md` (approved 2026-12-17). Read it before any task; section numbers below refer to it.

## Global Constraints

1. No change to existing thresholds, flag results or output schemas; `tests/` from the foundation must stay green, and the server regression (flags identical) is re-run in Task 9.
2. Nothing under `data/`, `outputs/` or `logs/` is committed; the repository is public.
3. All paths come from `config.resolve_root(--root)`: labels in `<root>/data/labels/`, batches in `<root>/data/labels/batches/`, scores in `<root>/outputs/validation/`.
4. Flag types, exact strings: `iron_water`, `iron_bare_surface`, `iron_other`, `vegetation_loss`.
5. Label values, exact strings: `positive`, `negative`, `unclear`, `n/a`; empty means not yet labelled.
6. Strata, exact strings: `flagged`, `agency`, `random`; overlap priority in that order.
7. Groups, exact strings: `train`, `tune`, `test`, `gap`.
8. `labels.csv` columns, in this order: `site_id`, `flag_type`, `label`, `source`, `date_checked`, `labeller`, `batch`, `period_start`, `period_end`, `note`. `source` is `imagery` or `adjudicated`.
9. New constants (spec 7.9) go in `minewatch/config.py` with these names and values: `SPLIT_SEED = 20261217`, `SPLIT_BLOCK_M = 10000`, `SPLIT_GAP_M = 1000`, `SPLIT_SHARES = (60, 20, 20)`, `LABEL_BATCH_SIZE = 30`, `LABEL_TARGET = 50`, `PERSIST_DAYS = 30`, `BOOTSTRAP_N = 1000`, `LABEL_PERIOD_DAYS = 365`, `IRON_IMAGERY_LOOKBACK_DAYS = 365`, `REPEAT_SHARE = 0.10`, `REPEAT_MIN_DAYS = 14`, `DISTANCE_REPORT_M = 10000`, `FLAG_TYPES = ("iron_water", "iron_bare_surface", "iron_other", "vegetation_loss")`.
10. Geospatial imports stay inside functions; tests needing geopandas use `pytest.importorskip`.
11. Documentation and messages follow the owner's style: numbered lists only, no first person, no contractions.
12. The batch GeoPackage never contains stratum, group, flag status, flag dates, index values or `flow_gpm` (spec 7.5 item 4).

## Review Focus

1. Fresh server state: no `labels.csv`, no `strata.json`, no batches. Every script must run and say what is missing instead of failing; `label_batch.py` creates the snapshot. Test in Tasks 4 and 6.
2. A stratum with population 0 or with 0 labelled pairs: weights and recall must not divide by zero; the result is reported as "insufficient data". Test in Task 7.
3. A returned GeoPackage edited beyond the label columns in QGIS (row deleted, row added, geometry moved, `site_id` changed): import rejects added or changed ids, accepts deleted rows as unlabelled. Test in Task 6.
4. A registry rebuild that renumbers or drops `site_id` values: labels whose stored point moved more than 50 m or vanished are reported and excluded. Test in Task 6 (import) and Task 7 (scoring).
5. History with no flags for a type (for example `iron_other` empty): strata empty for that type, batch draws continue with the other types, scoring reports the type as having no data. Test in Tasks 3 and 7.

---

### Task 1: Constants and geographic split

**Files:**
- Modify: `minewatch/config.py`
- Create: `minewatch/validation.py`
- Test: `tests/test_validation.py`

**Interfaces:**
- Produces: `validation.block_and_group(x: float, y: float) -> tuple[str, str]` (block id, group) for EPSG:5070 metres; `validation.assign_split(sites: GeoDataFrame) -> DataFrame` with columns `site_id`, `block`, `group` (representative point projected to 5070).

- [ ] **Step 1: Write failing tests** `test_split_is_deterministic` (same input, same output twice), `test_gap_edges` (point at 999 m from an edge is `gap`, at 1,001 m is not; check all four edges), `test_shares_near_target` (10,000 synthetic block centres: train share within 0.58 to 0.62, tune 0.18 to 0.22), `test_constants_present` (every Global Constraints item 9 name and value), `test_existing_constants_unchanged` (re-run of the foundation's `test_values_unchanged` still passes; no edit to it).
- [ ] **Step 2: Run** `python -m pytest tests/test_validation.py -q`; expected: failures for missing names.
- [ ] **Step 3: Implement** the constants and `block_and_group` per spec 7.2 (sha256 of `f"{SPLIT_SEED}:{bx}:{by}"`, first 8 hex digits, modulo 100, cumulative `SPLIT_SHARES`); `assign_split` with a lazy geopandas import.
- [ ] **Step 4: Run** the full suite; expected: all pass (geospatial tests skip in a workspace without geopandas).
- [ ] **Step 5: Commit** `Add split constants and geographic block assignment`.

### Task 2: Expose iron category and site metadata without changing results

**Files:**
- Modify: `minewatch/flags.py`, `minewatch/s2.py`
- Test: `tests/test_flags.py`, `tests/test_s2.py`

**Interfaces:**
- Produces: `flags.iron_category(feature_type, flow_gpm, near_water) -> pd.Series` (vectorised; values `iron_water`, `iron_bare_surface`, `iron_other`), used inside `build_flags` in place of the inline `np.select`; `s2.site_metadata(sites: GeoDataFrame) -> DataFrame` returning exactly the `sites_meta` frame `s2.run` builds today, used by `s2.run`.

- [ ] **Step 1: Write failing tests** `test_iron_category_matches_build_flags` (for every row of the existing iron category fixtures, `iron_category` equals the flag `build_flags` assigns) and `test_site_metadata_columns` (geospatial; columns and order equal the list in `s2.run`).
- [ ] **Step 2: Run** them; expected: fail on missing names.
- [ ] **Step 3: Implement** both by moving code, not rewriting it; `build_flags` and `s2.run` call the new functions.
- [ ] **Step 4: Run** the full suite; expected: all foundation tests pass unchanged.
- [ ] **Step 5: Commit** `Expose iron_category and site_metadata for reuse`.

### Task 3: Flag recomputation, strata snapshot and label periods

**Files:**
- Modify: `minewatch/validation.py`
- Test: `tests/test_validation.py`

**Interfaces:**
- Consumes: `flags.build_flags`, `flags.iron_category`, `s2.site_metadata`, `s2.load_history`.
- Produces:
  1. `recompute_flags(hist: DataFrame, sites_meta: DataFrame) -> DataFrame` (same frame `s2_sites.py --report-only` builds).
  2. `applicable_types(sites_meta: DataFrame) -> DataFrame` with `site_id`, `flag_type` (1 or 2 rows per site, spec 7.3).
  3. `eligible_pairs(applicable, split, hist) -> DataFrame` (not `gap`, at least one observation with `n_valid >= MIN_VALID_PX`).
  4. `build_snapshot(pairs, flags, sites_meta) -> dict` with keys `snapshot_id` (UTC time string), `created_utc`, `strata` = `{flag_type: {stratum: [site_id, ...]}}`; priority `flagged`, `agency`, `random`; `agency` only for `iron_water` (`feature_type == "Impacted Water Source"` and `flow_gpm > 0`).
  5. `label_period(stratum, site_id, flag_type, flags, hist, rng) -> tuple[str, str]` per spec 7.10 (365 days, centred, shifted to stay inside the history; shorter only when the history is shorter).

- [ ] **Step 1: Write failing tests** `test_recompute_matches_report_only` (same frame as `build_flags(hist, hist, meta)`), `test_applicable_types` (AML water site gets `iron_water` and `vegetation_loss`; longwall panel gets only `vegetation_loss`), `test_gap_and_unobserved_excluded`, `test_strata_priority` (a flagged agency site lands in `flagged` only), `test_empty_type_has_empty_strata` (Review Focus 5), `test_period_length_and_centre` (flagged period contains first flag date and has length 365; random period centred on an observed date; clipping shifts, keeps length), `test_period_seed_reproducible`.
- [ ] **Step 2: Run**; expected: failures.
- [ ] **Step 3: Implement** the five functions.
- [ ] **Step 4: Run** the full suite; expected: pass.
- [ ] **Step 5: Commit** `Add flag recomputation, strata snapshot and label periods`.

### Task 4: Batch drawing and batch files, `scripts/label_batch.py`

**Files:**
- Modify: `minewatch/validation.py`
- Create: `scripts/label_batch.py`
- Test: `tests/test_validation.py`

**Interfaces:**
- Consumes: Task 3 functions; `read_labels` from Task 5 is not available yet, so `draw_batch` takes the existing labels as a DataFrame argument (empty frame with the Global Constraints item 8 columns when none).
- Produces:
  1. `draw_batch(snapshot, labels, size, rng, mode="normal", reviewer=None, today=None) -> DataFrame` with `site_id`, `flag_type`, `stratum`, `repeat` (bool), `previous` (text, adjudicate mode only). Modes: `normal` (spec 7.4 batch rules and allocation; `REPEAT_SHARE` of slots to pairs labelled at least `REPEAT_MIN_DAYS` earlier by the same labeller), `review` (pairs labelled by others and not by `reviewer`), `adjudicate` (conflicting pairs, spec 7.12 item 5).
  2. `write_batch(root, batch_df, sites, split, periods, seed) -> tuple[Path, Path]` writing `batch_<NNN>.gpkg` (layer `sites`, columns exactly spec 7.5 item 2, `n/a` prefill per item 3, Google Earth link `https://earth.google.com/web/@{lat},{lon},500a,800d,35y,0h,0t,0r`) and `batch_<NNN>.json` (spec 7.5 item 5 plus `mode`, `repeat` flags and the period per pair).
  3. `scripts/label_batch.py` options: `--root`, `--size` (default `LABEL_BATCH_SIZE`), `--seed` (default from time), `--resnapshot`, `--review-for INITIALS`, `--adjudicate`. It loads registry, history and labels; creates `strata.json` when absent or on `--resnapshot`; writes `split.csv`; prints group shares and pair counts per stratum; wraps in `runlog.Run("label_batch", ...)`.

- [ ] **Step 1: Write failing tests** `test_allocation_serves_furthest_type_first`, `test_agency_capped_one_third`, `test_already_labelled_not_redrawn`, `test_repeat_share_and_age` (no repeat younger than 14 days; about 10% when eligible), `test_review_mode_excludes_own_labels`, `test_adjudicate_mode_lists_conflicts_only`, `test_batch_has_no_hidden_columns` (geospatial; GeoPackage columns equal the spec list exactly; Global Constraints item 12), `test_undrawn_columns_prefilled_na`, `test_fresh_root_creates_snapshot` (Review Focus 1), `test_cli_options`.
- [ ] **Step 2: Run**; expected: failures.
- [ ] **Step 3: Implement**. Batch numbers are the next free `NNN` (3 digits) in the batches folder. The QGIS default style (spec 7.5 item 6) is optional; if written, test that the GeoPackage still opens with geopandas.
- [ ] **Step 4: Run** the full suite; expected: pass.
- [ ] **Step 5: Commit** `Add batch drawing and label_batch script`.

### Task 5: Label table and import, `scripts/label_import.py`

**Files:**
- Modify: `minewatch/validation.py`
- Create: `scripts/label_import.py`
- Test: `tests/test_validation.py`

**Interfaces:**
- Produces:
  1. `read_labels(root) -> DataFrame` (Global Constraints item 8 columns; missing file gives an empty frame; legacy rows lacking columns are kept with empty values).
  2. `validate_batch(gpkg_df, record) -> list[str]` (error messages; empty list means valid), rules spec 7.6 item 2 plus: empty `labeller` on a labelled row; `site_id` not in the batch; changed `n/a` prefill; drawn column set to `n/a`.
  3. `batch_to_rows(gpkg_df, record, today) -> DataFrame` (spec 7.6 items 4 and 5; `source` = `adjudicated` when the record's mode is `adjudicate`, else `imagery`; `batch` = batch number; period copied from the record).
  4. `append_labels(root, rows)` (creates the file with header when absent).
  5. `scripts/label_import.py PATH [--root]`: validates, prints every error and writes nothing on any error; prints counts written; wraps in `runlog.Run("label_import", ...)`.

- [ ] **Step 1: Write failing tests** `test_each_validation_error` (one case per rule, error text names the `site_id`), `test_nothing_written_on_error`, `test_partial_batch_imports_labelled_rows_only`, `test_deleted_row_is_unlabelled` (Review Focus 3), `test_added_or_renamed_site_rejected` (Review Focus 3), `test_header_created_when_absent`, `test_adjudicated_source`, `test_legacy_rows_kept`.
- [ ] **Step 2: Run**; expected: failures.
- [ ] **Step 3: Implement**; reading the GeoPackage uses geopandas inside the script, while `validate_batch` and `batch_to_rows` take a plain DataFrame so they test without geopandas.
- [ ] **Step 4: Run** the full suite; expected: pass.
- [ ] **Step 5: Commit** `Add label table and label_import script`.

### Task 6: Label resolution and site id check

**Files:**
- Modify: `minewatch/validation.py`
- Test: `tests/test_validation.py`

**Interfaces:**
- Produces:
  1. `resolve_labels(labels) -> DataFrame` one row per (`site_id`, `flag_type`) with `final` (`positive`, `negative`, `unclear`, or `conflict`), `batch`, `period_start`, `period_end`, `labeller_count`; rules spec 7.12 item 4 and item 5 (adjudicated overrides everything; `unclear` against a definite label yields the definite label; `positive` against `negative` yields `conflict`).
  2. `check_site_ids(resolved, records, sites) -> DataFrame` listing pairs whose `site_id` is missing from the registry or whose stored point moved more than 50 m (EPSG:5070 distance).
  3. `label_import.py` prints the `check_site_ids` result for the imported batch.

- [ ] **Step 1: Write failing tests** `test_conflict_detected`, `test_unclear_yields_to_definite`, `test_adjudicated_overrides`, `test_moved_site_reported` (51 m reported, 49 m not), `test_missing_site_reported` (Review Focus 4).
- [ ] **Step 2: Run**; expected: failures.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the full suite; expected: pass.
- [ ] **Step 5: Commit** `Add label resolution and site id check`.

### Task 7: Scoring, `scripts/score_labels.py`

**Files:**
- Modify: `minewatch/validation.py`
- Create: `scripts/score_labels.py`
- Test: `tests/test_validation.py`

**Interfaces:**
- Consumes: Tasks 3, 5, 6.
- Produces:
  1. `predict(resolved, flags) -> DataFrame` adding `pred_any` (flagged inside the pair's period) and `pred_persistent` (2 or more dates inside it).
  2. `wilson(k: int, n: int, z=1.96) -> tuple[float, float]`.
  3. `score_type(pairs, snapshot, rng) -> dict` with weighted precision, weighted recall (spec 7.7 items 4 and 5; weights `N_s / n_s` from the snapshot; Wilson on unweighted counts for precision; `BOOTSTRAP_N` resamples within strata for recall), agency recall with Wilson, counts; any zero denominator gives the value `None` and the note `insufficient data` (Review Focus 2).
  4. `persistence(flags) -> dict` per type (spec 7.7 item 7, `PERSIST_DAYS`).
  5. `agreement(labels) -> dict` per type: repeat agreement share and Cohen's kappa between labellers.
  6. `distance_report(resolved, split, sites) -> dict` (spec 7.11).
  7. `scripts/score_labels.py [--root] [--test]`: scores `train` and `tune` (and `test` only with `--test`, appending to `data/labels/test_log.csv`: time, git commit, sha256 of `json.dumps(config.settings_dict(), sort_keys=True)`, counts, results; prints a warning line), excludes conflicts and site id problems with counts, prints progress against `LABEL_TARGET`, writes `outputs/validation/score_<UTC>.json` and `.txt`, sets the run summary to per-type precision and recall; wraps in `runlog.Run("score_labels", ...)`.

- [ ] **Step 1: Write failing tests** `test_wilson_known_values` (k=35, n=50 gives about 0.563 to 0.809), `test_weighted_recall_hand_computed` (2 strata, populations 100 and 900, a hand-computed example in the test docstring), `test_precision_from_flagged_only`, `test_zero_population_reports_insufficient` (Review Focus 2), `test_prediction_uses_period` (flag outside the period is not counted), `test_persistence`, `test_kappa_hand_computed`, `test_test_group_hidden_without_flag`, `test_test_log_written_with_flag`, `test_empty_type_reported` (Review Focus 5), `test_distance_report`, `test_missing_record_precision_only` (spec 7.7 item 11).
- [ ] **Step 2: Run**; expected: failures.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the full suite; expected: pass.
- [ ] **Step 5: Commit** `Add scoring and score_labels script`.

### Task 8: README and manual

**Files:**
- Modify: `README.md`
- Manual (Claude Docs, controller): Part 13, section 14, section 16.1

- [ ] **Step 1:** README gains a "Labelling" section with the three commands and their options, in the existing style.
- [ ] **Step 2 (controller):** Manual Part 13 gains: QGIS setup (spec 7.8 item 1); Google Earth use; the batch round trip with `scp` from PowerShell; visual criteria per flag type (spec 7.8 item 3, with item 3.5 worded as "no clear image inside the period or the lookback", since flag dates are hidden); the period rules (spec 7.10 item 6); labeller initials, repeats, review and adjudication (spec 7.12). Part 14 gains the new module, scripts, files and constants. Section 16.1 points to Part 13 and lists the gate.
- [ ] **Step 3: Commit** the README change: `Document labelling commands`.

### Task 9: Server verification (owner runs, Claude checks)

- [ ] **Step 1:** `git pull`, `git checkout validation`, `python -m pytest -q`; expected: every test passes, none skipped.
- [ ] **Step 2:** Foundation regression: `python scripts/s2_sites.py --bbox -79.1 40.2 -78.6 40.6 --report-only` flags CSV compared with the reference from 2026-12-17; expected: identical.
- [ ] **Step 3:** `python scripts/label_batch.py --size 10`; expected: `strata.json`, `split.csv`, `batch_001.gpkg`, `batch_001.json`; printed group shares near 60, 20, 20 of blocks; about 64% of sites eligible or fewer where sites cluster.
- [ ] **Step 4:** Copy the batch to Windows, open in QGIS, label 3 rows, copy back, `python scripts/label_import.py ~/minewatch/data/labels/batches/batch_001.gpkg`; expected: 3 to 6 rows written.
- [ ] **Step 5:** `python scripts/score_labels.py`; expected: report with `insufficient data` for most values and progress counts.
