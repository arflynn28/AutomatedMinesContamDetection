# Validation set: design

Date: 2026-12-17
Status: approved by the owner 2026-12-17
Manual reference: Build and Operations Manual, Part 13 and section 16.1

## 1. Intent

The Sentinel-2 flags (Part 7.3 of the manual) have no measured accuracy. Every later step depends on that measurement: tuning thresholds, enabling phone alerts (precision 0.7 or higher on at least 50 checked flags, manual 13.4), comparing machine learning with the rules (Part 12), and scoring Module 2. This project builds the tools to collect site labels from aerial imagery and to score the flags against them, with a geographic hold-out so the score is honest.

## 2. Goals

1. A fixed geographic split of all sites into train, tune and test groups.
2. A batch export that picks sites to label and writes a GeoPackage for QGIS on the Windows laptop.
3. A label import that checks a returned GeoPackage and appends rows to `data/labels/labels.csv`.
4. A scoring script that reports precision, recall and persistence per flag type and group, with uncertainty.
5. A labelling guide and QGIS setup instructions in the manual.

## 3. Non-goals

1. No threshold tuning and no change to `config.py` values (tuning is a later project, after 50 positives and 50 negatives per flag type exist).
2. No change to the flag rules, indices or output schemas.
3. No field-visit workflow; labels come from aerial imagery only.
4. No hosted labelling application.

## 4. Anti-goals (failure even if the code runs)

1. Labels, batches, scores or any file naming flagged sites committed to the public repository.
2. A labeller who can see whether a site was flagged while labelling it (biased labels).
3. A test-group score that is computed silently or repeatedly without a record.
4. A site that changes group between runs.

## 5. Constraints

1. Same server, environment and repository rules as the engineering foundation (`docs/superpowers/specs/2026-12-17-engineering-foundation-design.md`, section 5).
2. Labelling happens in QGIS on Windows at an irregular pace; every step must stop and resume at any point.
3. Files move between the laptops with `scp` from PowerShell only.
4. Data stays under `~/minewatch/data` and `~/minewatch/outputs`, which are git-ignored.
5. Documentation follows the owner's style rules: numbered lists only, no first person, no contractions.

## 6. Approaches considered (owner decisions, 2026-12-17)

### 6.1 Label source

Aerial imagery checked in a browser or GIS. Field visits are not planned. Labelling frequency is not fixed.

### 6.2 Labelling tool

Options offered: CSV queue with links; generated HTML page; QGIS project; terminal tool over SSH; hosted web application; Google Earth KML. Chosen: QGIS project, because footprints display on the imagery and QGIS is free.

### 6.3 What is recorded per site

Options offered: one label per flag type; observations only; observations plus year and confidence; one yes/no; free text. Chosen: one label per flag type, in the existing manual 13.2 format (`site_id`, `flag_type`, `label`, `source`, `date_checked`, `note`). Consequence: the labeller needs a written guide to what each flag type looks like (section 7.8).

### 6.4 Which sites are labelled

Options offered: flagged only; stratified; simple random; flagged plus agency positives; nearest-threshold first; whole areas. Chosen: stratified. For each flag type: flagged sites, a random sample of unflagged sites in the same category, and agency positives. About 400 labels reach the target.

### 6.5 Geographic split

Options offered: AML complex; HUC-12 watershed; 0.25 degree cells; county; 10 km blocks with a 1 km gap; coal region. Chosen: 10 km square blocks, blocks assigned 60, 20, 20 percent to train, tune, test. After a comparison with published practice, the owner widened the gap to 2 km (option set: 10 km/5 km, 20 km/5 km, 30 km/5 km, 10 km/2 km, 20 km/2 km, 10 km/1 km) and added a distance report (section 7.11). About 64% of sites remain eligible if spread evenly.

### 6.6 Period a label describes

Raised by the builder check: a label and a flag can describe different years. Options offered: any image from 2017 on; newest image only; a date range shown per site with decoy ranges for unflagged sites; two labels per type; iron only; Esri imagery dates only. Chosen: a date range shown per site and flag type (section 7.10).

### 6.7 Label quality and imagery dates (added after a comparison with published practice)

1. Label quality: options offered were repeat labelling, a second labeller, a check set of known discharges, a confidence column, and review of disagreements. Chosen: repeat labelling, a second labeller (optional) and review of disagreements, combined (section 7.12).
2. Imagery dates: options offered were Esri World Imagery Wayback, Google Earth historical imagery, SRBC water chemistry, waiting for new statewide imagery, commercial daily imagery, and Sentinel-2 true colour. Chosen (provisionally): Google Earth historical imagery, used beside QGIS (section 7.8).

### 6.8 Scope

Options offered: scoring only with manual tuning; plus sweep; plus automatic F1 pick; plus manual-13.4 pick written to a settings file; scoring only now and tuning later. Chosen: scoring only now; tuning is a separate project.

## 7. Design

### 7.1 Files

1. `minewatch/validation.py`: block assignment, site categories, sampling, label table input and output, scoring math.
2. `scripts/label_batch.py`: writes one labelling batch.
3. `scripts/label_import.py`: reads a labelled batch and appends to `labels.csv`.
4. `scripts/score_labels.py`: scores the flags against the labels.
5. `tests/test_validation.py`: tests for the module and scripts.
6. New constants in `minewatch/config.py` (section 7.9). Existing constants unchanged.

All three scripts accept `--root` and run inside `runlog.Run`, like the existing scripts.

### 7.2 Geographic split

1. Each site is placed by its representative point projected to EPSG:5070 (metres).
2. Block indices: `bx = floor(x / 10000)`, `by = floor(y / 10000)`; block id `"{bx}_{by}"`.
3. Gap: a site whose point lies within 1,000 m of any edge of its block is in group `gap` and is never labelled or scored. Together the two 1,000 m margins form the 2 km strip between blocks.
4. Group: the first 8 hex digits of `sha256("{SPLIT_SEED}:{bx}:{by}")` read as an integer, modulo 100; below 60 is `train`, below 80 is `tune`, otherwise `test`.
5. The rule depends only on the block id and the seed, so a site never changes group and new registry sites fall into existing blocks.
6. `label_batch.py` writes the current assignment to `data/labels/split.csv` (`site_id`, `block`, `group`) for reference on every run.
7. The 60, 20, 20 split applies to blocks; site shares per group will differ and are printed.

### 7.3 Site categories and applicable flag types

1. Flags are recomputed from the full saved observation history with the current `config.py`, using `flags.build_flags` exactly as `s2_sites.py --report-only` does, so scoring always reflects the current rules.
2. A site's iron category is the category `build_flags` would assign it (`iron_water`, `iron_bare_surface` or `iron_other`), computed by a shared helper so the two can never disagree. Only AML sites (`aml_feature`, `aml_problem_area`) have an iron category.
3. `vegetation_loss` applies to every site type.
4. Each site therefore has 1 or 2 applicable flag types: `vegetation_loss`, plus its iron category if it is an AML site.
5. Eligible sites: not in `gap`, at least one observation with `n_valid >= MIN_VALID_PX`.

### 7.4 Sampling strata

For each flag type, 3 strata:

1. `flagged`: sites flagged for that type on at least 1 date.
2. `random`: a random sample of eligible, unflagged sites with that type applicable.
3. `agency`: known positives from agency records. Only `iron_water` has an agency stratum: AML sites with `feature_type` "Impacted Water Source" and `flow_gpm > 0`. The other types have none; recall for them comes from the `random` stratum only.

Batch rules:

1. Default batch size 30 sites (`--size`).
2. Sites already labelled for a given flag type are not drawn again for that type.
3. Draws rotate across flag types and strata so each batch holds a mix; within a stratum the order is random with a seed stored in the batch record.
4. Sites from all 3 groups are drawn; the test group is labelled like the others.
5. Strata are frozen (Claude's call, after the builder check). The first batch writes `data/labels/strata.json`: for each flag type and stratum, the full list of member site ids at that time. Later batches draw from these frozen lists, minus sites already labelled for that type. Recall weights use the frozen population sizes, so pooling across batches needs no per-batch correction. Membership changes only with `label_batch.py --resnapshot`, which starts a new sample; labels drawn under an older snapshot are then scored for precision only.
6. Overlap (Claude's call): each site and flag type pair belongs to exactly one stratum, with priority `flagged`, then `agency`, then `random`.
7. Allocation per batch (Claude's call): flag types are served in order of distance from the target (fewest of the scarcer label class first); within a type, draws alternate across its non-empty strata, with `agency` limited to one third of that type's draws.

### 7.5 Batch file (blind)

1. Output: `data/labels/batches/batch_<NNN>.gpkg`, layer `sites`, EPSG:4326 footprints.
2. Columns shown to the labeller: `site_id`, `name`, `site_type`, `feature_type`, `problem`, `lon`, `lat`, one column per flag type (`iron_water`, `iron_bare_surface`, `iron_other`, `vegetation_loss`), one period column per flag type (`iron_water_period` and so on, text `YYYY-MM-DD to YYYY-MM-DD`, empty when not drawn), `google_earth` (a link that opens Google Earth on the web at the site), `labeller`, `imagery`, `note`.
3. Flag columns start empty for the site and flag type pairs drawn into the batch, and `n/a` for every other column, whether not applicable or not drawn (Claude's call: a label on an undrawn pair has no stratum and would bias the estimates).
4. No column reveals stratum, group, flag status, flag dates or index values (anti-goal 2). Agency positives are not marked; `flow_gpm` is withheld for the same reason.
5. A server-side record `data/labels/batches/batch_<NNN>.json` holds, per drawn site and flag type: stratum, group, snapshot id, and the site's representative point; plus batch seed, creation time and git commit.
6. The GeoPackage carries a default QGIS style (`layer_styles` table) that sets each flag column to a drop-down of `positive`, `negative`, `unclear`, `n/a`. If writing the style proves unreliable, plain text columns are acceptable; the import validates values either way (builder's call).
7. Site id check (Claude's call): `site_id` comes from the source layer's OBJECTID, which a publisher can renumber. Import and scoring compare each labelled site's stored point with the current registry and report ids that vanished or moved more than 50 m; those labels are excluded until resolved.

### 7.6 Label import

1. Input: a returned batch GeoPackage path.
2. Checks: batch record exists; every `site_id` belongs to the batch; values are `positive`, `negative`, `unclear`, `n/a` or empty; a column prefilled `n/a` must still read `n/a`; a drawn column must not be changed to `n/a`.
3. Errors list every bad row and nothing is written.
4. Each non-empty applicable value becomes one row in `labels.csv`: `site_id`, `flag_type`, `label`, `source` = `imagery`, `date_checked` = import date, `note` = `imagery` column, then `note` column, joined with " | ".
5. Empty values are skipped, so a partly labelled batch can be imported and the rest imported later.
6. A label for a site and flag type that already exists is appended, not overwritten; scoring uses the latest row.
7. Existing rows in `labels.csv` without a `flag_type` are kept and reported as unusable by scoring.

### 7.7 Scoring

1. Inputs: `labels.csv`, all batch records, recomputed flags (7.3).
2. Labels used: latest row per site and flag type; `unclear` rows are counted and excluded.
3. Prediction per site and flag type: flagged on at least 1 date inside the pair's period (7.10). A second prediction, `persistent`, requires 2 or more dates inside the period.
4. Precision: among labelled sites predicted positive, the share labelled positive. Wilson 95% interval.
5. Recall, weighted: from the `flagged` and `random` strata, each labelled site weighted by its stratum population divided by the labelled count in that stratum. Interval: 1,000 bootstrap resamples within strata, seed fixed.
6. Recall, agency: share of labelled `agency` positives predicted positive (`iron_water` only). Wilson 95% interval.
7. Persistence: share of flag dates for which the same site has another flag of the same type within 30 days after it (manual 13.4); needs no labels.
8. Groups: `train` and `tune` reported by default. `--test` adds the test group; every test scoring appends a line to `data/labels/test_log.csv` (time, git commit, config hash, counts, results) and prints a warning (anti-goal 3).
9. Progress: counts of positive, negative and unclear labels per flag type against the 50 and 50 target.
10. Output: `outputs/validation/score_<UTC>.json` and `.txt`; run manifest summary holds the per-type precision and recall.
11. Rows from batches whose record is missing are scored for precision only (no stratum weights).

### 7.8 Labelling guide (manual Part 13)

Written as part of this project:

1. QGIS setup: install QGIS (long-term release) on Windows; add an ArcGIS REST Server connection to `https://imagery.pasda.psu.edu/server/rest/services/pasda` for `PEMAImagery2021_2023`, `PEMAImagery2018_2020` and the NAIP years (`NAIP2024`, `NAIP2022WEB`, `NAIP2019WEB`, `NAIP2017WEB`); add XYZ Tiles `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}`.
2. Batch round trip commands (server and PowerShell).
3. Visual criteria per flag type:
   1. `iron_water`: positive when orange, red-brown or yellow-orange water, sediment or channel lining is visible at or downstream of the site in at least one clear image; negative when water or the drainage path is visible and normally coloured in all clear images.
   2. `iron_bare_surface`: positive when orange or red-brown staining covers part of the bare spoil, refuse or mined ground; negative when bare ground is grey, black or brown only.
   3. `iron_other`: positive when orange staining is visible anywhere else at the site; negative otherwise.
   4. `vegetation_loss`: positive when cover present in an earlier image is replaced by bare ground, disturbance or dead vegetation in a later image; negative when cover is stable.
   5. `unclear`: cloud, shadow, tree canopy over the feature, image too coarse, or no image after the flag period.
4. Google Earth historical imagery is the main source for images inside the label period; QGIS shows the footprints and the PASDA layers. The `imagery` column records the source and image month, for example `Google Earth 2025-06` or `NAIP 2024`.

### 7.9 New constants

1. `SPLIT_SEED = 20261217`
2. `SPLIT_BLOCK_M = 10000`
3. `SPLIT_GAP_M = 1000` (each side of a block edge; 2 km strip)
4. `SPLIT_SHARES = (60, 20, 20)`
5. `LABEL_BATCH_SIZE = 30`
6. `LABEL_TARGET = 50` (positives and negatives per flag type)
7. `PERSIST_DAYS = 30`
8. `BOOTSTRAP_N = 1000`
9. `LABEL_PERIOD_DAYS = 365`
10. `IRON_IMAGERY_LOOKBACK_DAYS = 365`
11. `REPEAT_SHARE = 0.10`
12. `REPEAT_MIN_DAYS = 14`
13. `DISTANCE_REPORT_M = 10000`

### 7.10 Label periods

1. Every drawn site and flag type pair gets one period of fixed length `LABEL_PERIOD_DAYS` (365), so period length reveals nothing.
2. `flagged` pairs: the period is centred on the pair's first flag date.
3. `random` and `agency` pairs: the period is centred on a date drawn at random (batch seed) from the site's observation dates with `n_valid >= MIN_VALID_PX`.
4. Periods are clipped to the observation history; the length is kept by shifting, not shortening, where the history allows.
5. The period is stored in the batch record and copied into the label row; `labels.csv` gains the columns `period_start` and `period_end` (existing rows keep them empty and are scored for nothing that needs a period).
6. Meaning of a label:
   1. Iron types: the condition shown by clear imagery captured inside the period or up to 12 months before its start (staining persists).
   2. `vegetation_loss`: cover present in an image at or before the period start and lost in an image inside the period or after it.
   3. `unclear` when no clear image meets these rules.
7. The guide (7.8) states these rules and tells the labeller to record the image year in `imagery`.

### 7.11 Distance report

1. `score_labels.py` reports, for the labelled sites of the tune and test groups, the share whose nearest labelled train site lies within `DISTANCE_REPORT_M` (10 km), and the median nearest distance.
2. The report shows how separated the groups are; it changes no result.

### 7.12 Label quality

1. Repeat labelling: when a batch is drawn, `REPEAT_SHARE` (10%) of its slots go to pairs already labelled at least `REPEAT_MIN_DAYS` (14) days earlier, by the same labeller. They look like any other row; the batch record marks them as repeats.
2. Second labeller: every batch row carries `labeller` (initials typed once per batch; the import rejects an empty value on a labelled row). `label_batch.py --review-for <initials>` draws pairs labelled by someone else and not yet by that person.
3. Agreement: scoring reports the share of repeats that agree, and Cohen's kappa between labellers on pairs both have labelled, per flag type.
4. Disagreement: a pair whose `positive` and `negative` labels conflict (from a repeat or from two labellers) is excluded from scoring until resolved. `unclear` against a definite label is not a conflict; the definite label is used.
5. Review: `label_batch.py --adjudicate` exports the conflicting pairs with every earlier label shown in a `previous` column; the imported decision is stored with `source` = `adjudicated` and overrides all earlier labels for that pair.
6. Without a second labeller, items 1, 3 (repeats only), 4 and 5 still work.

## 8. Testing

1. Split: same site, same group across runs; gap rule at 999 m and 1,001 m from an edge; shares near 60, 20, 20 over a large synthetic grid.
2. Categories: helper agrees with `build_flags` on every iron category case in the existing flag tests.
3. Sampling: strata contents; already-labelled exclusion; `gap` and unobserved sites excluded; seed reproducibility; no hidden column leaks into the GeoPackage.
4. Import: each validation error; partial batch; repeated label appended; `labels.csv` header created when absent.
5. Quality: repeats drawn only after 14 days and marked in the batch record only; kappa on a hand-computed example; conflicts excluded until adjudicated; adjudicated label overrides; empty `labeller` rejected.
6. Distance report on a synthetic layout.
7. Periods: equal length for every stratum; flagged periods contain the first flag date; decoy dates come from observed dates; clipping keeps the length.
8. Scoring: hand-computed precision, weighted recall and Wilson interval on synthetic labels; `unclear` excluded; test group absent without `--test`; test log line written with it.
9. Geospatial tests skip without geopandas, as in the foundation; the server run is the check.

## 9. Risks

1. The Sentinel-2 history starts in June 2025 and the newest statewide imagery is NAIP 2024; Google Earth dates vary by location. Iron labels can use the 12-month lookback; most `vegetation_loss` pairs will be `unclear` at sites where Google Earth has no image from 2025 or later, which slows that flag type toward its target.
2. Google Earth images cannot be loaded into QGIS, so labelling uses two windows; Google Earth coverage dates vary by location.
3. Orange water can be hidden by canopy in leaf-on imagery; leaf-off PEMA imagery helps.
4. Agency positives are biased toward known, flowing discharges.
5. With about 400 labels, plus about 10% repeats, intervals stay wide; the scores guide tuning but are not final accuracy figures.

## 10. Left to the builder

1. Internal function names and module layout inside `minewatch/validation.py`.
2. Whether the QGIS style is written into the GeoPackage (7.5 item 6).
3. Text report layout.
