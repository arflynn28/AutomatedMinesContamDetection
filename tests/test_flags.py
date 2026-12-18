"""Tests for minewatch.flags on synthetic observations (no network, no geospatial libraries)."""

import numpy as np
import pandas as pd

from minewatch.flags import build_flags, describe, iron_category, seasonal_baselines

DAY = "2026-07-01"
FLAG_COLUMNS = ["site_id", "name", "site_type", "feature_type", "problem", "flow_gpm",
                "near_water", "lon", "lat", "date", "flag", "value", "baseline"]
HIST_COLUMNS = ["site_id", "date", "n_valid", "ndvi_mean"]


def empty_hist():
    return pd.DataFrame(columns=HIST_COLUMNS)


def reference_sites(n=60, day=DAY):
    """Return (obs, meta) for n longwall reference sites with iron ratio ~N(1.0, 0.08)."""
    rng = np.random.default_rng(1)
    ids = [f"ref{i}" for i in range(n)]
    obs = pd.DataFrame({
        "site_id": ids, "date": day, "n_scene": 100, "n_valid": 80, "valid_frac": 1.0,
        "ndvi_mean": 0.8, "iron_px_frac": 0.0,
        "iron_ratio_mean": rng.normal(1.0, 0.08, n)})
    meta = pd.DataFrame({
        "site_id": ids, "source": "longwall_panels", "name": "panel",
        "site_type": "longwall_panel", "status": "mined"})
    return obs, meta


def aml_site(site_id="a1", ratio=2.6, frac=0.14, day=DAY, **extra):
    """Return (obs, meta) rows for one AML feature site."""
    obs = pd.DataFrame([{
        "site_id": site_id, "date": day, "n_scene": 40, "n_valid": 35, "valid_frac": 1.0,
        "ndvi_mean": 0.43, "iron_px_frac": frac, "iron_ratio_mean": ratio}])
    meta = {"site_id": site_id, "source": "aml_points", "name": "AML", "site_type": "aml_feature",
            "status": "abandoned"}
    meta.update(extra)
    return obs, pd.DataFrame([meta])


def run_iron(n_ref=60, **extra):
    ref_obs, ref_meta = reference_sites(n_ref)
    obs, meta = aml_site(**extra)
    return build_flags(pd.concat([ref_obs, obs], ignore_index=True), empty_hist(),
                       pd.concat([ref_meta, meta], ignore_index=True))


def test_iron_above_reference_flagged():
    flags = run_iron(feature_type="Structure")
    assert list(flags["site_id"]) == ["a1"]
    assert flags.iloc[0]["value"] == 2.6
    assert 1.0 < flags.iloc[0]["baseline"] < 1.5


def test_iron_vegetated_not_flagged():
    flags = run_iron(ratio=2.2, frac=0.0, feature_type="Structure")
    assert flags.empty


def test_iron_categories():
    ref_obs, ref_meta = reference_sites()
    parts_obs, parts_meta = [ref_obs], [ref_meta]
    for sid, extra in [("w", {"feature_type": "Entry Point", "flow_gpm": 40}),
                       ("s", {"feature_type": "Refuse Pile"}),
                       ("o", {"feature_type": "Structure"})]:
        o, m = aml_site(sid, **extra)
        parts_obs.append(o)
        parts_meta.append(m)
    flags = build_flags(pd.concat(parts_obs, ignore_index=True), empty_hist(),
                        pd.concat(parts_meta, ignore_index=True))
    kinds = dict(zip(flags["site_id"], flags["flag"]))
    assert kinds == {"w": "iron_water", "s": "iron_bare_surface", "o": "iron_other"}


def test_near_water_entry_is_water():
    flags = run_iron(feature_type="Entry Point", near_water=True)
    assert flags.iloc[0]["flag"] == "iron_water"


def test_near_water_spoil_stays_surface():
    flags = run_iron(feature_type="Spoil Area", near_water=True)
    assert flags.iloc[0]["flag"] == "iron_bare_surface"


def test_iron_skipped_when_reference_too_small():
    flags = run_iron(n_ref=29, feature_type="Structure")
    assert flags.empty


def test_flags_without_aml_columns():
    ref_obs, ref_meta = reference_sites()
    obs, meta = aml_site()
    flags = build_flags(pd.concat([ref_obs, obs], ignore_index=True), empty_hist(),
                        pd.concat([ref_meta, meta], ignore_index=True))
    assert list(flags.columns) == FLAG_COLUMNS
    assert list(flags["site_id"]) == ["a1"]


def vegetation_inputs(s0_new=0.30, s0_valid_frac=1.0):
    ids = [f"s{i}" for i in range(50)]
    hist = pd.DataFrame([{"site_id": s, "date": d, "n_valid": 40, "ndvi_mean": 0.8}
                         for s in ids for d in ("2025-06-20", "2025-07-01", "2025-07-10")])
    new = pd.DataFrame({
        "site_id": ids, "date": DAY, "n_scene": 40, "n_valid": 40, "valid_frac": 1.0,
        "ndvi_mean": 0.55, "iron_px_frac": 0.0, "iron_ratio_mean": 1.0})
    new.loc[new["site_id"] == "s0", "ndvi_mean"] = s0_new
    new.loc[new["site_id"] == "s0", "valid_frac"] = s0_valid_frac
    meta = pd.DataFrame({"site_id": ids, "source": "aml_points", "name": "n",
                         "site_type": "aml_feature", "status": "abandoned"})
    return new, pd.concat([hist, new[HIST_COLUMNS]], ignore_index=True), meta


def test_vegetation_day_shift_removed():
    new, hist, meta = vegetation_inputs()
    flags = build_flags(new, hist, meta)
    assert list(flags["site_id"]) == ["s0"]
    assert flags.iloc[0]["flag"] == "vegetation_loss"
    assert flags.iloc[0]["baseline"] == 0.55


def test_vegetation_needs_clear_site():
    new, hist, meta = vegetation_inputs(s0_valid_frac=0.7)
    assert build_flags(new, hist, meta).empty


def test_seasonal_window_excludes_recent():
    rows = [{"site_id": "b", "date": f"{y}-06-{d}", "n_valid": 40, "ndvi_mean": 0.8}
            for y in (2023, 2024, 2025) for d in ("05", "20")]
    rows.append({"site_id": "b", "date": "2026-05-01", "n_valid": 40, "ndvi_mean": 0.9})
    obs = pd.DataFrame([{"site_id": "b", "date": "2026-06-10"}])
    base = seasonal_baselines(obs, pd.DataFrame(rows))
    assert list(base.columns) == ["site_id", "date", "ndvi_base", "n_base"]
    assert base.iloc[0]["n_base"] == 6
    assert base.iloc[0]["ndvi_base"] == 0.8


def test_describe_label():
    row = {"name": "Foo", "feature_type": "Entry Point", "problem": None,
           "near_water": True, "flow_gpm": 12.5}
    assert describe(row) == "Foo | Entry Point | within 250 m of mine water | 12.5 gpm"
    assert describe({}) == "-"


def test_empty_baselines_are_numeric():
    """With no qualifying history the baseline table must still carry numeric dtypes,
    because pandas 2.x refuses .round() on object columns downstream."""
    obs, _ = aml_site()
    base = seasonal_baselines(obs, empty_hist())
    assert base.empty
    assert list(base.columns) == ["site_id", "date", "ndvi_base", "n_base"]
    assert base["ndvi_base"].dtype == "float64"
    assert base["n_base"].dtype == "int64"


def test_iron_category_matches_build_flags():
    cases = [("water_type", "Impacted Water Source", 0, False, "iron_water"),
             ("flow", "Structure", 40, False, "iron_water"),
             ("surface", "Refuse Pile", 0, False, "iron_bare_surface"),
             ("near", "Structure", 0, True, "iron_water"),
             ("surface_near", "Spoil Area", 0, True, "iron_bare_surface"),
             ("other", "Structure", 0, False, "iron_other")]
    ref_obs, ref_meta = reference_sites()
    parts_obs, parts_meta = [ref_obs], [ref_meta]
    for sid, ftype, flow, near, _ in cases:
        o, m = aml_site(sid, feature_type=ftype, flow_gpm=flow, near_water=near)
        parts_obs.append(o)
        parts_meta.append(m)
    meta = pd.concat(parts_meta, ignore_index=True)
    flags = build_flags(pd.concat(parts_obs, ignore_index=True), empty_hist(), meta)
    got = dict(zip(flags["site_id"], flags["flag"]))
    aml = meta[meta["site_id"].isin([c[0] for c in cases])].reset_index(drop=True)
    cat = iron_category(aml["feature_type"], aml["flow_gpm"], aml["near_water"])
    assert list(cat.index) == list(aml.index)
    assert dict(zip(aml["site_id"], cat)) == got
    assert got == {c[0]: c[4] for c in cases}
