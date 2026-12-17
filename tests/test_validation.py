import sys
from pathlib import Path

import pytest

from minewatch import config, validation

B = config.SPLIT_BLOCK_M
GAP = config.SPLIT_GAP_M


def test_constants_present():
    assert config.SPLIT_SEED == 20261217
    assert config.SPLIT_BLOCK_M == 10000
    assert config.SPLIT_GAP_M == 1000
    assert config.SPLIT_SHARES == (60, 20, 20)
    assert config.LABEL_BATCH_SIZE == 30
    assert config.LABEL_TARGET == 50
    assert config.PERSIST_DAYS == 30
    assert config.BOOTSTRAP_N == 1000
    assert config.LABEL_PERIOD_DAYS == 365
    assert config.IRON_IMAGERY_LOOKBACK_DAYS == 365
    assert config.REPEAT_SHARE == 0.10
    assert config.REPEAT_MIN_DAYS == 14
    assert config.DISTANCE_REPORT_M == 10000
    assert config.FLAG_TYPES == ("iron_water", "iron_bare_surface",
                                "iron_other", "vegetation_loss")


def test_existing_constants_unchanged():
    from tests.test_config import test_values_unchanged
    test_values_unchanged()


def test_split_is_deterministic():
    pts = [(1_500_000.0 + i * 3777.0, 2_200_000.0 + i * 1234.5)
           for i in range(200)]
    assert ([validation.block_and_group(x, y) for x, y in pts]
            == [validation.block_and_group(x, y) for x, y in pts])


def test_block_id_uses_floor_division():
    block, _ = validation.block_and_group(-5.0, 15_000.0)
    assert block == "-1_1"


def test_gap_edges():
    x0, y0 = 5 * B, 7 * B          # block origin
    mid = B / 2
    cases = [
        (x0 + 999, y0 + mid),                # west edge
        (x0 + B - 999, y0 + mid),            # east edge
        (x0 + mid, y0 + 999),                # south edge
        (x0 + mid, y0 + B - 999),            # north edge
    ]
    for x, y in cases:
        assert validation.block_and_group(x, y)[1] == "gap", (x, y)
    ok = [
        (x0 + 1001, y0 + mid),
        (x0 + B - 1001, y0 + mid),
        (x0 + mid, y0 + 1001),
        (x0 + mid, y0 + B - 1001),
    ]
    for x, y in ok:
        assert validation.block_and_group(x, y)[1] != "gap", (x, y)
    # exactly SPLIT_GAP_M from an edge is not a gap (strictly less than)
    assert validation.block_and_group(x0 + GAP, y0 + mid)[1] != "gap"


def test_shares_near_target():
    n = 10_000
    side = 100
    groups = [validation.block_and_group(
        (i % side) * B + B / 2, (i // side) * B + B / 2)[1] for i in range(n)]
    assert "gap" not in groups
    assert 0.58 <= groups.count("train") / n <= 0.62
    assert 0.18 <= groups.count("tune") / n <= 0.22
    assert 0.18 <= groups.count("test") / n <= 0.22


def test_assign_split_geospatial():
    gpd = pytest.importorskip("geopandas")
    shapely_geometry = pytest.importorskip("shapely.geometry")
    pytest.importorskip("pyproj")
    sites = gpd.GeoDataFrame(
        {"site_id": ["a", "b"]},
        geometry=[shapely_geometry.Point(-78.0, 40.5),
                  shapely_geometry.box(-78.1, 40.4, -78.0, 40.5)],
        crs="EPSG:4326")
    out = validation.assign_split(sites)
    assert list(out.columns) == ["site_id", "block", "group"]
    assert list(out["site_id"]) == ["a", "b"]
    assert set(out["group"]) <= {"train", "tune", "test", "gap"}
    pt = sites.to_crs(5070).geometry.iloc[0]
    assert (out["block"].iloc[0], out["group"].iloc[0]) == \
        validation.block_and_group(pt.x, pt.y)


# ---- Task 3: flags, strata, periods (pure pandas) ----
import numpy as np
import pandas as pd


def _meta():
    return pd.DataFrame({
        "site_id": ["w1", "w2", "lw", "s1"],
        "source": ["aml", "aml", "longwall", "aml"],
        "name": ["a", "b", "c", "d"],
        "site_type": ["aml_feature", "aml_feature", "longwall_panel", "aml_problem_area"],
        "status": [None] * 4,
        "feature_type": ["Impacted Water Source", "Impacted Water Source", None, "Spoil Area"],
        "problem": [None] * 4,
        "flow_gpm": [50.0, 0.0, np.nan, np.nan],
        "near_water": [False, False, False, False],
        "lon": [0.0] * 4, "lat": [0.0] * 4,
    })


def _hist(days=800, sites=("w1", "w2", "lw", "s1")):
    dates = [d.date().isoformat() for d in pd.date_range("2022-01-01", periods=days, freq="D")]
    rows = [{"site_id": s, "date": d, "n_valid": 10} for s in sites for d in dates]
    return pd.DataFrame(rows)


def _flags(rows):
    return pd.DataFrame(rows, columns=["site_id", "date", "flag"])


def test_recompute_matches_report_only():
    from minewatch.flags import build_flags
    hist = _hist(5, ("w1",)).assign(ndvi_mean=0.5, valid_frac=1.0, iron_ratio_mean=1.0, iron_px_frac=0.0)
    meta = _meta()
    pd.testing.assert_frame_equal(validation.recompute_flags(hist, meta), build_flags(hist, hist, meta))
    empty = validation.recompute_flags(hist.iloc[0:0], meta)
    assert empty.empty and "flag" in empty.columns


def test_applicable_types():
    a = validation.applicable_types(_meta())
    got = {(r.site_id, r.flag_type) for r in a.itertuples()}
    assert ("w1", "iron_water") in got and ("w1", "vegetation_loss") in got
    assert ("s1", "iron_bare_surface") in got
    assert {t for s, t in got if s == "lw"} == {"vegetation_loss"}
    assert len(a) == 7


def test_gap_and_unobserved_excluded():
    a = validation.applicable_types(_meta())
    split = pd.DataFrame({"site_id": ["w1", "w2", "lw", "s1"],
                          "block": "b", "group": ["train", "gap", "test", "tune"]})
    hist = _hist(3, ("w1", "w2", "s1"))
    hist.loc[hist["site_id"] == "s1", "n_valid"] = config.MIN_VALID_PX - 1
    e = validation.eligible_pairs(a, split, hist)
    assert set(e["site_id"]) == {"w1"}
    assert list(e.columns) == ["site_id", "flag_type", "group"]


def test_strata_priority():
    meta = _meta()
    pairs = pd.DataFrame({"site_id": ["w1", "w2", "w1", "lw"],
                          "flag_type": ["iron_water", "iron_water", "vegetation_loss", "vegetation_loss"]})
    flags = _flags([("w1", "2023-01-01", "iron_water")])
    snap = validation.build_snapshot(pairs, flags, meta)
    iw = snap["strata"]["iron_water"]
    assert iw["flagged"] == ["w1"] and iw["agency"] == [] and iw["random"] == ["w2"]
    pairs2 = pairs.iloc[[0]]
    assert validation.build_snapshot(pairs2, flags.iloc[0:0], meta)["strata"]["iron_water"]["agency"] == ["w1"]
    assert snap["strata"]["vegetation_loss"]["random"] == ["lw", "w1"]


def test_empty_type_has_empty_strata():
    pairs = pd.DataFrame({"site_id": ["lw"], "flag_type": ["vegetation_loss"]})
    flags = _flags([]) 
    snap = validation.build_snapshot(pairs, flags, _meta(),
                                     now=__import__("datetime").datetime(2026, 12, 17, 1, 2, 3))
    assert snap["snapshot_id"] == "20261217T010203Z"
    assert set(snap["strata"]) == set(config.FLAG_TYPES)
    for t in ("iron_water", "iron_bare_surface", "iron_other"):
        assert snap["strata"][t] == {"flagged": [], "agency": [], "random": []}


def test_period_length_and_centre():
    from datetime import date
    hist = _hist(800)
    lo, hi = date(2022, 1, 1), date(2024, 3, 10)
    rng = np.random.default_rng(1)
    flags = _flags([("w1", "2023-03-01", "iron_water"), ("w1", "2023-06-01", "iron_water")])
    s, e = validation.label_period("flagged", "w1", "iron_water", flags, hist, rng)
    assert (date.fromisoformat(e) - date.fromisoformat(s)).days == 365
    assert s <= "2023-03-01" < e
    assert s == "2022-08-31"
    # clipping at the start keeps length
    flags = _flags([("w1", "2022-01-10", "iron_water")])
    s, e = validation.label_period("flagged", "w1", "iron_water", flags, hist, rng)
    assert s == lo.isoformat() and (date.fromisoformat(e) - lo).days == 365
    # clipping at the end keeps length
    flags = _flags([("w1", "2024-03-01", "iron_water")])
    s, e = validation.label_period("flagged", "w1", "iron_water", flags, hist, rng)
    assert e == hi.isoformat() and (hi - date.fromisoformat(s)).days == 365
    # random: centred on an observed date when unclipped
    s, e = validation.label_period("random", "w2", "iron_water", flags, hist, np.random.default_rng(5))
    assert (date.fromisoformat(e) - date.fromisoformat(s)).days == 365
    # short history
    short = _hist(100)
    assert validation.label_period("random", "w1", "iron_water", flags, short, rng) == ("2022-01-01", "2022-04-10")


def test_random_period_centred_on_observed_date():
    from datetime import date, timedelta
    hist = _hist(800)
    hist.loc[(hist["site_id"] == "w2") & (hist["date"] != "2023-02-01"), "n_valid"] = 0
    s, e = validation.label_period("random", "w2", "iron_water", _flags([]), hist, np.random.default_rng(0))
    assert date.fromisoformat(s) == date(2023, 2, 1) - timedelta(days=182)


def test_period_seed_reproducible():
    hist = _hist(800)
    f = _flags([])
    a = [validation.label_period("random", "w1", "iron_water", f, hist, np.random.default_rng(7)) for _ in range(2)]
    assert a[0] == a[1]


# ---- Task 4: batch drawing and batch files ----

import json
from datetime import date

LABEL_COLS = list(validation.LABEL_COLUMNS)


def _lab(rows):
    base = {"source": "imagery", "date_checked": "2026-01-01", "labeller": "AF",
            "batch": "001", "period_start": "2025-01-01", "period_end": "2026-01-01", "note": ""}
    return pd.DataFrame([{**base, **dict(zip(("site_id", "flag_type", "label"), r[:3])), **(r[3] if len(r) > 3 else {})}
                         for r in rows], columns=LABEL_COLS).astype(object)


def _snap(**per_type):
    strata = {t: {s: [] for s in validation.STRATA} for t in config.FLAG_TYPES}
    for t, d in per_type.items():
        strata[t].update(d)
    return {"snapshot_id": "S1", "created_utc": "x", "strata": strata}


def _ids(prefix, n):
    return [f"{prefix}{i:03d}" for i in range(n)]


TODAY = date(2026, 12, 17)


def test_allocation_serves_furthest_type_first():
    snap = _snap(iron_water={"random": _ids("a", 20)}, vegetation_loss={"random": _ids("v", 20)})
    rows = [(f"x{i}", "iron_water", "positive") for i in range(30)] + \
           [(f"y{i}", "iron_water", "negative") for i in range(30)] + \
           [(f"z{i}", "vegetation_loss", "positive") for i in range(5)] + \
           [(f"w{i}", "vegetation_loss", "negative") for i in range(5)]
    out = validation.draw_batch(snap, _lab(rows), 4, np.random.default_rng(1), today=TODAY)
    assert list(out["flag_type"]) == ["vegetation_loss", "iron_water"] * 2
    assert list(out.columns) == ["site_id", "flag_type", "stratum", "repeat", "previous"]
    assert out["repeat"].dtype == bool


def test_agency_capped_one_third():
    snap = _snap(iron_water={"agency": _ids("g", 50), "random": _ids("r", 50)})
    out = validation.draw_batch(snap, validation.empty_labels(), 30, np.random.default_rng(2), today=TODAY)
    iw = out[out["flag_type"] == "iron_water"]
    assert len(iw) == 30
    assert (iw["stratum"] == "agency").sum() <= 10
    # agency only: the cap does not apply when no other pool is left
    only = _snap(iron_water={"agency": _ids("g", 50)})
    out = validation.draw_batch(only, validation.empty_labels(), 30, np.random.default_rng(2), today=TODAY)
    assert len(out) == 30 and (out["stratum"] == "agency").all()
    few = _snap(iron_water={"agency": _ids("g", 4)})
    out = validation.draw_batch(few, validation.empty_labels(), 30, np.random.default_rng(2), today=TODAY)
    assert len(out) == 4


def test_already_labelled_not_redrawn():
    snap = _snap(vegetation_loss={"flagged": ["a", "b"], "random": ["c", "d"]})
    lab = _lab([("a", "vegetation_loss", "unclear"), ("c", "iron_water", "positive")])
    out = validation.draw_batch(snap, lab, 10, np.random.default_rng(3), today=TODAY)
    assert set(out["site_id"]) == {"b", "c", "d"}
    assert not out.duplicated(["site_id", "flag_type"]).any()


def test_repeat_share_and_age():
    ids = _ids("s", 40)
    snap = _snap(vegetation_loss={"random": ids + _ids("n", 100)})
    old = _lab([(i, "vegetation_loss", "positive", {"date_checked": "2026-11-01"}) for i in ids[:20]])
    young = _lab([(i, "vegetation_loss", "negative", {"date_checked": "2026-12-10"}) for i in ids[20:]])
    lab = pd.concat([old, young], ignore_index=True)
    out = validation.draw_batch(snap, lab, 30, np.random.default_rng(4), today=TODAY)
    assert not out["repeat"].any() and len(out) == 30      # no labeller: no repeats
    out = validation.draw_batch(snap, lab, 30, np.random.default_rng(4), labeller="AF", today=TODAY)
    rep = out[out["repeat"]]
    assert len(rep) == 3 and len(out) == 30
    assert set(rep["site_id"]) <= set(ids[:20])
    # other labeller: no repeats
    out = validation.draw_batch(snap, lab, 30, np.random.default_rng(4), labeller="ZZ", today=TODAY)
    assert not out["repeat"].any()
    # only young labels: no repeats, all slots still drawn
    out = validation.draw_batch(snap, young, 30, np.random.default_rng(4), labeller="AF", today=TODAY)
    assert not out["repeat"].any() and len(out) == 30
    # a pair already repeated is not repeated again
    twice = pd.concat([old, old.assign(date_checked="2026-11-20", batch="002")], ignore_index=True)
    out = validation.draw_batch(snap, twice, 30, np.random.default_rng(4), labeller="AF", today=TODAY)
    assert not out["repeat"].any()


def test_review_mode_excludes_own_labels():
    lab = _lab([("a", "iron_water", "positive", {"labeller": "BB"}),
                ("b", "iron_water", "negative", {"labeller": "BB"}),
                ("b", "iron_water", "negative", {"labeller": "AF"}),
                ("c", "vegetation_loss", "unclear", {"labeller": "AF"}),
                ("d", "iron_water", "positive", {"labeller": "BB"})])
    snap = _snap(iron_water={"random": ["a", "b"]})
    out = validation.draw_batch(snap, lab, 10, np.random.default_rng(5), mode="review", reviewer="AF")
    assert sorted(zip(out["site_id"], out["flag_type"])) == [("a", "iron_water"), ("d", "iron_water")]
    assert dict(zip(out["site_id"], out["stratum"])) == {"a": "random", "d": "unknown"}
    assert not out["repeat"].any()
    with pytest.raises(ValueError):
        validation.draw_batch(snap, lab, 10, np.random.default_rng(5), mode="review")


def test_snapshot_ids_missing_from_registry():
    snap = _snap(vegetation_loss={"random": ["w1", "gone1", "lw", "gone2"]})
    snap2, n = validation.restrict_snapshot(snap, {"w1", "lw", "s1", "w2"})
    assert n == 2 and snap2["strata"]["vegetation_loss"]["random"] == ["w1", "lw"]
    assert len(snap["strata"]["vegetation_loss"]["random"]) == 4
    lab = _lab([("gone3", "vegetation_loss", "positive", {"date_checked": "2026-01-01"}),
                ("w2", "vegetation_loss", "positive", {"date_checked": "2026-01-01"})])
    out = validation.draw_batch(snap2, lab, 10, np.random.default_rng(1), labeller="AF",
                                today=TODAY, valid_sites={"w1", "lw", "s1", "w2"})
    assert set(out["site_id"]) <= {"w1", "lw", "w2"} and "gone3" not in set(out["site_id"])
    lab2 = _lab([("gone3", "iron_water", "positive", {"labeller": "BB"}),
                 ("w1", "iron_water", "positive", {"labeller": "BB"})])
    rev = validation.draw_batch(snap2, lab2, 10, np.random.default_rng(1), mode="review",
                                reviewer="AF", valid_sites={"w1"})
    assert list(rev["site_id"]) == ["w1"]
    t = validation.batch_table(out, _meta_xy(), {(r.site_id, r.flag_type): ("a", "b") for r in out.itertuples()})
    assert set(t["site_id"]) <= {"w1", "lw", "w2"}


def _meta_xy():
    m = _meta()
    m["lon"] = [-79.1, -79.2, -79.3, -79.4]
    m["lat"] = [40.1, 40.2, 40.3, 40.4]
    return m


def test_batch_has_no_hidden_columns():
    drawn = pd.DataFrame({"site_id": ["w1", "w1", "lw"],
                          "flag_type": ["iron_water", "vegetation_loss", "vegetation_loss"],
                          "stratum": ["agency", "flagged", "random"], "repeat": [False, True, False]})
    periods = {("w1", "iron_water"): ("2023-01-01", "2024-01-01"),
               ("w1", "vegetation_loss"): ("2022-05-01", "2023-05-01"),
               ("lw", "vegetation_loss"): ("2022-06-01", "2023-06-01")}
    t = validation.batch_table(drawn, _meta_xy(), periods)
    assert list(t.columns) == [
        "site_id", "name", "site_type", "feature_type", "problem", "lon", "lat",
        "iron_water", "iron_bare_surface", "iron_other", "vegetation_loss",
        "iron_water_period", "iron_bare_surface_period", "iron_other_period",
        "vegetation_loss_period", "google_earth", "labeller", "imagery", "note"]
    for hidden in ("flow_gpm", "stratum", "group", "flag", "repeat"):
        assert hidden not in t.columns
    assert list(t["site_id"]) == ["lw", "w1"]
    assert t["problem"].tolist() == ["", ""]


def test_undrawn_columns_prefilled_na():
    drawn = pd.DataFrame({"site_id": ["w1"], "flag_type": ["iron_water"],
                          "stratum": ["random"], "repeat": [False]})
    t = validation.batch_table(drawn, _meta_xy(), {("w1", "iron_water"): ("2023-01-01", "2024-01-01")})
    r = t.iloc[0]
    assert r["iron_water"] == "" and r["iron_water_period"] == "2023-01-01 to 2024-01-01"
    for f in ("iron_bare_surface", "iron_other", "vegetation_loss"):
        assert r[f] == "n/a" and r[f + "_period"] == ""
    assert r["google_earth"] == "https://earth.google.com/web/@40.1,-79.1,500a,800d,35y,0h,0t,0r"
    assert r["labeller"] == "" and r["imagery"] == "" and r["note"] == ""


def test_next_batch_number_and_read_labels(tmp_path):
    d = tmp_path / "b"
    assert validation.next_batch_number(d) == "001"
    d.mkdir()
    (d / "batch_001.json").write_text("{}")
    (d / "batch_004.gpkg").write_text("")
    (d / "notes.txt").write_text("")
    assert validation.next_batch_number(d) == "005"
    empty = validation.read_labels(tmp_path)
    assert list(empty.columns) == LABEL_COLS and empty.empty
    assert (empty.dtypes == object).all()
    lab = tmp_path / "data" / "labels"
    lab.mkdir(parents=True)
    (lab / "labels.csv").write_text("site_id,flag_type,label,source,date_checked,labeller,batch,note\n"
                                    "a,iron_water,n/a,imagery,2026-01-01,AF,001,\n")
    got = validation.read_labels(tmp_path)
    assert set(LABEL_COLS) <= set(got.columns)
    assert got.loc[0, "label"] == "n/a" and got.loc[0, "period_start"] == ""


def test_cli_options():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import label_batch
    a = label_batch.build_parser().parse_args([])
    assert a.size == config.LABEL_BATCH_SIZE and a.review_for is None and not a.resnapshot
    assert a.root is None and a.labeller is None
    a = label_batch.build_parser().parse_args(
        ["--root", "/x", "--size", "5", "--seed", "9", "--labeller", "AF", "--review-for", "BB", "--resnapshot"])
    assert (a.root, a.size, a.seed, a.labeller, a.review_for, a.resnapshot) == ("/x", 5, 9, "AF", "BB", True)
    with pytest.raises(SystemExit):
        label_batch.build_parser().parse_args(["--bogus"])
    a = label_batch.build_parser().parse_args(["--adjudicate"])
    assert a.adjudicate
    with pytest.raises(SystemExit):
        label_batch._check_args(label_batch.build_parser().parse_args(["--adjudicate", "--review-for", "AF"]))


def test_write_batch_round_trip(tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point
    sites = gpd.GeoDataFrame({"site_id": ["w1", "lw"]}, geometry=[Point(-79.1, 40.1), Point(-79.3, 40.3)], crs=4326)
    drawn = pd.DataFrame({"site_id": ["w1", "lw"], "flag_type": ["iron_water", "vegetation_loss"],
                          "stratum": ["random", "random"], "repeat": [False, False]})
    periods = {("w1", "iron_water"): ("2023-01-01", "2024-01-01"),
               ("lw", "vegetation_loss"): ("2023-01-01", "2024-01-01")}
    table = validation.batch_table(drawn, _meta_xy(), periods)
    g1, j1 = validation.write_batch(tmp_path, table, sites, {"mode": "normal", "pairs": []})
    g2, j2 = validation.write_batch(tmp_path, table, sites, {"mode": "normal", "pairs": []})
    assert g1.name == "batch_001.gpkg" and g2.name == "batch_002.gpkg"
    back = gpd.read_file(g1, layer="sites")
    assert list(back.columns) == list(table.columns) + ["geometry"]
    assert back.crs.to_epsg() == 4326
    assert json.loads(j2.read_text())["batch"] == "002"


def test_fresh_root_creates_snapshot(tmp_path, capsys):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import label_batch
    # nothing at all: says what is missing
    assert label_batch.main(["--root", str(tmp_path)]) == 1
    assert "registry" in capsys.readouterr().out.lower()
    reg = tmp_path / "data" / "registry"
    reg.mkdir(parents=True)
    sites = gpd.GeoDataFrame(
        {"site_id": [f"s{i}" for i in range(40)], "source": "aml", "name": "n",
         "site_type": "aml_feature", "feature_type": "Spoil Area"},
        geometry=[Point(-79.0 - i * 0.07, 40.0 + i * 0.05).buffer(0.001) for i in range(40)], crs=4326)
    sites.to_parquet(reg / "sites.parquet")
    assert label_batch.main(["--root", str(tmp_path)]) == 1
    assert "No Sentinel-2 observations found" in capsys.readouterr().out
    obs = tmp_path / "outputs" / "s2" / "obs"
    obs.mkdir(parents=True)
    h = _hist(400, tuple(sites["site_id"])).assign(
        ndvi_mean=0.5, valid_frac=1.0, iron_ratio_mean=1.0, iron_px_frac=0.0)
    h.to_parquet(obs / "s2_obs_2022.parquet")
    assert label_batch.main(["--root", str(tmp_path), "--size", "6", "--seed", "3"]) == 0
    lab = tmp_path / "data" / "labels"
    assert (lab / "strata.json").exists() and (lab / "split.csv").exists()
    assert (lab / "batches" / "batch_001.gpkg").exists()
    rec = json.loads((lab / "batches" / "batch_001.json").read_text())
    assert rec["seed"] == 3 and len(rec["pairs"]) <= 6 and rec["snapshot_id"]
    first = (lab / "strata.json").read_text()
    assert label_batch.main(["--root", str(tmp_path), "--size", "6", "--seed", "4"]) == 0
    assert (lab / "strata.json").read_text() == first
    assert (lab / "batches" / "batch_002.gpkg").exists()


# ---- Task 5: label import ----

def _import_record(mode="normal"):
    p = ("2023-01-01", "2024-01-01")
    pairs = [{"site_id": s, "flag_type": t, "stratum": "random", "group": "train", "repeat": False,
              "period_start": p[0], "period_end": p[1], "lon": -79.1, "lat": 40.1}
             for s, t in (("s1", "iron_water"), ("s1", "vegetation_loss"), ("s2", "vegetation_loss"))]
    return {"batch": "007", "mode": mode, "pairs": pairs}


def _import_gpkg():
    rec = _import_record()
    drawn = pd.DataFrame({"site_id": [p["site_id"] for p in rec["pairs"]],
                          "flag_type": [p["flag_type"] for p in rec["pairs"]]})
    meta = pd.DataFrame({"site_id": ["s1", "s2"], "name": ["a", "b"], "site_type": "aml_feature",
                         "feature_type": "Spoil Area", "problem": "", "lon": -79.1, "lat": 40.1})
    periods = {(p["site_id"], p["flag_type"]): (p["period_start"], p["period_end"]) for p in rec["pairs"]}
    return validation.batch_table(drawn, meta, periods)


def _row(df, site_id):
    return df.index[df["site_id"] == site_id][0]


def test_each_validation_error():
    rec = _import_record()

    def errors(edit):
        df = _import_gpkg()
        out = edit(df)
        return validation.validate_batch(df if out is None else out, rec)

    assert errors(lambda d: None) == []

    def unknown(d):
        d.loc[len(d)] = d.iloc[0].tolist()
        d.loc[len(d) - 1, "site_id"] = "zz"
    e = errors(unknown)
    assert any("zz" in m for m in e)

    def dup(d):
        return pd.concat([d, d.iloc[[0]]], ignore_index=True)
    assert any("s1" in m and "duplicate" in m.lower() for m in errors(dup))

    def badval(d):
        d.loc[_row(d, "s2"), "vegetation_loss"] = "maybe"
        d.loc[_row(d, "s2"), "labeller"] = "AF"
    e = errors(badval)
    assert any("s2" in m and "vegetation_loss" in m and "maybe" in m for m in e)

    def changed_na(d):
        d.loc[_row(d, "s2"), "iron_water"] = "positive"
    e = errors(changed_na)
    assert any("s2" in m and "iron_water" in m for m in e)

    def drawn_na(d):
        d.loc[_row(d, "s1"), "iron_water"] = "n/a"
    e = errors(drawn_na)
    assert any("s1" in m and "iron_water" in m for m in e)

    def no_labeller(d):
        d.loc[_row(d, "s1"), "iron_water"] = "positive"
    e = errors(no_labeller)
    assert any("s1" in m and "labeller" in m for m in e)


def test_none_nan_whitespace_and_case_tolerated():
    df = _import_gpkg()
    df["labeller"] = df["labeller"].astype(object)
    df.loc[0, "iron_water"] = " Positive "
    df.loc[0, "labeller"] = " af "
    df.loc[0, "imagery"] = None
    df.loc[0, "note"] = float("nan")
    df.loc[1, "vegetation_loss"] = None
    assert validation.validate_batch(df, _import_record()) == []
    rows = validation.batch_to_rows(df, _import_record(), date(2026, 12, 17))
    assert list(rows["label"]) == ["positive"] and rows.loc[0, "labeller"] == "AF"
    assert rows.loc[0, "note"] == ""


def test_batch_to_rows_fields():
    df = _import_gpkg()
    df.loc[0, ["iron_water", "vegetation_loss", "labeller", "imagery", "note"]] = \
        ["positive", "unclear", "af", "Google Earth 2025-06", "orange"]
    rows = validation.batch_to_rows(df, _import_record(), date(2026, 12, 17))
    assert list(rows.columns) == list(validation.LABEL_COLUMNS)
    assert list(zip(rows["site_id"], rows["flag_type"], rows["label"])) == [
        ("s1", "iron_water", "positive"), ("s1", "vegetation_loss", "unclear")]
    r = rows.iloc[0]
    assert (r["source"], r["date_checked"], r["labeller"], r["batch"]) == \
        ("imagery", "2026-12-17", "AF", "007")
    assert (r["period_start"], r["period_end"]) == ("2023-01-01", "2024-01-01")
    assert r["note"] == "Google Earth 2025-06 | orange"
    assert all(rows[c].dtype == object for c in rows.columns)


def test_nothing_written_on_error(tmp_path, capsys):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import label_import
    df = _import_gpkg()
    df.loc[0, "iron_water"] = "positive"  # empty labeller -> error
    rec = _import_record()
    errs = validation.validate_batch(df, rec)
    assert errs
    code = label_import.import_batch(df, rec, tmp_path)
    out = capsys.readouterr().out
    assert code == 1 and "Nothing written." in out and "s1" in out
    assert not (tmp_path / "data" / "labels" / "labels.csv").exists()


def test_partial_batch_imports_labelled_rows_only(tmp_path, capsys):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import label_import
    df = _import_gpkg()
    df.loc[_row(df, "s2"), ["vegetation_loss", "labeller"]] = ["negative", "af"]
    rec = _import_record()
    assert label_import.import_batch(df, rec, tmp_path) == 0
    got = validation.read_labels(tmp_path)
    assert list(zip(got["site_id"], got["flag_type"], got["label"])) == [("s2", "vegetation_loss", "negative")]
    assert "vegetation_loss" in capsys.readouterr().out
    # the rest later: appended, not overwritten
    df.loc[_row(df, "s1"), ["iron_water", "labeller"]] = ["positive", "af"]
    assert label_import.import_batch(df, rec, tmp_path) == 0
    assert len(validation.read_labels(tmp_path)) == 3  # s2 repeated by design (appended)


def test_deleted_row_is_unlabelled():
    df = _import_gpkg()
    df.loc[_row(df, "s2"), ["vegetation_loss", "labeller"]] = ["negative", "af"]
    df.loc[_row(df, "s1"), ["iron_water", "labeller"]] = ["positive", "af"]
    gone = df[df["site_id"] != "s1"]
    rec = _import_record()
    assert validation.validate_batch(gone, rec) == []
    rows = validation.batch_to_rows(gone, rec, date(2026, 12, 17))
    assert list(rows["site_id"]) == ["s2"]


def test_added_or_renamed_site_rejected():
    df = _import_gpkg()
    df.loc[_row(df, "s2"), "site_id"] = "s2-renamed"
    errs = validation.validate_batch(df, _import_record())
    assert any("s2-renamed" in m for m in errs)


def test_header_created_when_absent(tmp_path):
    df = _import_gpkg()
    df.loc[0, ["iron_water", "labeller"]] = ["positive", "af"]
    rows = validation.batch_to_rows(df, _import_record(), date(2026, 12, 17))
    validation.append_labels(tmp_path, rows)
    path = tmp_path / "data" / "labels" / "labels.csv"
    assert path.read_text().splitlines()[0] == ",".join(validation.LABEL_COLUMNS)
    validation.append_labels(tmp_path, rows)
    assert len(path.read_text().splitlines()) == 3
    assert len(validation.read_labels(tmp_path)) == 2


def test_adjudicated_source():
    df = _import_gpkg()
    df.loc[0, ["iron_water", "labeller"]] = ["positive", "af"]
    rows = validation.batch_to_rows(df, _import_record("adjudicate"), date(2026, 12, 17))
    assert list(rows["source"]) == ["adjudicated"]


def test_legacy_rows_kept(tmp_path):
    lab = tmp_path / "data" / "labels"
    lab.mkdir(parents=True)
    (lab / "labels.csv").write_text("site_id,label,date_checked,note\nold1,positive,2025-01-01,legacy\n")
    df = _import_gpkg()
    df.loc[0, ["iron_water", "labeller"]] = ["positive", "af"]
    rows = validation.batch_to_rows(df, _import_record(), date(2026, 12, 17))
    validation.append_labels(tmp_path, rows)
    text = (lab / "labels.csv").read_text().splitlines()
    assert text[0] == ",".join(validation.LABEL_COLUMNS)
    got = validation.read_labels(tmp_path)
    assert list(got["site_id"]) == ["old1", "s1"]
    assert got.loc[0, "flag_type"] == "" and got.loc[0, "note"] == "legacy"


def test_label_import_script_round_trip(tmp_path, capsys):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import label_import
    bdir = tmp_path / "data" / "labels" / "batches"
    bdir.mkdir(parents=True)
    df = _import_gpkg()
    df.loc[0, ["iron_water", "labeller"]] = ["positive", "af"]
    g = gpd.GeoDataFrame(df, geometry=[Point(-79.1, 40.1)] * len(df), crs=4326)
    g.to_file(bdir / "batch_007.gpkg", layer="sites", driver="GPKG")
    assert label_import.main([str(bdir / "batch_007.gpkg"), "--root", str(tmp_path)]) == 1
    assert "record" in capsys.readouterr().out.lower()
    (bdir / "batch_007.json").write_text(json.dumps(_import_record()))
    assert label_import.main([str(bdir / "batch_007.gpkg"), "--root", str(tmp_path)]) == 0
    assert len(validation.read_labels(tmp_path)) == 1


# ---- Task 6: label resolution, adjudication draw, site id check ----

RES_COLS = ["site_id", "flag_type", "final", "batch", "period_start", "period_end",
            "labeller_count", "labellers", "n_rows"]


def _res(rows):
    return validation.resolve_labels(_lab(rows)).set_index(["site_id", "flag_type"])


def test_conflict_detected():
    lab = _lab([("a", "iron_water", "positive", {"labeller": "AF"}),
                ("a", "iron_water", "negative", {"labeller": "BB", "batch": "002"})])
    res = validation.resolve_labels(lab)
    assert list(res.columns) == RES_COLS
    r = res.iloc[0]
    assert r["final"] == "conflict" and r["labeller_count"] == 2 and r["labellers"] == "AF,BB"
    assert r["batch"] == "002" and r["n_rows"] == 2
    con = validation.conflicts(lab)
    assert list(con["site_id"]) == ["a"]
    assert con.iloc[0]["previous"] == "AF:positive (batch 001); BB:negative (batch 002)"


def test_unclear_yields_to_definite():
    res = _res([("a", "iron_water", "unclear"), ("a", "iron_water", "negative", {"labeller": "BB"}),
                ("b", "iron_water", "unclear"), ("c", "iron_water", "positive"),
                ("c", "iron_water", "unclear", {"labeller": "BB"}),
                ("d", "iron_water", "positive"), ("d", "iron_water", "positive", {"labeller": "BB"})])
    assert res.loc[("a", "iron_water"), "final"] == "negative"
    assert res.loc[("b", "iron_water"), "final"] == "unclear"
    assert res.loc[("c", "iron_water"), "final"] == "positive"
    assert res.loc[("d", "iron_water"), "final"] == "positive"


def test_adjudicated_overrides():
    res = _res([("a", "iron_water", "positive"), ("a", "iron_water", "negative", {"labeller": "BB"}),
                ("a", "iron_water", "negative", {"source": "adjudicated", "batch": "003"}),
                ("b", "iron_water", "positive", {"source": "adjudicated"}),
                ("b", "iron_water", "negative", {"labeller": "BB"}),
                ("c", "iron_water", "positive", {"source": "adjudicated"}),
                ("c", "iron_water", "unclear", {"source": "adjudicated", "batch": "004"})])
    assert res.loc[("a", "iron_water"), "final"] == "negative"
    assert res.loc[("b", "iron_water"), "final"] == "positive"
    assert res.loc[("c", "iron_water"), "final"] == "unclear"


def test_resolve_ignores_unusable_and_duplicates():
    res = _res([("old", "", "positive"), ("x", "iron_water", "n/a"), ("x", "iron_water", ""),
                ("a", "iron_water", "positive"), ("a", "iron_water", "positive")])
    assert list(res.index) == [("a", "iron_water")]
    assert res.iloc[0]["n_rows"] == 1 and res.iloc[0]["labeller_count"] == 1
    empty = validation.resolve_labels(validation.empty_labels())
    assert list(empty.columns) == RES_COLS and empty.empty
    assert validation.conflicts(validation.empty_labels()).empty


def test_adjudicate_mode_draws_conflicts():
    lab = _lab([("a", "iron_water", "positive"), ("a", "iron_water", "negative", {"labeller": "BB", "batch": "002"}),
                ("b", "vegetation_loss", "positive"), ("b", "vegetation_loss", "positive", {"labeller": "BB"}),
                ("c", "vegetation_loss", "positive"), ("c", "vegetation_loss", "negative", {"labeller": "BB"})])
    snap = _snap(iron_water={"random": ["a"]})
    out = validation.draw_batch(snap, lab, 10, np.random.default_rng(1), mode="adjudicate")
    assert sorted(zip(out["site_id"], out["flag_type"], out["stratum"])) == [
        ("a", "iron_water", "random"), ("c", "vegetation_loss", "unknown")]
    assert not out["repeat"].any() and "previous" in out.columns
    assert out.set_index("site_id").loc["a", "previous"].startswith("AF:positive")
    out = validation.draw_batch(snap, lab, 10, np.random.default_rng(1), mode="adjudicate", valid_sites={"c"})
    assert list(out["site_id"]) == ["c"]
    out = validation.draw_batch(snap, lab, 1, np.random.default_rng(1), mode="adjudicate")
    assert len(out) == 1
    # stable schema in every mode
    assert "previous" in validation.draw_batch(snap, lab, 3, np.random.default_rng(1)).columns
    assert "previous" in validation.draw_batch(snap, lab, 3, np.random.default_rng(1), mode="review",
                                               reviewer="ZZ").columns


def test_batch_table_previous_column_only_for_adjudicate():
    drawn = pd.DataFrame({"site_id": ["w1", "w1"], "flag_type": ["iron_water", "vegetation_loss"],
                          "stratum": ["random", "random"], "repeat": [False, False],
                          "previous": ["AF:positive (batch 001); BB:negative (batch 002)", "AF:positive (batch 001)"]})
    periods = {("w1", "iron_water"): ("a", "b"), ("w1", "vegetation_loss"): ("a", "b")}
    plain = validation.batch_table(drawn, _meta_xy(), periods)
    assert "previous" not in plain.columns and len(plain.columns) == 19
    adj = validation.batch_table(drawn, _meta_xy(), periods, adjudicate=True)
    assert list(adj.columns)[-2:] == ["note", "previous"]
    assert adj.iloc[0]["previous"] == ("iron_water: AF:positive (batch 001); BB:negative (batch 002)"
                                       " || vegetation_loss: AF:positive (batch 001)")
    # validate and import ignore the extra column
    rec = {"mode": "adjudicate", "batch": "004", "pairs": [
        {"site_id": "w1", "flag_type": t, "period_start": "a", "period_end": "b"}
        for t in ("iron_water", "vegetation_loss")]}
    adj.loc[0, ["iron_water", "labeller"]] = ["positive", "af"]
    assert validation.validate_batch(adj, rec) == []
    assert list(validation.batch_to_rows(adj, rec, date(2026, 12, 17))["source"]) == ["adjudicated"]


def _rec(site, t, lon, lat, batch="001"):
    return {"batch": batch, "pairs": [{"site_id": site, "flag_type": t, "lon": lon, "lat": lat}]}


def _sites_ll(rows):
    return pd.DataFrame(rows, columns=["site_id", "lon", "lat"])


def test_moved_site_reported():
    resolved = validation.resolve_labels(_lab([("a", "iron_water", "positive"), ("b", "iron_water", "positive")]))
    recs = [{"batch": "001", "pairs": [
        {"site_id": "a", "flag_type": "iron_water", "lon": -79.0, "lat": 40.0},
        {"site_id": "b", "flag_type": "iron_water", "lon": -79.0, "lat": 40.0}]}]
    dlat = lambda m: 40.0 + m / 110540.0
    sites = _sites_ll([("a", -79.0, dlat(51)), ("b", -79.0, dlat(49))])
    out = validation.check_site_ids(resolved, recs, sites)
    assert list(out.columns) == ["site_id", "flag_type", "problem"]
    assert list(zip(out["site_id"], out["problem"])) == [("a", "moved")]


def test_missing_site_reported():
    resolved = validation.resolve_labels(_lab([("a", "iron_water", "positive"), ("gone", "iron_water", "positive")]))
    recs = [{"batch": "001", "pairs": [
        {"site_id": "a", "flag_type": "iron_water", "lon": -79.0, "lat": 40.0},
        {"site_id": "gone", "flag_type": "iron_water", "lon": -79.0, "lat": 40.0}]}]
    out = validation.check_site_ids(resolved, recs, _sites_ll([("a", -79.0, 40.0)]))
    assert list(zip(out["site_id"], out["problem"])) == [("gone", "missing")]
    # latest record wins; a pair with no record is not reported
    recs2 = [_rec("a", "iron_water", -70.0, 30.0, "001"), _rec("a", "iron_water", -79.0, 40.0, "002")]
    assert validation.check_site_ids(resolved[resolved["site_id"] == "a"], recs2,
                                     _sites_ll([("a", -79.0, 40.0)])).empty
    assert validation.check_site_ids(resolved, [], _sites_ll([("a", -79.0, 40.0)])["site_id"].to_frame()
                                     .assign(lon=-79.0, lat=40.0)).shape[0] == 1


def test_import_prints_site_id_check(tmp_path, capsys):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import label_import
    df = _import_gpkg()
    df.loc[0, ["iron_water", "labeller"]] = ["positive", "af"]
    rec = _import_record()
    code = label_import.import_batch(df, rec, tmp_path, sites_meta=_sites_ll([("zzz", -79.0, 40.0)]))
    out = capsys.readouterr().out
    assert code == 0 and "missing" in out


def test_repeat_needs_two_distinct_batches():
    snap = _snap(vegetation_loss={"random": _ids("n", 100) + ["a"]})
    one = _lab([("a", "vegetation_loss", "positive", {"date_checked": "2026-11-01"})] * 2)
    out = validation.draw_batch(snap, one, 30, np.random.default_rng(4), labeller="AF", today=TODAY)
    assert list(out[out["repeat"]]["site_id"]) == ["a"]   # two rows, one batch: still eligible
