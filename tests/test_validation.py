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
