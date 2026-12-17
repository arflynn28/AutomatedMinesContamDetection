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
