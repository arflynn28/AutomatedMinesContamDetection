"""Tests for minewatch.geo.

test_utm_zone needs no geospatial libraries. The other tests skip when
shapely or geopandas is missing and run on the server.
"""

import math

import pytest

from minewatch.geo import make_cells, near_water_flags, prepare_sites, utm_epsg

UTM = 32617          # WGS 84 / UTM zone 17N
X0, Y0 = 500000.0, 4500000.0


def test_utm_zone():
    assert utm_epsg(-79.0, 40.4) == 32617 and utm_epsg(-77.9, 40.4) == 32618


def test_cells_cover_bbox():
    pytest.importorskip("shapely")
    from shapely.ops import unary_union

    bbox = (-79.1, 40.2, -78.6, 40.6)
    cells = make_cells(bbox)
    assert len(cells) == 4
    assert unary_union(cells).bounds == pytest.approx(bbox, abs=1e-9)


def test_point_buffered_30m():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point

    sites = gpd.GeoDataFrame({"site_id": ["a"]}, geometry=[Point(X0, Y0)], crs=UTM)
    out = prepare_sites(sites, UTM)
    assert out.geometry.iloc[0].area == pytest.approx(math.pi * 30 ** 2, rel=0.01)


def test_small_polygon_buffered():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    sites = gpd.GeoDataFrame({"site_id": ["a"]},
                             geometry=[box(X0, Y0, X0 + 10, Y0 + 10)], crs=UTM)
    assert sites.geometry.iloc[0].area == pytest.approx(100)
    out = prepare_sites(sites, UTM)
    assert out.geometry.iloc[0].area > 400


def test_near_water_within_250m():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point, box

    sites = gpd.GeoDataFrame(
        {
            "site_id": ["discharge", "entry_a", "entry_b", "boundary"],
            "feature_type": ["Impacted Water Source", "Entry Point/Opening",
                             "Entry Point/Opening", None],
            "source": ["aml_points", "aml_points", "aml_points", "aml_sites"],
        },
        geometry=[
            Point(X0, Y0),
            Point(X0 + 150, Y0),
            Point(X0 + 400, Y0),
            box(X0, Y0 + 100, X0 + 20, Y0 + 120),
        ],
        crs=UTM,
    ).to_crs(4326)

    flags = near_water_flags(sites)
    assert flags.tolist() == [False, True, False, False]
