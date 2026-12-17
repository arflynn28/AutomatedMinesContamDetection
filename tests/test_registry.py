"""Tests for minewatch.arcgis, minewatch.registry and scripts/build_registry.py.

The POST and command-line tests need no geospatial libraries. The to_sites
tests skip when geopandas is missing and run on the server.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from minewatch import arcgis, registry

URL = "https://example.invalid/rest/services/x/MapServer/0"


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeGeoDataFrame:
    """Stand-in for geopandas.GeoDataFrame when no features are returned."""

    def __init__(self, *args, **kwargs):
        self.attrs = {}


def install_fake_requests(monkeypatch):
    posts = []

    def fake_post(url, data=None, headers=None, timeout=None):
        posts.append((url, dict(data)))
        if data.get("returnIdsOnly") == "true":
            return FakeResponse({"objectIds": list(range(1, 601)),
                                 "objectIdFieldName": "OBJECTID"})
        return FakeResponse({"type": "FeatureCollection", "features": []})

    def fake_get(*args, **kwargs):
        pytest.fail("requests.get must not be used for /query")

    monkeypatch.setattr(arcgis.requests, "post", fake_post)
    monkeypatch.setattr(arcgis.requests, "get", fake_get)
    return posts


def test_queries_use_post(monkeypatch):
    posts = install_fake_requests(monkeypatch)
    # No features come back, so only the GeoDataFrame constructor is faked.
    fake_gpd = types.ModuleType("geopandas")
    fake_gpd.GeoDataFrame = FakeGeoDataFrame
    monkeypatch.setitem(sys.modules, "geopandas", fake_gpd)

    arcgis.download_layer(URL)

    feature_posts = [d for _, d in posts if d.get("f") == "geojson"]
    assert len(posts) == 4
    assert [len(d["objectIds"].split(",")) for d in feature_posts] == [250, 250, 100]
    assert all(url == f"{URL}/query" for url, _ in posts)


def test_ids_request_posted(monkeypatch):
    posts = install_fake_requests(monkeypatch)
    ids = arcgis.get_json(f"{URL}/query", {"where": "1=1", "returnIdsOnly": "true"}, post=True)
    assert len(posts) == 1
    assert posts[0][1]["returnIdsOnly"] == "true" and posts[0][1]["f"] == "json"
    assert ids["objectIds"][-1] == 600


def test_to_sites_maps_aml_fields():
    pytest.importorskip("geopandas")
    import geopandas as gpd
    from shapely.geometry import Point

    gdf = gpd.GeoDataFrame(
        {"OBJECTID": [1], "sf_name": ["Seep A"], "sf_type": ["Impacted Water Source"],
         "sf_probl_1": ["30 Mine Entry"], "sf_prior_1": ["P1"], "flow_gpm": ["12"]},
        geometry=[Point(-79.0, 40.0)], crs="EPSG:4326")
    src = {"key": "aml_points", "site_type": "aml_feature", "status": "abandoned"}
    out = registry.to_sites(gdf, src, "AML Inventory Point")
    row = out.iloc[0]
    assert row["name"] == "Seep A"
    assert row["feature_type"] == "Impacted Water Source"
    assert row["problem"] == "30 Mine Entry"
    assert row["priority"] == "P1"
    assert row["flow_gpm"] == 12.0


def test_to_sites_site_id_from_objectid():
    pytest.importorskip("geopandas")
    import geopandas as gpd
    from shapely.geometry import Point

    gdf = gpd.GeoDataFrame({"OBJECTID": [7]}, geometry=[Point(-79.0, 40.0)], crs="EPSG:4326")
    src = {"key": "aml_points", "site_type": "aml_feature", "status": "abandoned"}
    out = registry.to_sites(gdf, src, "AML Inventory Point")
    assert out["site_id"].tolist() == ["aml_points-7"]


def test_cli_options():
    path = Path(__file__).resolve().parent.parent / "scripts" / "build_registry.py"
    spec = importlib.util.spec_from_file_location("build_registry_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = mod.build_parser().parse_args(
        ["--root", "/x", "--list", "--only", "a", "b", "--rebuild"])
    assert args.root == "/x"
    assert args.list is True
    assert args.only == ["a", "b"]
    assert args.rebuild is True
