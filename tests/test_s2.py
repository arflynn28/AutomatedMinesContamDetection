import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from minewatch import runlog, s2

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "s2_sites.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("s2_sites_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _items(*baselines):
    return [SimpleNamespace(properties={"s2:processing_baseline": b} if b is not None else {})
            for b in baselines]


def test_offset_new_baseline():
    assert s2.baseline_offset(_items("05.11", "05.11")) == -1000


def test_offset_old_baseline():
    assert s2.baseline_offset(_items("03.01", "03.01")) == 0


def test_offset_missing():
    assert s2.baseline_offset(_items(None, None)) == -1000


def test_cli_options():
    ap = _load_script().build_parser()
    args = ap.parse_args(["--root", "/tmp/x", "--start", "2026-06-01", "--end", "2026-06-30",
                          "--bbox", "-79.1", "40.2", "-78.6", "40.6",
                          "--types", "aml_feature", "aml_problem_area",
                          "--max-cloud", "50", "--force", "--report-only"])
    assert args.root == "/tmp/x"
    assert (args.start, args.end) == ("2026-06-01", "2026-06-30")
    assert args.bbox == [-79.1, 40.2, -78.6, 40.6]
    assert args.types == ["aml_feature", "aml_problem_area"]
    assert args.max_cloud == 50
    assert args.force and args.report_only
    defaults = ap.parse_args([])
    assert defaults.root is None and defaults.max_cloud == 70
    assert not defaults.force and not defaults.report_only


def test_run_with_no_scenes(monkeypatch, tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point

    base = "https://hc.invalid/ping/abc"
    monkeypatch.setenv("HC_PING_URL", base)
    monkeypatch.delenv("NTFY_TOPIC", raising=False)
    gets, posts = [], []
    monkeypatch.setattr(runlog.requests, "get", lambda url, **kw: gets.append(url))
    monkeypatch.setattr(runlog.requests, "post",
                        lambda url, data=None, **kw: posts.append(url))
    reg = tmp_path / "data" / "registry"
    reg.mkdir(parents=True)
    sites = gpd.GeoDataFrame(
        {"site_id": ["a", "b", "c"], "source": ["aml_sites"] * 3,
         "name": ["A", "B", "C"], "site_type": ["aml_feature"] * 3,
         "status": ["open"] * 3},
        geometry=[Point(-78.9, 40.4), Point(-78.8, 40.45), Point(-78.85, 40.35)],
        crs="EPSG:4326")
    sites.to_parquet(reg / "sites.parquet")
    monkeypatch.setattr(s2, "search_items", lambda *a, **k: [])

    rc = _load_script().main(["--root", str(tmp_path)])

    assert rc == 0
    reports = list((tmp_path / "outputs" / "s2" / "reports").glob("s2_report_*.txt"))
    assert len(reports) == 1
    assert "Days processed: none" in reports[0].read_text()
    manifests = list((tmp_path / "outputs" / "runs").glob("*.json"))
    assert len(manifests) == 1
    data = json.loads(manifests[0].read_text())
    assert data["status"] == "ok"
    assert data["summary"] == {"days": [], "scenes": 0, "obs_rows": 0, "flags": {}}
    assert gets == [base + "/start", base]
    assert posts == []
    assert not any(u.endswith("/fail") for u in gets + posts)


def test_site_metadata_columns():
    gpd = pytest.importorskip("geopandas")
    shapely_geometry = pytest.importorskip("shapely.geometry")
    sites = gpd.GeoDataFrame(
        {"site_id": ["a", "b"], "source": ["aml_points"] * 2, "name": ["A", "B"],
         "site_type": ["aml_feature"] * 2, "status": ["abandoned"] * 2,
         "feature_type": ["Structure", "Refuse Pile"], "problem": ["x", "y"],
         "flow_gpm": [0.0, 5.0]},
        geometry=[shapely_geometry.Point(-80.0, 39.0), shapely_geometry.Point(-80.1, 39.1)],
        crs="EPSG:4326")
    meta = s2.site_metadata(sites)
    assert list(meta.columns) == ["site_id", "source", "name", "site_type", "status",
                                  "feature_type", "problem", "flow_gpm",
                                  "near_water", "lon", "lat"]
    assert len(meta) == 2
