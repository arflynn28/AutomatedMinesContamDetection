import json
from pathlib import Path

from minewatch import config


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


def test_settings_dict_converts_collections():
    s = config.settings_dict()
    assert s["WATER_TYPES"] == sorted(config.WATER_TYPES)
    assert s["VALID_SCL"] == [4, 5, 6]
    assert s["PA_BBOX"] == [-80.53, 39.71, -74.68, 42.27]
    assert isinstance(s["SOURCES"][0], dict)
    assert s["EXTRA_FIELDS"]["flow_gpm"] == ["flow_gpm"]
    assert s["HEADERS"] == {"User-Agent": "minewatch-registry/0.1"}
    assert "resolve_root" not in s and "Path" not in s
