"""Tests for minewatch.report (no network)."""

import pandas as pd
import requests

from minewatch.report import notify, write_report


def flag_rows(dates):
    return pd.DataFrame([{
        "site_id": "a1", "name": "Pit", "site_type": "aml_feature", "feature_type": "Refuse Pile",
        "problem": None, "flow_gpm": None, "near_water": False, "lon": -78.5, "lat": 40.4,
        "date": d, "flag": "iron_bare_surface", "value": 2.6, "baseline": 1.2} for d in dates])


def test_report_persistent_section(tmp_path):
    new_obs = pd.DataFrame({"n_valid": [35, 35]})
    text, path = write_report(tmp_path, ["2026-07-01", "2026-07-06"], new_obs,
                              flag_rows(["2026-07-01", "2026-07-06"]))
    assert "Persistent (flagged on >= 2 dates): 1" in text
    assert "(40.4, -78.5)" in text
    assert path.read_text() == text
    assert list(tmp_path.glob("s2_flags_*.csv"))


def test_report_no_days(tmp_path):
    flags = pd.DataFrame(columns=["flag"])
    text, path = write_report(tmp_path, [], pd.DataFrame(), flags)
    assert "Days processed: none" in text
    assert "Flags: 0" in text
    assert path.exists()
    assert not list(tmp_path.glob("s2_flags_*.csv"))


def test_notify_skipped_without_topic(monkeypatch):
    calls = []
    monkeypatch.delenv("NTFY_TOPIC", raising=False)
    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append((a, k)))
    notify("hello")
    assert calls == []


def test_notify_posts_with_topic(monkeypatch):
    calls = []
    monkeypatch.setenv("NTFY_TOPIC", "demo")
    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append((a, k)))
    notify("hello")
    assert calls[0][0] == ("https://ntfy.sh/demo",)
    assert calls[0][1]["data"] == b"hello"
