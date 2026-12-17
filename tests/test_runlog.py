import json
import subprocess

import pytest
import requests

from minewatch import runlog


@pytest.fixture(autouse=True)
def no_ping_url(monkeypatch):
    monkeypatch.delenv("HC_PING_URL", raising=False)


def _manifest(root):
    files = list((root / "outputs" / "runs").glob("*.json"))
    assert len(files) == 1
    return files[0], json.loads(files[0].read_text())


def test_manifest_written(tmp_path):
    with runlog.Run("demo", {"a": 1}, tmp_path, tmp_path) as run:
        run.summary = {"n": 3}
    path, data = _manifest(tmp_path)
    assert path.name.startswith("demo_") and path.name.endswith("Z.json")
    assert set(data) == {"script", "args", "start_utc", "end_utc", "status", "git_commit",
                         "git_dirty", "python", "packages", "settings", "summary"}
    assert data["status"] == "ok"
    assert data["script"] == "demo"
    assert data["args"] == {"a": 1}
    assert data["summary"] == {"n": 3}
    assert data["settings"]["IRON_RATIO"] == 1.5
    assert data["start_utc"].endswith("Z") and data["end_utc"].endswith("Z")
    assert "numpy" in data["packages"]


def test_manifest_on_failure(tmp_path):
    with pytest.raises(ValueError):
        with runlog.Run("demo", {}, tmp_path, tmp_path):
            raise ValueError("boom")
    _, data = _manifest(tmp_path)
    assert data["status"] == "failed"


def test_pings_sequence(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setenv("HC_PING_URL", "https://hc.example/ping/abc")
    monkeypatch.setattr(runlog.requests, "get", lambda url, **kw: calls.append(url))
    monkeypatch.setattr(runlog.requests, "post", lambda url, **kw: calls.append(url))
    with runlog.Run("demo", {}, tmp_path, tmp_path):
        pass
    assert calls == ["https://hc.example/ping/abc/start", "https://hc.example/ping/abc"]


def test_fail_ping(monkeypatch, tmp_path):
    posts = []
    monkeypatch.setenv("HC_PING_URL", "https://hc.example/ping/abc")
    monkeypatch.setattr(runlog.requests, "get", lambda url, **kw: None)
    monkeypatch.setattr(runlog.requests, "post",
                        lambda url, **kw: posts.append((url, kw.get("data"))))
    with pytest.raises(ValueError):
        with runlog.Run("demo", {}, tmp_path, tmp_path):
            raise ValueError("boom")
    assert len(posts) == 1
    assert posts[0][0] == "https://hc.example/ping/abc/fail"
    assert "ValueError" in posts[0][1]


def test_no_ping_without_url(monkeypatch, tmp_path):
    def forbidden(*a, **k):
        raise AssertionError("requests must not be called")
    monkeypatch.setattr(runlog.requests, "get", forbidden)
    monkeypatch.setattr(runlog.requests, "post", forbidden)
    with runlog.Run("demo", {}, tmp_path, tmp_path):
        pass
    _, data = _manifest(tmp_path)
    assert data["status"] == "ok"


def test_ping_failure_is_swallowed(monkeypatch, tmp_path, capsys):
    def boom(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.setenv("HC_PING_URL", "https://hc.example/ping/abc")
    monkeypatch.setattr(runlog.requests, "get", boom)
    monkeypatch.setattr(runlog.requests, "post", boom)
    with runlog.Run("demo", {}, tmp_path, tmp_path):
        pass
    _, data = _manifest(tmp_path)
    assert data["status"] == "ok"
    assert "warning" in capsys.readouterr().out.lower()


def test_manifest_without_git(tmp_path):
    repo = tmp_path / "plain"
    repo.mkdir()
    with runlog.Run("demo", {}, tmp_path, repo):
        pass
    _, data = _manifest(tmp_path)
    assert data["git_commit"] == "unknown"
    assert data["git_dirty"] is None


def test_manifest_with_git_missing(monkeypatch, tmp_path):
    def nogit(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(runlog.subprocess, "run", nogit)
    with runlog.Run("demo", {}, tmp_path, tmp_path):
        pass
    _, data = _manifest(tmp_path)
    assert data["git_commit"] == "unknown"
    assert data["git_dirty"] is None
