"""Run manifest and healthchecks.io check-in for Minewatch scripts."""

import importlib.metadata
import json
import os
import platform
import subprocess
import traceback
from datetime import datetime, timezone
from pathlib import Path

import requests

from minewatch import config

PACKAGES = ["numpy", "pandas", "geopandas", "rasterio", "odc-stac", "pystac-client"]
PING_TIMEOUT = 10
FAIL_BODY_LINES = 50


def _now():
    return datetime.now(timezone.utc)


def _iso(moment):
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(repo_dir, *args):
    """Run git in repo_dir and return stripped stdout; raises on failure."""
    out = subprocess.run(["git", "-C", str(repo_dir), *args], check=True,
                         capture_output=True, text=True)
    return out.stdout.strip()


def _git_state(repo_dir):
    try:
        commit = _git(repo_dir, "rev-parse", "HEAD") or "unknown"
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = "unknown"
    try:
        dirty = bool(_git(repo_dir, "status", "--porcelain"))
    except (FileNotFoundError, subprocess.CalledProcessError):
        dirty = None
    return commit, dirty


def _package_versions():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


class Run:
    """Context manager that writes a run manifest and pings healthchecks.io.

    The caller fills `summary` inside the block. A ping failure never affects the run.
    """

    def __init__(self, script, args, root, repo_dir, log_path=None):
        self.script = script
        self.args = args
        self.root = Path(root)
        self.repo_dir = Path(repo_dir)
        self.log_path = Path(log_path) if log_path else None
        self.summary = {}
        self._start = None

    def _ping(self, suffix="", body=None):
        base = os.environ.get("HC_PING_URL")
        if not base:
            return
        url = base.rstrip("/") + suffix
        try:
            if body is None:
                r = requests.get(url, timeout=PING_TIMEOUT)
            else:
                r = requests.post(url, data=body, timeout=PING_TIMEOUT)
            status = getattr(r, "status_code", None)
            if isinstance(status, int) and status >= 400:
                print(f"warning: healthchecks ping {suffix or '/'} returned HTTP {status}")
        except Exception as exc:
            print(f"warning: healthchecks ping failed: {exc}")

    def _write_manifest(self, status):
        end = _now()
        commit, dirty = _git_state(self.repo_dir)
        manifest = {
            "script": self.script,
            "args": self.args,
            "start_utc": _iso(self._start),
            "end_utc": _iso(end),
            "status": status,
            "git_commit": commit,
            "git_dirty": dirty,
            "python": platform.python_version(),
            "packages": _package_versions(),
            "settings": config.settings_dict(),
            "summary": self.summary,
        }
        runs = self.root / "outputs" / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        path = runs / f"{self.script}_{end.strftime('%Y%m%dT%H%M%SZ')}.json"
        path.write_text(json.dumps(manifest, indent=2, default=str))
        return path

    def __enter__(self):
        self._start = _now()
        self._ping("/start")
        return self

    def _safe_manifest(self, status):
        try:
            self._write_manifest(status)
        except Exception as exc:
            print(f"warning: could not write run manifest: {exc}")

    def _log_tail(self):
        if self.log_path is None:
            return ""
        try:
            lines = self.log_path.read_text(errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(lines[-FAIL_BODY_LINES:])

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self._safe_manifest("ok")
            self._ping()
            return False
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        body = "\n".join(text.splitlines()[-FAIL_BODY_LINES:])
        log = self._log_tail()
        if log:
            body += "\n--- log tail ---\n" + log
        self._safe_manifest("failed")
        self._ping("/fail", body.encode("utf-8"))
        return False
