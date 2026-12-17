#!/usr/bin/env python3
"""
Score the Sentinel-2 flags against the validation labels (spec 7.7, 7.11, 7.12).

Reads data/labels/labels.csv, the batch records in data/labels/batches/, the frozen
strata in data/labels/strata.json and the saved observation history; flags are
recomputed with the current config. Writes outputs/validation/score_<UTC>.json and
.txt. The train and tune groups are scored; --test adds the test group and logs the
run in data/labels/test_log.csv.

Usage:
  python score_labels.py
  python score_labels.py --seed 3
  python score_labels.py --test       # scores the held-out test group (logged)
"""

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from minewatch import config, runlog

REPO_DIR = Path(__file__).resolve().parent.parent
TEST_LOG_COLUMNS = ("time_utc", "git_commit", "config_hash", "flag_type", "n_pairs",
                    "precision", "recall_weighted")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None,
                    help="data root (default: MINEWATCH_ROOT or ~/minewatch)")
    ap.add_argument("--test", action="store_true",
                    help="also score the test group; every such run is logged")
    ap.add_argument("--seed", type=int, default=0,
                    help="bootstrap seed (default: %(default)s)")
    return ap


def _fmt(value, digits=3):
    return "insufficient data" if value is None else f"{value:.{digits}f}"


def _metric_line(label, m):
    if m["value"] is None:
        return f"{label}: insufficient data"
    text = f"{label}: {_fmt(m['value'])}"
    if m["lo"] is not None:
        text += f" (95% interval {_fmt(m['lo'])} to {_fmt(m['hi'])})"
    if "n" in m:
        text += f", {m['k']} of {m['n']}"
    return text


def report_text(out):
    """Plain text report: one block per flag type and group, numbered lists."""
    lines = [f"Validation scores {out['time_utc']}",
             f"Snapshot: {out['snapshot_id'] or 'none'}", ""]
    lines.append(f"Progress against the target of {config.LABEL_TARGET} positive and "
                 f"{config.LABEL_TARGET} negative labels per flag type:")
    for i, (t, p) in enumerate(out["progress"].items(), 1):
        lines.append(f"{i}. {t}: positive {p['positive']}, negative {p['negative']}, "
                     f"unclear {p['unclear']}, conflict {p['conflict']}")
    lines += ["", "Pairs excluded from scoring:"]
    for i, (k, n) in enumerate(out["excluded"].items(), 1):
        lines.append(f"{i}. {k.replace('_', ' ')}: {n}")
    for group, per_type in out["results"].items():
        for t, r in per_type.items():
            lines += ["", f"Group {group}, {t}: positive {r['n_pos']}, negative {r['n_neg']}, "
                          f"weighted {r['n_weighted']}"]
            items = []
            for name, label in (("any", "any date"), ("persistent", "2 or more dates")):
                res = r[name]
                items.append(f"Predicted ({label}): {res['n_pred']}")
                items.append(_metric_line(f"Precision ({label})", res["precision"]))
                items.append(_metric_line(f"Precision weighted ({label})", res["precision_weighted"]))
                items.append(_metric_line(f"Recall weighted ({label})", res["recall_weighted"]))
                if "recall_agency" in res:
                    items.append(_metric_line(f"Recall agency ({label})", res["recall_agency"]))
            lines += [f"{i}. {text}" for i, text in enumerate(items, 1)]
    lines += ["", f"Persistence (share of flag dates followed by another within "
                  f"{config.PERSIST_DAYS} days):"]
    for i, (t, v) in enumerate(out["persistence"].items(), 1):
        lines.append(f"{i}. {t}: {_fmt(v) if v is not None else 'no flags'}")
    lines += ["", "Agreement:"]
    for i, (t, a) in enumerate(out["agreement"].items(), 1):
        lines.append(f"{i}. {t}: repeats {_fmt(a['repeat_agreement'])} on {a['repeat_n']}, "
                     f"kappa {_fmt(a['kappa'])} on {a['kappa_n']} pairs")
    lines += ["", f"Distance to the nearest labelled train site (within "
                  f"{config.DISTANCE_REPORT_M} m):"]
    for i, (g, d) in enumerate(out["distance"].items(), 1):
        median = "insufficient data" if d["median_m"] is None else f"{d['median_m']:.0f} m"
        lines.append(f"{i}. {g}: {d['n']} sites, share within {_fmt(d['share_within'])}, "
                     f"median {median}")
    return "\n".join(lines) + "\n"


def _append_test_log(root, out, stamp):
    path = Path(root) / "data" / "labels" / "test_log.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    config_hash = hashlib.sha256(
        json.dumps(config.settings_dict(), sort_keys=True).encode()).hexdigest()
    commit = runlog._git_state(REPO_DIR)[0]
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(TEST_LOG_COLUMNS)
        for t, r in out["results"]["test"].items():
            w.writerow([stamp, commit or "", config_hash, t, r["n_pos"] + r["n_neg"],
                        "" if r["any"]["precision"]["value"] is None else r["any"]["precision"]["value"],
                        "" if r["any"]["recall_weighted"]["value"] is None
                        else r["any"]["recall_weighted"]["value"]])
    return path


def report(root, labels, records, snapshot, split, sites_meta, flags, test=False, seed=0):
    """Score, print, write the JSON and text reports; returns (exit code, run summary)."""
    from minewatch import scoring

    root = Path(root)
    now = datetime.now(timezone.utc)
    if labels.empty:
        print(f"No labels found at {root / 'data' / 'labels' / 'labels.csv'}")
    if not snapshot:
        print(f"No strata snapshot at {root / 'data' / 'labels' / 'strata.json'}; "
              "weighted precision and recall are not available.")
    groups = ("train", "tune", "test") if test else ("train", "tune")
    out = scoring.score_all(labels, records, snapshot, split, sites_meta, flags,
                            groups=groups, seed=seed)
    out["time_utc"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    for t, p in out["progress"].items():
        print(f"Progress {t}: positive {p['positive']}/{p['target']}, "
              f"negative {p['negative']}/{p['target']}, unclear {p['unclear']}, "
              f"conflict {p['conflict']}")
    print("Excluded: " + ", ".join(f"{k.replace('_', ' ')} {n}" for k, n in out["excluded"].items()))
    for t, r in out["results"]["tune"].items():
        a = r["any"]
        print(f"Tune {t}: precision {_fmt(a['precision']['value'])}, "
              f"recall {_fmt(a['recall_weighted']['value'])}")

    out_dir = root / "outputs" / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"score_{now.strftime('%Y%m%dT%H%M%SZ')}"
    base.with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    base.with_suffix(".txt").write_text(report_text(out))
    print(f"Report: {base.with_suffix('.txt')}")
    if test:
        log = _append_test_log(root, out, out["time_utc"])
        print(f"WARNING: test group scored; this run is logged in {log}")
    summary = {t: {"precision": r["any"]["precision"]["value"],
                   "recall": r["any"]["recall_weighted"]["value"]}
               for t, r in out["results"]["tune"].items()}
    return 0, summary


def _run(args, root):
    reg_path = root / "data" / "registry" / "sites.parquet"
    if not reg_path.exists():
        print(f"No registry found at {reg_path}. Run build_registry.py first.")
        return 1, {}
    import geopandas as gpd
    from minewatch import s2, scoring, validation

    obs_dir = root / "outputs" / "s2" / "obs"
    hist = s2.load_history(obs_dir)
    if hist.empty:
        print(f"No Sentinel-2 observations found under {obs_dir}")
        return 1, {}
    sites = gpd.read_parquet(reg_path)
    sites_meta = s2.site_metadata(sites)
    label_dir = root / "data" / "labels"
    strata_path = label_dir / "strata.json"
    snapshot = json.loads(strata_path.read_text()) if strata_path.exists() else None
    records = scoring.load_records(label_dir / "batches")
    split = validation.assign_split(sites)
    flags = validation.recompute_flags(hist, sites_meta)
    return report(root, validation.read_labels(root), records, snapshot, split, sites_meta,
                  flags, test=args.test, seed=args.seed)


def main(argv=None):
    args = build_parser().parse_args(argv)
    root = config.resolve_root(args.root)
    code = 0
    with runlog.Run("score_labels", vars(args), root, REPO_DIR) as run:
        code, run.summary = _run(args, root)
    return code


if __name__ == "__main__":
    sys.exit(main())
