#!/usr/bin/env python3
"""
Draw one blind labelling batch for QGIS (validation set, spec 7.4, 7.5 and 7.12).

Writes data/labels/batches/batch_<NNN>.gpkg (what the labeller sees) and
batch_<NNN>.json (strata, groups, periods, seed; stays on the server).
Also writes data/labels/split.csv and, when absent, data/labels/strata.json.

Usage:
  python label_batch.py                       # next batch of LABEL_BATCH_SIZE pairs
  python label_batch.py --size 20 --seed 7
  python label_batch.py --labeller AF         # repeats come from this labeller only;
                                              # without it no repeats are drawn
  python label_batch.py --review-for AF       # pairs labelled by others, not yet by AF
  python label_batch.py --adjudicate          # pairs whose labels conflict
  python label_batch.py --resnapshot          # freeze new strata (starts a new sample)
"""

import argparse
import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

from minewatch import config, runlog


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None,
                    help="data root (default: MINEWATCH_ROOT or ~/minewatch)")
    ap.add_argument("--size", type=int, default=config.LABEL_BATCH_SIZE,
                    help="number of site and flag type pairs (default: %(default)s)")
    ap.add_argument("--seed", type=int, default=int(time.time()),
                    help="random seed (default: current time)")
    ap.add_argument("--labeller", default=None,
                    help="initials; repeats are drawn from this labeller's earlier labels, "
                         "and without this option no repeats are drawn")
    ap.add_argument("--review-for", default=None, metavar="INITIALS",
                    help="draw pairs labelled by others and not yet by these initials")
    ap.add_argument("--adjudicate", action="store_true",
                    help="draw pairs whose labels conflict (positive against negative)")
    ap.add_argument("--resnapshot", action="store_true",
                    help="rebuild data/labels/strata.json (starts a new sample)")
    return ap


def _check_args(args):
    """Normalise initials (spaces stripped, upper case; blank means absent) and reject
    incompatible options."""
    for name in ("labeller", "review_for"):
        value = (getattr(args, name) or "").strip().upper()
        setattr(args, name, value or None)
    if args.adjudicate and args.review_for:
        build_parser().error("--adjudicate and --review-for cannot be combined")


def _mode_messages(mode, labeller):
    """Notes printed before drawing."""
    if mode == "normal" and not labeller:
        return ["No --labeller given: no repeats drawn."]
    return []


def _latest_periods(labels):
    """Period of the most recent label row per pair, for repeat and review pairs."""
    out = {}
    if labels.empty:
        return out
    rows = labels[(labels["period_start"] != "") & (labels["period_end"] != "")]
    for r in rows.sort_values("date_checked", kind="stable").itertuples():
        out[(r.site_id, r.flag_type)] = (r.period_start, r.period_end)
    return out


def _run(args, root):
    import geopandas as gpd
    import numpy as np
    from minewatch import s2, validation

    reg_path = root / "data" / "registry" / "sites.parquet"
    if not reg_path.exists():
        print(f"No registry found at {reg_path}. Run build_registry.py first.")
        return 1, {}
    obs_dir = root / "outputs" / "s2" / "obs"
    hist = s2.load_history(obs_dir)
    if hist.empty:
        print(f"No Sentinel-2 observations found under {obs_dir}")
        return 1, {}

    sites = gpd.read_parquet(reg_path)
    sites_meta = s2.site_metadata(sites)
    labels = validation.read_labels(root)
    label_dir = root / "data" / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    split = validation.assign_split(sites)
    split.to_csv(label_dir / "split.csv", index=False)
    shares = split["group"].value_counts()
    print("Sites per group: " + ", ".join(f"{g} {int(shares.get(g, 0))}"
                                          for g in (*validation.GROUPS, "gap")))
    pairs = validation.eligible_pairs(validation.applicable_types(sites_meta), split, hist)
    for line in validation.split_summary(split, set(pairs["site_id"])):
        print(line)

    flags = validation.recompute_flags(hist, sites_meta)
    strata_path = label_dir / "strata.json"
    if strata_path.exists() and not args.resnapshot:
        snapshot = json.loads(strata_path.read_text())
    else:
        snapshot = validation.build_snapshot(pairs, flags, sites_meta)
        strata_path.write_text(json.dumps(snapshot, indent=2) + "\n")
        print(f"Wrote {strata_path} (snapshot {snapshot['snapshot_id']})")

    valid = set(sites_meta["site_id"])
    snapshot, skipped = validation.restrict_snapshot(snapshot, valid)
    if skipped:
        print(f"Skipped {skipped} snapshot entries whose site_id is not in the current registry. "
              "Consider --resnapshot.")
    for t in config.FLAG_TYPES:
        sizes = {s: len(ids) for s, ids in snapshot["strata"].get(t, {}).items()}
        print(f"Pool {t}: " + ", ".join(f"{s} {n}" for s, n in sizes.items()))
    rng = np.random.default_rng(args.seed)
    mode = "adjudicate" if args.adjudicate else "review" if args.review_for else "normal"
    if mode == "adjudicate" and validation.conflicts(labels).empty:
        print("No conflicting labels found. Nothing to adjudicate.")
        return 1, {}
    for line in _mode_messages(mode, args.labeller):
        print(line)
    before = validation.drawn_pairs(validation.load_records(label_dir / "batches"))
    drawn = validation.draw_batch(snapshot, labels, args.size, rng, mode=mode,
                                  reviewer=args.review_for, labeller=args.labeller,
                                  today=date.today(), valid_sites=valid, drawn_before=before)
    if drawn.empty:
        print("Nothing could be drawn: every pool is empty, already labelled or drawn in an earlier batch.")
        return 1, {}

    old = _latest_periods(labels)
    periods = {}
    for r in drawn.itertuples():
        key = (r.site_id, r.flag_type)
        if (r.repeat or mode in ("review", "adjudicate")) and key in old:
            periods[key] = old[key]
        else:
            periods[key] = validation.label_period(
                r.stratum, r.site_id, r.flag_type, flags, hist, rng)

    groups = dict(zip(split["site_id"], split["group"]))
    points = sites_meta.set_index("site_id")[["lon", "lat"]]
    table = validation.batch_table(drawn, sites_meta, periods, adjudicate=(mode == "adjudicate"))
    record = {
        "mode": mode,
        "seed": args.seed,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": runlog._git_state(Path(__file__).resolve().parent.parent)[0],
        "snapshot_id": snapshot["snapshot_id"],
        "labeller": args.labeller or args.review_for,
        "pairs": [{
            "site_id": r.site_id, "flag_type": r.flag_type, "stratum": r.stratum,
            "group": groups.get(r.site_id), "repeat": bool(r.repeat),
            "period_start": periods[(r.site_id, r.flag_type)][0],
            "period_end": periods[(r.site_id, r.flag_type)][1],
            "lon": float(points.loc[r.site_id, "lon"]),
            "lat": float(points.loc[r.site_id, "lat"]),
        } for r in drawn.itertuples()],
    }
    gpkg, jpath = validation.write_batch(root, table, sites, record)
    print(f"Drew {len(drawn)} pairs ({int(drawn['repeat'].sum())} repeats) on {len(table)} sites")
    print(f"Batch file: {gpkg}")
    print(f"Batch record: {jpath}")
    return 0, {"batch": gpkg.stem[len("batch_"):], "pairs": int(len(drawn)), "mode": mode}


def main(argv=None):
    args = build_parser().parse_args(argv)
    _check_args(args)
    root = config.resolve_root(args.root)
    repo_dir = Path(__file__).resolve().parent.parent
    code = 0
    with runlog.Run("label_batch", vars(args), root, repo_dir) as run:
        code, run.summary = _run(args, root)
    return code


if __name__ == "__main__":
    sys.exit(main())
