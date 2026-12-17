#!/usr/bin/env python3
"""
Import a returned labelling batch into labels.csv (validation set, spec 7.6).

Reads batch_<NNN>.gpkg and the batch record batch_<NNN>.json beside it. Every
problem is listed and nothing is written when any exists. Empty values are
skipped, so a partly labelled batch can be imported and the rest later.

Usage:
  python label_import.py data/labels/batches/batch_001.gpkg
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from minewatch import config, runlog


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="returned batch GeoPackage")
    ap.add_argument("--root", default=None,
                    help="data root (default: MINEWATCH_ROOT or ~/minewatch)")
    return ap


def import_batch(gpkg_df, record, root):
    """Validate and append; returns the exit code (0 written or nothing to write, 1 errors)."""
    return _import(gpkg_df, record, root)[0]


def _import(gpkg_df, record, root):
    from minewatch import validation

    batch = str(record.get("batch", ""))
    errors = validation.validate_batch(gpkg_df, record)
    if errors:
        for message in errors:
            print(message)
        print(f"{len(errors)} error(s). Nothing written.")
        return 1, {"batch": batch, "rows": 0, "errors": len(errors)}
    rows = validation.batch_to_rows(gpkg_df, record, date.today())
    if rows.empty:
        print("No labels found in the batch. Nothing written.")
        return 0, {"batch": batch, "rows": 0, "errors": 0}
    validation.append_labels(root, rows)
    print(f"Wrote {len(rows)} label rows for batch {batch}.")
    for (flag_type, label), n in rows.groupby(["flag_type", "label"]).size().items():
        print(f"  {flag_type} {label}: {n}")
    return 0, {"batch": batch, "rows": int(len(rows)), "errors": 0}


def _run(args, root):
    gpkg = Path(args.path)
    if not gpkg.exists():
        print(f"GeoPackage not found: {gpkg}")
        return 1, {}
    record_path = gpkg.with_suffix(".json")
    if not record_path.exists():
        print(f"Batch record not found: {record_path}. The record stays on the server "
              "beside the GeoPackage; import cannot run without it.")
        return 1, {}
    record = json.loads(record_path.read_text())
    import geopandas as gpd
    import pandas as pd

    gdf = gpd.read_file(gpkg, layer="sites")
    df = pd.DataFrame(gdf.drop(columns=gdf.geometry.name)).astype(object)
    return _import(df, record, root)


def main(argv=None):
    args = build_parser().parse_args(argv)
    root = config.resolve_root(args.root)
    repo_dir = Path(__file__).resolve().parent.parent
    code = 0
    with runlog.Run("label_import", vars(args), root, repo_dir) as run:
        code, run.summary = _run(args, root)
    return code


if __name__ == "__main__":
    sys.exit(main())
