#!/usr/bin/env python3
"""
Build the Pennsylvania mine site registry.

Downloads public mining layers from PA DEP and PASDA ArcGIS REST services,
saves each layer as GeoParquet, and merges them into one `sites` table
(EPSG:4326) that every monitoring module reads.

Usage:
    python build_registry.py                # download all layers, build registry
    python build_registry.py --list         # list discovered layers only
    python build_registry.py --root ~/minewatch
    python build_registry.py --only longwall_panels ug_permits_historic
    python build_registry.py --rebuild      # no downloads; remap saved layers

Outputs (under <root>/data/registry/):
    layers/<key>.parquet   one file per source layer
    sites.parquet          merged registry
    sites.gpkg             same registry, for QGIS
"""

import argparse
import sys
from pathlib import Path

from minewatch import config, registry, runlog


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None,
                    help="data root (default: MINEWATCH_ROOT or ~/minewatch)")
    ap.add_argument("--list", action="store_true", help="only list discovered layers")
    ap.add_argument("--only", nargs="+", metavar="KEY",
                    help="download only these keys; reuse saved files for the rest")
    ap.add_argument("--rebuild", action="store_true",
                    help="download nothing; rebuild the registry from saved layer files")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.rebuild:
        args.only = []
    root = config.resolve_root(args.root)
    repo_dir = Path(__file__).resolve().parent.parent
    with runlog.Run("build_registry", vars(args), root, repo_dir) as run:
        summary = registry.build(root, list_only=args.list, only=args.only)
        run.summary = {"features": summary}
    if args.list:
        return 0
    return 0 if summary else 1


if __name__ == "__main__":
    sys.exit(main())
