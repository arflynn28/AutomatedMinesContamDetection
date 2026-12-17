#!/usr/bin/env python3
"""
Sentinel-2 site metrics for Module 3 (watershed / AMD) and Module 5 (reclamation).

For every Sentinel-2 L2A acquisition day in a date range, the script:
  1. searches Microsoft Planetary Computer for scenes over the area,
  2. loads blue, green, red, NIR, SWIR1 and the scene classification (SCL)
     in 0.25-degree cells at 10 m,
  3. masks clouds, shadows, snow and no-data with SCL,
  4. computes per-site statistics for every site in the registry,
  5. writes one Parquet file per day and a text report with flags.

Per-site metrics (cloud-free pixels only):
  ndvi_mean        vegetation          (B08 - B04) / (B08 + B04)
  bsi_mean         bare soil           ((B11 + B04) - (B08 + B02)) / ((B11 + B04) + (B08 + B02))
  ndwi_mean        surface water       (B03 - B08) / (B03 + B08)
  iron_ratio_mean  iron oxide          B04 / B02
  iron_px_frac     share of pixels with NDVI < IRON_NDVI_MAX and B04/B02 above IRON_RATIO
  water_px_frac    share of pixels classed as water (SCL 6) or NDWI > 0
  valid_frac       cloud-free share of the site's pixels inside the scene

Usage:
  python s2_sites.py                                  # last 5 days, all of PA
  python s2_sites.py --start 2026-06-01 --end 2026-06-30
  python s2_sites.py --bbox -79.1 40.2 -78.6 40.6     # pilot area
  python s2_sites.py --types aml_feature aml_problem_area
  python s2_sites.py --report-only                    # rebuild report from saved data

Thresholds marked "uncalibrated" are starting values (see minewatch/config.py).
Calibrate them against known AMD discharges and reclaimed sites before trusting the flags.
"""

import argparse
import sys
from pathlib import Path

from minewatch import config, runlog


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None,
                    help="data root (default: MINEWATCH_ROOT or ~/minewatch)")
    ap.add_argument("--start", help="YYYY-MM-DD (default: 5 days ago)")
    ap.add_argument("--end", help="YYYY-MM-DD (default: today)")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"),
                    default=list(config.PA_BBOX))
    ap.add_argument("--types", nargs="+", help="site_type values to include (default: all)")
    ap.add_argument("--max-cloud", type=float, default=config.MAX_CLOUD)
    ap.add_argument("--force", action="store_true", help="reprocess days already done")
    ap.add_argument("--report-only", action="store_true")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    root = config.resolve_root(args.root)
    repo_dir = Path(__file__).resolve().parent.parent
    # Deferred so that importing this script does not require the geospatial stack.
    from minewatch import s2
    args.root_path = root
    with runlog.Run("s2_sites", {k: v for k, v in vars(args).items() if k != "root_path"},
                    root, repo_dir, log_path=root / "logs" / "s2.log") as run:
        run.summary = s2.run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
