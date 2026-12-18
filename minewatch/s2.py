"""Sentinel-2 processing: STAC search, cell loading, per-day site statistics, run driver."""

import gc
import json
import os
import time
from datetime import date, timedelta

# Memory limits for an 8 GB machine: small GDAL block cache, fewer malloc arenas.
os.environ.setdefault("GDAL_CACHEMAX", "256")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from minewatch import config  # noqa: E402
from minewatch.flags import build_flags  # noqa: E402
from minewatch.geo import (make_cells, near_water_flags, prepare_sites,  # noqa: E402
                           rasterize_groups, transform_from_coords, utm_epsg)
from minewatch.indices import compute_indices, finalize, zonal_sums  # noqa: E402
from minewatch.report import notify, write_report  # noqa: E402


def search_items(bbox, start, end, max_cloud):
    import pystac_client
    cat = pystac_client.Client.open(config.STAC_URL)
    search = cat.search(
        collections=[config.COLLECTION],
        bbox=bbox,
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    return list(search.items())


def baseline_offset(items):
    """-1000 DN for processing baseline 04.00 and later, else 0."""
    vals = []
    for it in items:
        pb = it.properties.get("s2:processing_baseline")
        try:
            vals.append(float(pb))
        except (TypeError, ValueError):
            pass
    if not vals:
        return -1000  # all current data is baseline >= 04.00
    return -1000 if np.median(vals) >= 4.0 else 0


def load_cell(items, cell, epsg):
    import planetary_computer
    from odc.stac import load as odc_load
    signed = [planetary_computer.sign(it) for it in items]
    ds = odc_load(
        signed, bands=config.BANDS, bbox=cell.bounds, crs=f"EPSG:{epsg}",
        resolution=config.RESOLUTION, groupby="solar_day", pool=config.LOAD_THREADS,
        fail_on_error=False,
    )
    return ds


def process_day(day, items, sites, cells, sindex):
    from shapely.geometry import shape as shp
    footprints = [shp(it.geometry) for it in items]
    offset = baseline_offset(items)
    rows = []
    for ci, cell in enumerate(cells):
        if not any(fp.intersects(cell) for fp in footprints):
            continue
        hit = sindex.query(cell, predicate="intersects")
        if len(hit) == 0:
            continue
        cell_items = [it for it, fp in zip(items, footprints) if fp.intersects(cell)]
        c = cell.centroid
        epsg = utm_epsg(c.x, c.y)
        try:
            ds = load_cell(cell_items, cell, epsg)
        except Exception as exc:  # noqa: BLE001
            print(f"    cell {ci}: load failed ({exc})")
            continue
        if ds.sizes.get("x", 0) < 2 or ds.sizes.get("y", 0) < 2:
            continue
        transform = transform_from_coords(ds)
        shape = (ds.sizes["y"], ds.sizes["x"])
        sub = prepare_sites(sites.iloc[hit], epsg)
        groups = rasterize_groups(sub, shape, transform)
        if not groups:
            continue
        for t in range(ds.sizes["time"]):
            def refl(b):
                dn = ds[b].isel(time=t).values.astype("float32")
                dn[dn == 0] = np.nan
                return (dn + offset) / 10000.0
            scl = ds["SCL"].isel(time=t).values
            idx = compute_indices(refl("B02"), refl("B03"), refl("B04"),
                                  refl("B08"), refl("B11"), scl)
            for site_ids, lab in groups:
                z = zonal_sums(lab, idx, len(site_ids))
                df = pd.DataFrame(z)
                df.insert(0, "site_id", site_ids)
                df.insert(1, "date", str(day))
                rows.append(df[df["n_scene"] > 0])
            del idx, scl
        del ds, groups, sub
        gc.collect()
        print(f"    cell {ci}: {len(hit)} sites", flush=True)
    if not rows:
        return pd.DataFrame()
    return finalize(pd.concat(rows, ignore_index=True))


def load_history(obs_dir):
    files = sorted(obs_dir.glob("s2_obs_*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def site_metadata(sites):
    """Site attributes used by the flag logic, plus near_water and rounded lon/lat."""
    meta_cols = [c for c in ["site_id", "source", "name", "site_type", "status",
                             "feature_type", "problem", "flow_gpm"] if c in sites.columns]
    sites_meta = pd.DataFrame(sites[meta_cols])
    sites_meta["near_water"] = near_water_flags(sites).values
    rp = sites.geometry.representative_point()
    sites_meta["lon"] = rp.x.round(6).values
    sites_meta["lat"] = rp.y.round(6).values
    return sites_meta


def _flags_for(new_obs, hist, sites_meta):
    """build_flags, but an empty history yields an empty flags frame without touching it."""
    if hist.empty:
        return build_flags(pd.DataFrame(), pd.DataFrame(), sites_meta)
    return build_flags(new_obs, hist, sites_meta)


def _summary(days_done, items_count, new_obs, flags):
    counts = {} if flags.empty else {str(k): int(v) for k, v in flags["flag"].value_counts().items()}
    return {"days": list(days_done), "scenes": int(items_count),
            "obs_rows": int(len(new_obs)), "flags": counts}


def run(args):
    """Process Sentinel-2 days and write the report. Returns the run summary dict."""
    import geopandas as gpd

    root = args.root_path
    obs_dir = root / "outputs" / "s2" / "obs"
    report_dir = root / "outputs" / "s2" / "reports"
    state_path = root / "data" / "state" / "s2_days_done.json"
    for p in (obs_dir, report_dir, state_path.parent):
        p.mkdir(parents=True, exist_ok=True)

    sites = gpd.read_parquet(root / "data" / "registry" / "sites.parquet")
    if args.types:
        sites = sites[sites["site_type"].isin(args.types)]
    sites = sites.cx[args.bbox[0]:args.bbox[2], args.bbox[1]:args.bbox[3]].reset_index(drop=True)
    sites_meta = site_metadata(sites)
    print(f"Sites in area: {len(sites)}")

    done = set(json.loads(state_path.read_text())) if state_path.exists() else set()
    hist = load_history(obs_dir)

    if args.report_only:
        new_obs = hist
        days_done = sorted(hist["date"].unique()) if not hist.empty else []
        flags = _flags_for(new_obs, hist, sites_meta)
        text, path = write_report(report_dir, days_done, new_obs, flags)
        print(text)
        return _summary(days_done, 0, new_obs, flags)

    end = date.fromisoformat(args.end) if args.end else date.today()
    start = date.fromisoformat(args.start) if args.start else end - timedelta(days=5)
    t0 = time.time()
    items = search_items(tuple(args.bbox), start.isoformat(), end.isoformat(), args.max_cloud)
    print(f"Scenes found: {len(items)} ({start} to {end}, cloud < {args.max_cloud}%)")

    by_day = {}
    for it in items:
        d = it.datetime.date().isoformat()
        by_day.setdefault(d, []).append(it)

    cells = make_cells(tuple(args.bbox))
    sindex = sites.sindex
    new_frames, days_done = [], []
    for d in sorted(by_day):
        if d in done and not args.force:
            print(f"[{d}] already processed, skipping")
            continue
        print(f"[{d}] {len(by_day[d])} scenes", flush=True)
        obs = process_day(d, by_day[d], sites, cells, sindex)
        if not obs.empty:
            obs.to_parquet(obs_dir / f"s2_obs_{d}.parquet", index=False)
            new_frames.append(obs)
            print(f"    {len(obs)} site observations saved", flush=True)
        done.add(d)
        days_done.append(d)
        state_path.write_text(json.dumps(sorted(done)))

    new_obs = pd.concat(new_frames, ignore_index=True) if new_frames else pd.DataFrame()
    hist = load_history(obs_dir)
    flags = _flags_for(new_obs, hist, sites_meta)
    text, path = write_report(report_dir, days_done, new_obs, flags)
    print("\n" + text)
    print(f"\nReport: {path}")
    print(f"Run time: {(time.time() - t0) / 60:.1f} min")
    notify(text)
    return _summary(days_done, len(items), new_obs, flags)
