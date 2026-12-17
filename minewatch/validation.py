"""Validation set tools: geographic split, strata, batches, labels, scoring.

Geospatial imports stay inside functions so the module loads without them.
"""

import hashlib
import math
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from . import config
from .flags import build_flags, iron_category

GROUPS = ("train", "tune", "test")


def block_and_group(x, y):
    """Return (block id, group) for a point in EPSG:5070 metres.

    Block indices use floor division by SPLIT_BLOCK_M. A point closer than
    SPLIT_GAP_M to any edge of its own block is in group "gap". Otherwise the
    group comes from a hash of the seed and block id, so it depends on
    nothing but the block.
    """
    size = config.SPLIT_BLOCK_M
    bx = math.floor(x / size)
    by = math.floor(y / size)
    block = f"{bx}_{by}"
    edge = min(x - bx * size, (bx + 1) * size - x,
               y - by * size, (by + 1) * size - y)
    if edge < config.SPLIT_GAP_M:
        return block, "gap"
    digest = hashlib.sha256(f"{config.SPLIT_SEED}:{bx}:{by}".encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    limit = 0
    for name, share in zip(GROUPS, config.SPLIT_SHARES):
        limit += share
        if bucket < limit:
            return block, name
    return block, GROUPS[-1]


def assign_split(sites):
    """Return a DataFrame (site_id, block, group) for a GeoDataFrame in EPSG:4326.

    Each site is placed by its representative point projected to EPSG:5070.
    """
    import pandas as pd

    points = sites.geometry.representative_point()
    points = points.to_crs(5070)
    rows = [block_and_group(p.x, p.y) for p in points]
    return pd.DataFrame({
        "site_id": list(sites["site_id"]),
        "block": [r[0] for r in rows],
        "group": [r[1] for r in rows],
    })


STRATA = ("flagged", "agency", "random")
AML_TYPES = ("aml_feature", "aml_problem_area")


def recompute_flags(hist, sites_meta):
    """Flags from the full history with the current config, as s2_sites.py --report-only builds them."""
    if hist.empty:
        return build_flags(pd.DataFrame(), pd.DataFrame(), sites_meta)
    return build_flags(hist, hist, sites_meta)


def applicable_types(sites_meta):
    """Return (site_id, flag_type): vegetation_loss for every site, plus the iron category for AML sites."""
    ids = sites_meta["site_id"]
    veg = pd.DataFrame({"site_id": ids, "flag_type": "vegetation_loss"})
    aml = sites_meta[sites_meta["site_type"].isin(AML_TYPES)]
    if aml.empty:
        iron = pd.DataFrame({"site_id": pd.Series(dtype=object), "flag_type": pd.Series(dtype=object)})
    else:
        flow = aml["flow_gpm"] if "flow_gpm" in aml.columns else pd.Series(0, index=aml.index)
        near = aml["near_water"] if "near_water" in aml.columns else pd.Series(False, index=aml.index)
        iron = pd.DataFrame({
            "site_id": aml["site_id"],
            "flag_type": iron_category(aml["feature_type"], flow, near)})
    return pd.concat([veg, iron], ignore_index=True)


def eligible_pairs(applicable, split, hist):
    """Return (site_id, flag_type, group) for sites outside the gap with at least one usable observation."""
    observed = set(hist.loc[hist["n_valid"] >= config.MIN_VALID_PX, "site_id"]) if not hist.empty else set()
    m = applicable.merge(split[["site_id", "group"]], on="site_id", how="inner")
    m = m[(m["group"] != "gap") & m["site_id"].isin(observed)]
    return m[["site_id", "flag_type", "group"]].reset_index(drop=True)


def build_snapshot(pairs, flags, sites_meta, now=None):
    """Freeze strata: {flag_type: {stratum: sorted site ids}} with priority flagged, agency, random."""
    now = now or datetime.now(timezone.utc)
    flagged = set(zip(flags["site_id"], flags["flag"])) if not flags.empty else set()
    meta = sites_meta.set_index("site_id")
    ftype = meta["feature_type"] if "feature_type" in meta.columns else pd.Series(dtype=object)
    flow = (pd.to_numeric(meta["flow_gpm"], errors="coerce").fillna(0)
            if "flow_gpm" in meta.columns else pd.Series(dtype=float))
    strata = {t: {s: [] for s in STRATA} for t in config.FLAG_TYPES}
    for site_id, flag_type in zip(pairs["site_id"], pairs["flag_type"]):
        if (site_id, flag_type) in flagged:
            stratum = "flagged"
        elif (flag_type == "iron_water" and ftype.get(site_id) == "Impacted Water Source"
              and flow.get(site_id, 0) > 0):
            stratum = "agency"
        else:
            stratum = "random"
        strata[flag_type][stratum].append(site_id)
    for per_type in strata.values():
        for ids in per_type.values():
            ids.sort()
    return {"snapshot_id": now.strftime("%Y%m%dT%H%M%SZ"),
            "created_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "strata": strata}


def label_period(stratum, site_id, flag_type, flags, hist, rng):
    """Return (start, end) ISO dates of a 365-day period (half-open) for one pair, per spec 7.10."""
    dates = pd.to_datetime(hist["date"])
    lo, hi = dates.min().date(), dates.max().date()
    length = timedelta(days=config.LABEL_PERIOD_DAYS)
    if hi - lo < length:
        return lo.isoformat(), hi.isoformat()
    centre = None
    if stratum == "flagged" and not flags.empty:
        own = flags[(flags["site_id"] == site_id) & (flags["flag"] == flag_type)]
        if not own.empty:
            centre = pd.to_datetime(own["date"]).min().date()
    if centre is None:
        ok = sorted(set(hist.loc[(hist["site_id"] == site_id)
                                 & (hist["n_valid"] >= config.MIN_VALID_PX), "date"]))
        centre = date.fromisoformat(str(rng.choice(ok))[:10])
    start = centre - timedelta(days=config.LABEL_PERIOD_DAYS // 2)
    if start < lo:
        start = lo
    if start + length > hi:
        start = max(lo, hi - length)
    return start.isoformat(), (start + length).isoformat()
