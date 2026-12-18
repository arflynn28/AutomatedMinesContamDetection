"""Validation set tools: geographic split, strata, batches, labels, scoring.

Geospatial imports stay inside functions so the module loads without them.
"""

import hashlib
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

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


def split_summary(split, eligible_ids):
    """Text lines: blocks per group with shares (sites in the gap left out), and eligible
    sites as a share of all sites."""
    inner = split[split["group"] != "gap"].drop_duplicates("block")
    counts = {g: int((inner["group"] == g).sum()) for g in GROUPS}
    total = sum(counts.values())

    def pct(n, d):
        return f"{100.0 * n / d:.1f}%" if d else "0.0%"

    n_sites = int(split["site_id"].nunique())
    n_elig = len(set(split["site_id"]) & set(eligible_ids))
    return ["Blocks per group (gap sites left out): "
            + ", ".join(f"{g} {counts[g]} ({pct(counts[g], total)})" for g in GROUPS),
            f"Eligible sites: {n_elig} of {n_sites} ({pct(n_elig, n_sites)})"]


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


def _day(value):
    return date.fromisoformat(str(value)[:10])


def _decoy_centre(site_id, flag_type, flags, hist, rng):
    """Centre for a pair without its own flag (random and agency strata).

    A flag date of the same flag type, drawn at random from flags, is snapped to the
    site's nearest observed date with n_valid >= MIN_VALID_PX (ties: the earlier date),
    so decoy periods follow the timing of flagged periods. Without flags of that type a
    random observed date of the site is used.
    """
    ok = sorted(set(hist.loc[(hist["site_id"] == site_id)
                             & (hist["n_valid"] >= config.MIN_VALID_PX), "date"]))
    same = flags[flags["flag"] == flag_type] if not flags.empty else flags
    flag_days = sorted(pd.to_datetime(same["date"].astype(str).str[:10], errors="coerce")
                       .dropna().dt.date) if not same.empty else []
    if not flag_days:
        return _day(rng.choice(ok))
    target = flag_days[int(rng.integers(len(flag_days)))]
    observed = sorted({_day(d) for d in ok})
    return min(observed, key=lambda d: (abs((d - target).days), d))


def label_period(stratum, site_id, flag_type, flags, hist, rng):
    """Return (start, end) ISO dates of a 365-day period (half-open) for one pair, per spec 7.10.

    The newest history date hi is inside the history, so the period may end on hi + 1 day.
    Flagged pairs are centred on their first flag date; other pairs on _decoy_centre.
    """
    dates = pd.to_datetime(hist["date"])
    lo, hi = dates.min().date(), dates.max().date()
    stop = hi + timedelta(days=1)          # exclusive end of the history
    length = timedelta(days=config.LABEL_PERIOD_DAYS)
    if stop - lo < length:
        return lo.isoformat(), stop.isoformat()
    centre = None
    if stratum == "flagged" and not flags.empty:
        own = flags[(flags["site_id"] == site_id) & (flags["flag"] == flag_type)]
        if not own.empty:
            centre = pd.to_datetime(own["date"]).min().date()
    if centre is None:
        centre = _decoy_centre(site_id, flag_type, flags, hist, rng)
    start = centre - timedelta(days=config.LABEL_PERIOD_DAYS // 2)
    if start < lo:
        start = lo
    if start + length > stop:
        start = max(lo, stop - length)
    return start.isoformat(), (start + length).isoformat()


LABEL_COLUMNS = ("site_id", "flag_type", "label", "source", "date_checked", "labeller",
                 "batch", "period_start", "period_end", "note")
DEFINITE_LABELS = ("positive", "negative")
REAL_LABELS = ("positive", "negative", "unclear")
BATCH_COLUMNS = (
    "site_id", "name", "site_type", "feature_type", "problem", "lon", "lat",
    "iron_water", "iron_bare_surface", "iron_other", "vegetation_loss",
    "iron_water_period", "iron_bare_surface_period", "iron_other_period",
    "vegetation_loss_period", "google_earth", "labeller", "imagery", "note")
DRAWN_COLUMNS = ("site_id", "flag_type", "stratum", "repeat", "previous")


def empty_labels():
    return pd.DataFrame({c: pd.Series(dtype=object) for c in LABEL_COLUMNS})


def read_labels(root):
    """Read data/labels/labels.csv as strings; a missing file gives an empty frame."""
    path = Path(root) / "data" / "labels" / "labels.csv"
    if not path.exists():
        return empty_labels()
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in LABEL_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df.astype(object)


def _empty_drawn():
    return pd.DataFrame({"site_id": pd.Series(dtype=object), "flag_type": pd.Series(dtype=object),
                         "stratum": pd.Series(dtype=object), "repeat": pd.Series(dtype=bool),
                         "previous": pd.Series(dtype=object)})


def _drawn_frame(rows):
    if not rows:
        return _empty_drawn()
    rows = [tuple(r) + ("",) * (len(DRAWN_COLUMNS) - len(r)) for r in rows]
    df = pd.DataFrame(rows, columns=list(DRAWN_COLUMNS))
    df["site_id"] = df["site_id"].astype(object)
    df["flag_type"] = df["flag_type"].astype(object)
    df["stratum"] = df["stratum"].astype(object)
    df["repeat"] = df["repeat"].astype(bool)
    df["previous"] = df["previous"].astype(object)
    return df


def _stratum_lookup(snapshot):
    lookup = {}
    for flag_type, per_type in snapshot.get("strata", {}).items():
        for stratum, ids in per_type.items():
            for site_id in ids:
                lookup[(site_id, flag_type)] = stratum
    return lookup


def _repeat_candidates(labels, today, labeller):
    """Sorted (site_id, flag_type) pairs eligible for a repeat label."""
    if labels.empty:
        return []
    img = labels[(labels["source"] == "imagery") & labels["label"].isin(REAL_LABELS)]
    if labeller:
        img = img[img["labeller"].map(_initials) == _initials(labeller)]
    found = set()
    for (site_id, flag_type, _), grp in img.groupby(["site_id", "flag_type", "labeller"]):
        if grp["batch"].nunique() >= 2:      # already repeated in a later batch
            continue
        stamp = pd.to_datetime(grp["date_checked"].iloc[0], errors="coerce")
        if pd.isna(stamp):
            continue
        if (today - stamp.date()).days >= config.REPEAT_MIN_DAYS:
            found.add((site_id, flag_type))
    return sorted(found)


LATEST_KEY = ["site_id", "flag_type", "labeller", "batch", "source"]


def usable_labels(labels):
    """Rows with a flag type and a real label, keeping the last row per LATEST_KEY.

    labels.csv is append-only, so file order is time order: a label corrected within
    the same batch by the same labeller replaces the earlier copy.
    """
    use = labels[(labels["flag_type"] != "") & labels["label"].isin(REAL_LABELS)]
    return use.drop_duplicates(LATEST_KEY, keep="last")


RESOLVED_COLUMNS = ("site_id", "flag_type", "final", "batch", "period_start", "period_end",
                    "labeller_count", "labellers", "n_rows")


def resolve_labels(labels):
    """One row per (site_id, flag_type) with the resolved label (spec 7.12 items 4 and 5).

    Adjudicated rows override everything (latest wins); otherwise unclear yields to a
    definite label and positive against negative is a conflict.
    """
    cols = list(RESOLVED_COLUMNS)
    empty = pd.DataFrame({c: pd.Series(dtype="int64" if c in ("labeller_count", "n_rows") else object)
                          for c in cols})
    if labels is None or labels.empty:
        return empty
    use = usable_labels(labels)
    if use.empty:
        return empty
    rows = []
    for (site_id, flag_type), grp in use.groupby(["site_id", "flag_type"], sort=True):
        adj = grp[grp["source"] == "adjudicated"]
        if not adj.empty:
            final = adj["label"].iloc[-1]
        else:
            definite = set(grp["label"]) & set(DEFINITE_LABELS)
            final = "conflict" if len(definite) == 2 else (definite.pop() if definite else "unclear")
        names = sorted({n for n in grp["labeller"] if n})
        last = grp.iloc[-1]
        rows.append({"site_id": site_id, "flag_type": flag_type, "final": final,
                     "batch": last["batch"], "period_start": last["period_start"],
                     "period_end": last["period_end"], "labeller_count": len(names),
                     "labellers": ",".join(names), "n_rows": len(grp)})
    out = pd.DataFrame(rows, columns=cols)
    for c in cols:
        out[c] = out[c].astype("int64" if c in ("labeller_count", "n_rows") else object)
    return out


def conflicts(labels):
    """Pairs whose resolved label is conflict, with the earlier labels as text in `previous`."""
    res = resolve_labels(labels)
    res = res[res["final"] == "conflict"]
    cols = ["site_id", "flag_type", "previous"]
    if res.empty:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in cols})
    use = usable_labels(labels)
    out = []
    for r in res.itertuples():
        grp = use[(use["site_id"] == r.site_id) & (use["flag_type"] == r.flag_type)]
        text = "; ".join(f"{g.labeller}:{g.label} (batch {g.batch})" for g in grp.itertuples())
        out.append({"site_id": r.site_id, "flag_type": r.flag_type, "previous": text})
    return pd.DataFrame(out, columns=cols).astype(object)


def check_site_ids(resolved, records, sites_meta):
    """List pairs whose site_id left the registry or whose stored point moved over 50 m.

    records are batch record dicts; the latest record holding a pair supplies its stored
    point. Pairs without a stored point are not reported. Distances use an
    equirectangular approximation (metres), which is ample at 50 m.
    """
    stored = {}
    for rec in records:
        for p in rec.get("pairs", []):
            if "lon" in p and "lat" in p:
                stored[(p["site_id"], p["flag_type"])] = (float(p["lon"]), float(p["lat"]))
    now = sites_meta.drop_duplicates("site_id").set_index("site_id")
    problems = []
    for site_id, flag_type in zip(resolved["site_id"], resolved["flag_type"]):
        if site_id not in now.index:
            problems.append((site_id, flag_type, "missing"))
            continue
        if (site_id, flag_type) not in stored:
            continue
        lon0, lat0 = stored[(site_id, flag_type)]
        lon1, lat1 = float(now["lon"][site_id]), float(now["lat"][site_id])
        if equirect_m(lon0, lat0, lon1, lat1) > SITE_MOVE_M:
            problems.append((site_id, flag_type, "moved"))
    return pd.DataFrame(problems, columns=["site_id", "flag_type", "problem"]).astype(object)


SITE_MOVE_M = 50.0


def equirect_m(lon0, lat0, lon1, lat1):
    """Distance in metres by an equirectangular approximation; accepts scalars or numpy arrays."""
    import numpy as np

    dx = (np.asarray(lon1) - lon0) * np.cos(np.radians((np.asarray(lat1) + lat0) / 2)) * 111320.0
    dy = (np.asarray(lat1) - lat0) * 110540.0
    return np.hypot(dx, dy)


def load_records(batches_dir):
    """Batch record dicts from batch_<NNN>.json, oldest batch first."""
    batches_dir = Path(batches_dir)
    if not batches_dir.exists():
        return []
    found = []
    for p in batches_dir.glob("batch_*.json"):
        tail = p.stem[len("batch_"):]
        if tail.isdigit():
            found.append((int(tail), p))
    return [json.loads(p.read_text()) for _, p in sorted(found)]


def drawn_pairs(records):
    """(site_id, flag_type) pairs drawn as non-repeat pairs in any batch record.

    Normal draws skip them, so a batch drawn but not yet imported is not drawn again.
    """
    out = set()
    for rec in records:
        for p in rec.get("pairs", []):
            if not p.get("repeat", False):
                out.add((p["site_id"], p["flag_type"]))
    return out


def restrict_snapshot(snapshot, site_ids):
    """Drop snapshot ids absent from site_ids (a rebuilt registry). Returns (snapshot, n_dropped)."""
    keep = set(site_ids)
    dropped = 0
    strata = {}
    for flag_type, per_type in snapshot.get("strata", {}).items():
        strata[flag_type] = {}
        for stratum, ids in per_type.items():
            kept = [i for i in ids if i in keep]
            dropped += len(ids) - len(kept)
            strata[flag_type][stratum] = kept
    return dict(snapshot, strata=strata), dropped


def _initials(value):
    return (value or "").strip().upper()


def draw_batch(snapshot, labels, size, rng, mode="normal", reviewer=None,
               labeller=None, today=None, valid_sites=None, drawn_before=None):
    """Draw (site_id, flag_type) pairs for one batch; size counts pairs. See spec 7.4 and 7.12.

    Repeats are drawn only when labeller is given. valid_sites, when given, limits
    repeat and review candidates to sites still present in the registry. drawn_before
    (see drawn_pairs) holds pairs of earlier batches, imported or not; normal mode does
    not draw them as new pairs. Initials are compared without case or surrounding spaces.
    """
    today = today or date.today()
    lookup = _stratum_lookup(snapshot)
    if mode == "review":
        if not _initials(reviewer):
            raise ValueError("review mode needs a reviewer")
        return _draw_review(lookup, labels, size, rng, reviewer, valid_sites)
    if mode == "adjudicate":
        return _draw_adjudicate(lookup, labels, size, rng, valid_sites)
    if mode != "normal":
        raise ValueError(f"unknown mode: {mode}")

    strata = snapshot.get("strata", {})
    # Label counts and deficits per type.
    deficit = {}
    for t in config.FLAG_TYPES:
        own = labels[labels["flag_type"] == t] if not labels.empty else labels
        pos = int((own["label"] == "positive").sum()) if not own.empty else 0
        neg = int((own["label"] == "negative").sum()) if not own.empty else 0
        deficit[t] = max(0, config.LABEL_TARGET - min(pos, neg))
    order = sorted(config.FLAG_TYPES, key=lambda t: (-deficit[t], config.FLAG_TYPES.index(t)))

    rows = []
    taken = set()

    # Repeats.
    n_repeat = int(size * config.REPEAT_SHARE + 1e-9) if labeller else 0
    cands = _repeat_candidates(labels, today, labeller) if n_repeat else []
    if valid_sites is not None:
        cands = [c for c in cands if c[0] in valid_sites]
    if n_repeat and cands:
        for i in rng.permutation(len(cands))[:n_repeat]:
            site_id, flag_type = cands[int(i)]
            rows.append((site_id, flag_type, lookup.get((site_id, flag_type), "unknown"), True))
            taken.add((site_id, flag_type))

    # New draws.
    before = set(drawn_before or ())
    pools = {}
    for t in order:
        labelled = set(labels.loc[labels["flag_type"] == t, "site_id"]) if not labels.empty else set()
        for s in STRATA:
            ids = [i for i in strata.get(t, {}).get(s, [])
                   if i not in labelled and (i, t) not in taken and (i, t) not in before]
            ids = sorted(ids)
            pools[(t, s)] = [ids[int(k)] for k in rng.permutation(len(ids))]
    drawn_total = {t: 0 for t in order}
    drawn_agency = {t: 0 for t in order}
    pointer = {t: 0 for t in order}

    def next_pair(t):
        for step in range(len(STRATA)):
            idx = (pointer[t] + step) % len(STRATA)
            s = STRATA[idx]
            if not pools[(t, s)]:
                continue
            if s == "agency" and (drawn_agency[t] + 1) * 3 > drawn_total[t] + 1:
                others = any(pools[(t, o)] for o in STRATA if o != "agency")
                if others:
                    continue
            pointer[t] = (idx + 1) % len(STRATA)
            drawn_total[t] += 1
            if s == "agency":
                drawn_agency[t] += 1
            return pools[(t, s)].pop(0), s
        return None

    while len(rows) < size:
        progress = False
        for t in order:
            if len(rows) >= size:
                break
            got = next_pair(t)
            if got is not None:
                rows.append((got[0], t, got[1], False))
                progress = True
        if not progress:
            break
    return _drawn_frame(rows)


def _draw_review(lookup, labels, size, rng, reviewer, valid_sites=None):
    if labels.empty:
        return _empty_drawn()
    img = labels[(labels["source"] == "imagery") & labels["label"].isin(REAL_LABELS)]
    names = img["labeller"].map(_initials)
    reviewer = _initials(reviewer)
    mine = set(zip(img.loc[names == reviewer, "site_id"], img.loc[names == reviewer, "flag_type"]))
    other = img[(names != reviewer) & (names != "")]
    pairs = sorted(set(zip(other["site_id"], other["flag_type"])) - mine)
    if valid_sites is not None:
        pairs = [p for p in pairs if p[0] in valid_sites]
    chosen = [pairs[int(i)] for i in rng.permutation(len(pairs))[:size]]
    return _drawn_frame([(s, t, lookup.get((s, t), "unknown"), False) for s, t in chosen])


def _draw_adjudicate(lookup, labels, size, rng, valid_sites=None):
    con = conflicts(labels)
    if valid_sites is not None:
        con = con[con["site_id"].isin(valid_sites)]
    con = con.sort_values(["site_id", "flag_type"], kind="stable").reset_index(drop=True)
    chosen = [con.iloc[int(i)] for i in rng.permutation(len(con))[:size]]
    return _drawn_frame([(r["site_id"], r["flag_type"], lookup.get((r["site_id"], r["flag_type"]), "unknown"),
                          False, r["previous"]) for r in chosen])


def _earth_link(lat, lon):
    return f"https://earth.google.com/web/@{lat},{lon},500a,800d,35y,0h,0t,0r"


def batch_table(batch_df, sites_meta, periods, adjudicate=False):
    """Blind batch table: one row per site, no stratum, group, flag status or index values.

    With adjudicate=True a trailing `previous` column lists the earlier labels (spec 7.12).
    """
    meta = sites_meta.drop_duplicates("site_id").set_index("site_id")
    drawn = {}
    prev = {}
    previous = batch_df["previous"] if "previous" in batch_df.columns else [""] * len(batch_df)
    for site_id, flag_type, text in zip(batch_df["site_id"], batch_df["flag_type"], previous):
        drawn.setdefault(site_id, set()).add(flag_type)
        if adjudicate and text:
            prev.setdefault(site_id, []).append((flag_type, text))
    out = []
    for site_id in sorted(drawn):
        row = {"site_id": site_id}
        for col in ("name", "site_type", "feature_type", "problem"):
            val = meta[col].get(site_id) if col in meta.columns else None
            row[col] = "" if val is None or pd.isna(val) else str(val)
        row["lon"] = float(meta["lon"][site_id])
        row["lat"] = float(meta["lat"][site_id])
        for t in config.FLAG_TYPES:
            if t in drawn[site_id]:
                start, end = periods[(site_id, t)]
                row[t] = ""
                row[f"{t}_period"] = f"{start} to {end}"
            else:
                row[t] = "n/a"
                row[f"{t}_period"] = ""
        row["google_earth"] = _earth_link(row["lat"], row["lon"])
        row["labeller"] = ""
        row["imagery"] = ""
        row["note"] = ""
        if adjudicate:
            row["previous"] = " || ".join(
                f"{t}: {text}" for t, text in sorted(prev.get(site_id, [])))
        out.append(row)
    columns = list(BATCH_COLUMNS) + (["previous"] if adjudicate else [])
    return pd.DataFrame(out, columns=columns)


def next_batch_number(batches_dir):
    """Next free 3-digit batch number as text."""
    batches_dir = Path(batches_dir)
    used = []
    if batches_dir.exists():
        for p in batches_dir.glob("batch_*"):
            tail = p.stem[len("batch_"):]
            if tail.isdigit():
                used.append(int(tail))
    return f"{max(used, default=0) + 1:03d}"


def write_batch(root, table, sites, record):
    """Write batch_<NNN>.gpkg (layer sites, EPSG:4326) and batch_<NNN>.json. Returns both paths."""
    import geopandas as gpd

    batches_dir = Path(root) / "data" / "labels" / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)
    number = next_batch_number(batches_dir)
    geom = sites.drop_duplicates("site_id").set_index("site_id").geometry
    missing = [s for s in table["site_id"] if s not in geom.index]
    if missing:
        raise ValueError(f"sites missing from the registry: {missing}")
    gdf = gpd.GeoDataFrame(table.copy(), geometry=list(geom.loc[table["site_id"]]), crs="EPSG:4326")
    gpkg = batches_dir / f"batch_{number}.gpkg"
    gdf.to_file(gpkg, layer="sites", driver="GPKG")
    record = dict(record, batch=number)
    path = batches_dir / f"batch_{number}.json"
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    return gpkg, path


# ---- Label import (spec 7.6) ----

ALLOWED_VALUES = ("positive", "negative", "unclear", "n/a", "")


def _text(value):
    """None, NaN and whitespace all read as an empty string."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _drawn_by_site(record):
    drawn = {}
    for pair in record.get("pairs", []):
        drawn.setdefault(pair["site_id"], set()).add(pair["flag_type"])
    return drawn


def validate_batch(gpkg_df, record):
    """Return a list of error messages for a returned batch; an empty list means valid.

    A record site absent from gpkg_df (a deleted row) is not an error.
    """
    missing = [c for c in ("site_id", "labeller", *config.FLAG_TYPES) if c not in gpkg_df.columns]
    if missing:
        return [f"Column missing from the GeoPackage: {', '.join(missing)}"]
    drawn = _drawn_by_site(record)
    errors = []
    seen = set()
    for _, row in gpkg_df.iterrows():
        site_id = _text(row["site_id"])
        if site_id not in drawn:
            errors.append(f"{site_id}: site_id column: not part of this batch (added or renamed row)")
            continue
        if site_id in seen:
            errors.append(f"{site_id}: site_id column: duplicate row")
        seen.add(site_id)
        any_label = False
        for flag_type in config.FLAG_TYPES:
            value = _text(row[flag_type]).lower()
            if value not in ALLOWED_VALUES:
                errors.append(f"{site_id}: {flag_type} column: invalid value '{_text(row[flag_type])}' "
                              "(use positive, negative, unclear or leave empty)")
            elif flag_type in drawn[site_id]:
                if value == "n/a":
                    errors.append(f"{site_id}: {flag_type} column: a drawn column must not be set to n/a")
                elif value:
                    any_label = True
            elif value != "n/a":
                errors.append(f"{site_id}: {flag_type} column: not drawn for this site, "
                              "the n/a prefill was changed")
        if any_label and not _text(row["labeller"]):
            errors.append(f"{site_id}: labeller column: empty on a labelled row")
    return errors


def batch_to_rows(gpkg_df, record, today):
    """One labels.csv row per drawn pair with a non-empty value. Call only on a valid batch."""
    source = "adjudicated" if record.get("mode") == "adjudicate" else "imagery"
    periods = {(p["site_id"], p["flag_type"]): (p["period_start"], p["period_end"])
               for p in record.get("pairs", [])}
    stamp = today.isoformat()
    rows = []
    for _, row in gpkg_df.iterrows():
        site_id = _text(row["site_id"])
        note = " | ".join(t for t in (_text(row.get("imagery")), _text(row.get("note"))) if t)
        for flag_type in config.FLAG_TYPES:
            if (site_id, flag_type) not in periods:
                continue
            value = _text(row[flag_type]).lower()
            if not value:
                continue
            start, end = periods[(site_id, flag_type)]
            rows.append({
                "site_id": site_id, "flag_type": flag_type, "label": value, "source": source,
                "date_checked": stamp, "labeller": _text(row["labeller"]).upper(),
                "batch": str(record.get("batch", "")), "period_start": start, "period_end": end,
                "note": note})
    out = pd.DataFrame(rows, columns=list(LABEL_COLUMNS))
    return out.astype(object)


def append_labels(root, rows):
    """Append rows to data/labels/labels.csv, creating it with a header when absent.

    A file whose header differs from LABEL_COLUMNS (legacy) is rewritten whole. A file
    that does not end with a newline gets one before the new rows.
    """
    label_dir = Path(root) / "data" / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    path = label_dir / "labels.csv"
    rows = rows[list(LABEL_COLUMNS)]
    if not path.exists():
        rows.to_csv(path, index=False)
        return
    with open(path, newline="") as fh:
        header = fh.readline().strip().split(",")
    if header == list(LABEL_COLUMNS):
        ends_open = False
        with open(path, "rb") as fh:
            if fh.seek(0, 2) > 0:
                fh.seek(-1, 2)
                ends_open = fh.read(1) not in (b"\n", b"\r")
        if ends_open:                      # a hand edit dropped the final newline
            with open(path, "a", newline="") as fh:
                fh.write("\n")
        rows.to_csv(path, mode="a", header=False, index=False)
    else:
        merged = pd.concat([read_labels(root), rows.astype(object)], ignore_index=True)
        merged[list(LABEL_COLUMNS)].to_csv(path, index=False)
