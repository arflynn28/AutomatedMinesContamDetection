"""Scoring of validation labels against the Sentinel-2 flags (spec 7.7, 7.11, 7.12).

Kept apart from validation.py, which holds the split, strata, batches and label table.
All functions are pure pandas and numpy.
"""

import math

import numpy as np
import pandas as pd

from . import config
from .validation import (DEFINITE_LABELS, REAL_LABELS, STRATA, check_site_ids, equirect_m,
                         load_records, resolve_labels, usable_labels)

INSUFFICIENT = "insufficient data"
WEIGHT_STRATA = ("flagged", "random")
PREDICTIONS = (("any", "pred_any"), ("persistent", "pred_persistent"))
SCORED_COLUMNS = ("site_id", "flag_type", "final", "batch", "period_start", "period_end",
                  "stratum", "snapshot_id", "group", "weighted")


def _empty_scored():
    cols = {c: pd.Series(dtype=object) for c in SCORED_COLUMNS}
    cols["weighted"] = pd.Series(dtype=bool)
    return pd.DataFrame(cols)


def scored_pairs(resolved, records, snapshot, split, sites_meta=None):
    """Pairs with a final positive or negative label, ready for scoring.

    Returns (pairs, excluded): excluded counts conflicts, unclear pairs, site id problems
    (vanished or moved sites, only checked when sites_meta is given) and pairs whose site
    is absent from the split. The latest record holding a pair supplies its stratum and
    snapshot id; a pair is weighted only when that record exists, the stratum is one of
    flagged, random or agency, and the snapshot id is the current snapshot's.
    """
    excluded = {"conflict": int((resolved["final"] == "conflict").sum()),
                "unclear": int((resolved["final"] == "unclear").sum()),
                "site_id": 0, "not_in_split": 0}
    use = resolved[resolved["final"].isin(DEFINITE_LABELS)]
    if sites_meta is not None and not use.empty:
        problems = check_site_ids(use, records, sites_meta)
        bad = set(zip(problems["site_id"], problems["flag_type"]))
        keep = [(s, t) not in bad for s, t in zip(use["site_id"], use["flag_type"])]
        excluded["site_id"] = int(len(use) - sum(keep))
        use = use[keep]
    groups = dict(zip(split["site_id"], split["group"]))
    in_split = use["site_id"].isin(list(groups))
    excluded["not_in_split"] = int((~in_split).sum())
    use = use[in_split]
    if use.empty:
        return _empty_scored(), excluded

    held = {}
    for rec in records:
        for p in rec.get("pairs", []):
            held[(p["site_id"], p["flag_type"])] = (p.get("stratum") or "", rec.get("snapshot_id") or "")
    current = snapshot.get("snapshot_id") if snapshot else None
    rows = []
    for r in use.itertuples(index=False):
        stratum, snap_id = held.get((r.site_id, r.flag_type), ("", ""))
        rows.append({"site_id": r.site_id, "flag_type": r.flag_type, "final": r.final,
                     "batch": r.batch, "period_start": r.period_start, "period_end": r.period_end,
                     "stratum": stratum, "snapshot_id": snap_id, "group": groups[r.site_id],
                     "weighted": bool(current) and stratum in STRATA and snap_id == current})
    out = pd.DataFrame(rows, columns=list(SCORED_COLUMNS))
    out["weighted"] = out["weighted"].astype(bool)
    return out, excluded


def _text_of(value):
    return "" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value).strip()


def _day(value):
    return pd.to_datetime(str(value)[:10], errors="coerce") if value else pd.NaT


def predict(pairs, flags):
    """Add pred_any (flagged on 1 or more dates in the pair's half-open period) and
    pred_persistent (2 or more distinct dates). A pair with an empty period bound gets no
    prediction (both False); score_all leaves such pairs out (ruling R11)."""
    dates = {}
    if not flags.empty:
        f = flags[["site_id", "flag", "date"]].copy()
        f["day"] = pd.to_datetime(f["date"].astype(str).str[:10], errors="coerce")
        f = f.dropna(subset=["day"])
        for key, grp in f.groupby(["site_id", "flag"]):
            dates[key] = pd.DatetimeIndex(grp["day"].unique())
    counts = []
    for site_id, flag_type, start, end in zip(pairs["site_id"], pairs["flag_type"],
                                              pairs["period_start"], pairs["period_end"]):
        d = dates.get((site_id, flag_type))
        start, end = _day(start), _day(end)
        if d is None or pd.isna(start) or pd.isna(end):
            counts.append(0)
            continue
        counts.append(int(((d >= start) & (d < end)).sum()))
    out = pairs.copy()
    counts = np.array(counts, dtype=int)
    out["pred_any"] = (counts >= 1).astype(bool)
    out["pred_persistent"] = (counts >= 2).astype(bool)
    return out


def wilson(k, n, z=1.96):
    """Wilson score interval (lo, hi) for k successes in n trials; (None, None) when n == 0."""
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _metric(value, lo=None, hi=None, **extra):
    out = {"value": value, "lo": lo if value is not None else None,
           "hi": hi if value is not None else None}
    out.update(extra)
    out["note"] = INSUFFICIENT if value is None else ""
    return out


def _wilson_metric(k, n):
    lo, hi = wilson(k, n)
    return _metric(k / n if n else None, lo, hi, k=int(k), n=int(n))


def _populations(snapshot, flag_type, group, split):
    groups = dict(zip(split["site_id"], split["group"]))
    strata = (snapshot or {}).get("strata", {}).get(flag_type, {})
    return {s: sum(1 for i in strata.get(s, []) if groups.get(i) == group) for s in WEIGHT_STRATA}


def _weighted(parts, rng):
    """Weighted precision and recall with bootstrap intervals within strata.

    parts: list of (weight, pred array, pos array) per stratum, or None when a populated
    stratum has no labelled pairs.
    """
    if parts is None:
        return _metric(None), _metric(None)
    num = sum(w * float((p & y).sum()) for w, p, y in parts)
    den_p = sum(w * float(p.sum()) for w, p, y in parts)
    den_r = sum(w * float(y.sum()) for w, p, y in parts)
    prec = num / den_p if den_p > 0 else None
    rec = num / den_r if den_r > 0 else None
    if prec is None and rec is None:
        return _metric(None), _metric(None)
    b = config.BOOTSTRAP_N
    bn, bp, br = np.zeros(b), np.zeros(b), np.zeros(b)
    for w, p, y in parts:
        idx = rng.integers(0, len(p), size=(b, len(p)))
        bn += w * (p & y)[idx].sum(axis=1)
        bp += w * p[idx].sum(axis=1)
        br += w * y[idx].sum(axis=1)

    def interval(value, den):
        ok = den > 0
        if value is None or ok.sum() < 2:
            return None, None
        reps = bn[ok] / den[ok]
        return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))

    return _metric(prec, *interval(prec, bp)), _metric(rec, *interval(rec, br))


def score_type(pairs, snapshot, flag_type, group, rng, split):
    """Precision, weighted precision and recall, agency recall for one flag type and group.

    Computed separately for pred_any and pred_persistent. Weights are N_s / n_s for the
    flagged and random strata: N_s snapshot ids of the stratum in this group, n_s weighted
    labelled pairs. Any zero denominator gives value None and note "insufficient data".
    """
    sel = pairs[(pairs["flag_type"] == flag_type) & (pairs["group"] == group)]
    pos = (sel["final"] == "positive").to_numpy()
    pops = _populations(snapshot, flag_type, group, split)
    wsel = sel[sel["weighted"].astype(bool) & sel["stratum"].isin(WEIGHT_STRATA)]
    labelled = {s: int((wsel["stratum"] == s).sum()) for s in WEIGHT_STRATA}
    usable = sum(pops.values()) > 0 and all(labelled[s] > 0 for s in WEIGHT_STRATA if pops[s] > 0)
    out = {"flag_type": flag_type, "group": group, "n_pos": int(pos.sum()),
           "n_neg": int((~pos).sum()), "n_weighted": int(len(wsel)), "populations": pops,
           "labelled": labelled}
    for name, col in PREDICTIONS:
        pred = sel[col].to_numpy(dtype=bool)
        res = {"n_pred": int(pred.sum()),
               "precision": _wilson_metric(int((pred & pos).sum()), int(pred.sum()))}
        parts = None
        if usable:
            parts = []
            for s in WEIGHT_STRATA:
                part = wsel[wsel["stratum"] == s]
                if len(part):
                    parts.append((pops[s] / len(part), part[col].to_numpy(dtype=bool),
                                  (part["final"] == "positive").to_numpy()))
        res["precision_weighted"], res["recall_weighted"] = _weighted(parts, rng)
        if flag_type == "iron_water":
            ag = sel[(sel["stratum"] == "agency") & (sel["final"] == "positive")]
            res["recall_agency"] = _wilson_metric(int(ag[col].astype(bool).sum()), int(len(ag)))
        out[name] = res
    return out


def persistence(flags):
    """{flag_type: share of distinct flag dates followed by another of the same site and
    type within PERSIST_DAYS days, or None when the type has no flags}."""
    out = {}
    limit = pd.Timedelta(days=config.PERSIST_DAYS)
    for t in config.FLAG_TYPES:
        f = flags[flags["flag"] == t] if not flags.empty else flags
        if f.empty:
            out[t] = None
            continue
        f = pd.DataFrame({"site_id": f["site_id"],
                          "day": pd.to_datetime(f["date"].astype(str).str[:10], errors="coerce")})
        f = f.dropna().drop_duplicates().sort_values(["site_id", "day"])
        gap = f.groupby("site_id")["day"].shift(-1) - f["day"]
        out[t] = float((gap <= limit).sum() / len(f)) if len(f) else None
    return out


def _kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in REAL_LABELS)
    if pe >= 1:
        return None
    return (po - pe) / (1 - pe)


def agreement(labels):
    """{flag_type: repeat agreement and Cohen's kappa}, from imagery rows with a labeller.

    Rows pass through usable_labels first, so a correction within a batch counts once.

    Repeats: (pair, labeller) groups spanning 2 or more batches; agreement is the share whose
    labels are all equal. Kappa: pairs with 2 or more labellers, using the two alphabetically
    first and the latest label of each; None with fewer than 2 pairs or expected agreement 1.
    """
    if labels.empty:
        use = labels
    else:
        use = usable_labels(labels)
        use = use[(use["source"] == "imagery") & (use["labeller"] != "")]
    out = {}
    for t in config.FLAG_TYPES:
        u = use[use["flag_type"] == t] if not use.empty else use
        rep_n = rep_ok = 0
        a, b = [], []
        if not u.empty:
            for _, grp in u.groupby(["site_id", "labeller"]):
                if grp["batch"].nunique() >= 2:
                    rep_n += 1
                    rep_ok += int(grp["label"].nunique() == 1)
            for _, grp in u.groupby("site_id"):
                names = sorted(set(grp["labeller"]))
                if len(names) >= 2:
                    a.append(grp.loc[grp["labeller"] == names[0], "label"].iloc[-1])
                    b.append(grp.loc[grp["labeller"] == names[1], "label"].iloc[-1])
        out[t] = {"repeat_agreement": rep_ok / rep_n if rep_n else None, "repeat_n": rep_n,
                  "kappa": _kappa(a, b) if len(a) >= 2 else None, "kappa_n": len(a)}
    return out


def distance_report(pairs, sites_meta):
    """For labelled tune and test sites: share whose nearest labelled train site lies within
    DISTANCE_REPORT_M, and the median nearest distance in metres (spec 7.11)."""
    coords = sites_meta.drop_duplicates("site_id").set_index("site_id")[["lon", "lat"]]

    def ids(group):
        return sorted(set(pairs.loc[pairs["group"] == group, "site_id"]) & set(coords.index))

    train = coords.loc[ids("train")]
    out = {}
    for group in ("tune", "test"):
        own = coords.loc[ids(group)]
        if own.empty or train.empty:
            out[group] = {"n": int(len(own)), "share_within": None, "median_m": None}
            continue
        tl, tt = train["lon"].to_numpy(float), train["lat"].to_numpy(float)
        near = np.array([equirect_m(lon, lat, tl, tt).min()
                         for lon, lat in zip(own["lon"].astype(float), own["lat"].astype(float))])
        out[group] = {"n": int(len(own)),
                      "share_within": float((near <= config.DISTANCE_REPORT_M).mean()),
                      "median_m": float(np.median(near))}
    return out


def progress(resolved):
    """{flag_type: counts of resolved labels per final value, and the target}."""
    out = {}
    for t in config.FLAG_TYPES:
        own = resolved.loc[resolved["flag_type"] == t, "final"]
        out[t] = {k: int((own == k).sum()) for k in ("positive", "negative", "unclear", "conflict")}
        out[t]["target"] = config.LABEL_TARGET
    return out


def score_all(labels, records, snapshot, split, sites_meta, flags, groups=("train", "tune"), seed=0):
    """Every scoring result as one JSON-ready dict.

    Pairs without a full period are left out of every prediction-based metric and counted
    in excluded["no_period"]; the distance report still includes them.
    """
    resolved = resolve_labels(labels)
    pairs, excluded = scored_pairs(resolved, records, snapshot, split, sites_meta)
    excluded["no_flag_type"] = int((labels["flag_type"] == "").sum()) if not labels.empty else 0
    distance = distance_report(pairs, sites_meta)
    has_period = pd.Series([bool(_text_of(a)) and bool(_text_of(b))
                            for a, b in zip(pairs["period_start"], pairs["period_end"])],
                           index=pairs.index, dtype=bool)
    excluded["no_period"] = int((~has_period).sum())
    pairs = predict(pairs[has_period], flags)
    rng = np.random.default_rng(seed)
    results = {g: {t: score_type(pairs, snapshot, t, g, rng, split) for t in config.FLAG_TYPES}
               for g in groups}
    return {"snapshot_id": snapshot.get("snapshot_id") if snapshot else None,
            "groups": list(groups), "seed": seed, "n_scored_pairs": int(len(pairs)),
            "excluded": excluded, "progress": progress(resolved), "results": results,
            "persistence": persistence(flags), "agreement": agreement(labels),
            "distance": distance}
