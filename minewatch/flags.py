"""Flag rules for Sentinel-2 site observations: iron and vegetation loss."""

import numpy as np
import pandas as pd

from minewatch import config


def seasonal_baselines(obs, hist):
    """Median NDVI per (site, date) from earlier observations of the same season.

    Uses observations at least 60 days older than the target date whose
    day-of-year lies within config.SEASON_WINDOW_DAYS of it (in practice, earlier years).
    """
    h = hist.loc[hist["n_valid"] >= config.MIN_VALID_PX, ["site_id", "date", "ndvi_mean"]]
    if h.empty or obs.empty:
        # Typed empty frame: object columns break .round() downstream on pandas 2.x.
        return pd.DataFrame({"site_id": pd.Series(dtype=object), "date": pd.Series(dtype=object),
                             "ndvi_base": pd.Series(dtype="float64"),
                             "n_base": pd.Series(dtype="int64")})
    h = h.rename(columns={"date": "hdate", "ndvi_mean": "hndvi"})
    m = obs[["site_id", "date"]].merge(h, on="site_id", how="inner")
    t = pd.to_datetime(m["date"])
    d = pd.to_datetime(m["hdate"])
    diff = (d.dt.dayofyear - t.dt.dayofyear).abs()
    diff = np.minimum(diff, 365 - diff)
    cutoff = t - pd.to_timedelta(60, unit="D")
    m = m[(d < cutoff).to_numpy() & (diff <= config.SEASON_WINDOW_DAYS).to_numpy()]
    return (m.groupby(["site_id", "date"])["hndvi"]
             .agg(ndvi_base="median", n_base="count").reset_index())


def iron_category(feature_type, flow_gpm, near_water):
    """Iron flag category per site: iron_water, iron_bare_surface or iron_other.

    Inputs are Series on the same index; the result carries that index.
    """
    ftype = feature_type.astype(str)
    flow = pd.to_numeric(flow_gpm, errors="coerce").fillna(0)
    near = near_water.fillna(False).astype(bool)
    category = np.select(
        [ftype.isin(config.WATER_TYPES) | (flow > 0), ftype.isin(config.SURFACE_TYPES), near],
        ["iron_water", "iron_bare_surface", "iron_water"], default="iron_other")
    return pd.Series(category, index=feature_type.index)


def build_flags(new_obs, hist, sites_meta):
    cols = ["site_id", "name", "site_type", "feature_type", "problem", "flow_gpm",
            "near_water", "lon", "lat", "date", "flag", "value", "baseline"]
    if new_obs.empty:
        return pd.DataFrame(columns=cols)
    o = new_obs.merge(sites_meta, on="site_id", how="left")
    o = o[o["n_valid"] >= config.MIN_VALID_PX]
    for c in ("feature_type", "problem", "flow_gpm", "near_water", "lon", "lat"):
        if c not in o.columns:
            o[c] = None

    # Iron: compare each AML site with the same day's reference sites, so that
    # haze, sun angle and season shift the threshold instead of creating flags.
    ref = o[o["source"].isin(config.REF_SOURCES)]
    ref_q = ref.groupby("date")["iron_ratio_mean"].agg(
        ref_q=lambda s: s.quantile(config.REF_QUANTILE), ref_n="count").reset_index()
    ref_q = ref_q[ref_q["ref_n"] >= config.MIN_REF_SITES]
    iron = o.merge(ref_q, on="date", how="inner")
    iron = iron[iron["site_type"].isin(["aml_feature", "aml_problem_area"]) &
                (iron["n_valid"] >= config.MIN_VALID_PX_IRON) &
                (iron["iron_ratio_mean"] > iron["ref_q"]) &
                (iron["iron_px_frac"] >= config.FLAG_IRON_FRAC)].copy()
    iron["flag"] = iron_category(iron["feature_type"], iron["flow_gpm"], iron["near_water"])
    iron["value"] = iron["iron_ratio_mean"].round(3)
    iron["baseline"] = iron["ref_q"].round(3)

    base = seasonal_baselines(o, hist)
    v = o.merge(base, on=["site_id", "date"], how="inner")
    v = v[v["n_base"] >= config.MIN_BASELINE_OBS].copy()
    # Same-day shift: median NDVI anomaly of all sites with a baseline on that date.
    # Thin cloud, haze and drought lower every site at once; subtracting the shift
    # leaves site-specific loss.
    v["anom"] = v["ndvi_mean"] - v["ndvi_base"]
    shift = v.groupby("date")["anom"].agg(day_shift="median", day_n="count").reset_index()
    shift = shift[shift["day_n"] >= config.MIN_SITES_DAY_SHIFT]
    v = v.merge(shift, on="date", how="inner")
    v = v[(v["valid_frac"] >= config.MIN_VALID_FRAC_VEG) &
          (v["anom"] - v["day_shift"] <= -config.FLAG_NDVI_DROP)].copy()
    v["flag"] = "vegetation_loss"
    v["value"] = v["ndvi_mean"].round(3)
    v["baseline"] = (v["ndvi_base"] + v["day_shift"]).round(3)   # expected NDVI that day

    return pd.concat([iron[cols], v[cols]], ignore_index=True)


def describe(r):
    """Short label: name, feature type, problem and flow when known."""
    get = r.get if isinstance(r, (pd.Series, dict)) else (lambda k, d=None: getattr(r, k, d))
    parts = []
    for attr in ("name", "feature_type", "problem"):
        v = get(attr, None)
        if v is not None and str(v) not in ("None", "nan", ""):
            parts.append(str(v))
    if bool(get("near_water", False)) is True:
        parts.append(f"within {config.NEAR_WATER_M} m of mine water")
    flow = get("flow_gpm", None)
    try:
        if flow is not None and float(flow) > 0:
            parts.append(f"{float(flow):g} gpm")
    except (TypeError, ValueError):
        pass
    return " | ".join(dict.fromkeys(parts)) or "-"
