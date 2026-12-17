"""Spectral indices and per-site zonal statistics (pure numpy and pandas)."""

import numpy as np

from minewatch import config


def safe_ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    out[~np.isfinite(out)] = np.nan
    return out


def compute_indices(b02, b03, b04, b08, b11, scl):
    """Return a dict of index arrays and a validity mask. Inputs are reflectance (0-1)."""
    valid = np.isin(scl, config.VALID_SCL)
    ndvi = safe_ratio(b08 - b04, b08 + b04)
    bsi = safe_ratio((b11 + b04) - (b08 + b02), (b11 + b04) + (b08 + b02))
    ndwi = safe_ratio(b03 - b08, b03 + b08)
    blue = np.where(b02 > 0.005, b02, np.nan)
    iron = safe_ratio(b04, blue)
    for arr in (ndvi, bsi, ndwi, iron):
        valid &= np.isfinite(arr)
    iron_px = (iron > config.IRON_RATIO) & (ndvi < config.IRON_NDVI_MAX)
    water_px = (scl == 6) | (ndwi > 0)
    in_scene = scl > 0
    return {
        "valid": valid, "in_scene": in_scene,
        "ndvi": ndvi, "bsi": bsi, "ndwi": ndwi, "iron": iron,
        "iron_px": iron_px, "water_px": water_px,
    }


def zonal_sums(labels, idx, n_sites):
    """Per-label sums and counts. labels: int array, 0 = no site, 1..n = site."""
    lab = labels.ravel()
    n = n_sites + 1
    in_scene = idx["in_scene"].ravel()
    valid = idx["valid"].ravel()
    lv = lab[valid]

    def s(name):
        return np.bincount(lv, weights=idx[name].ravel()[valid], minlength=n)

    out = {
        "n_scene": np.bincount(lab[in_scene], minlength=n),
        "n_valid": np.bincount(lv, minlength=n),
        "sum_ndvi": s("ndvi"),
        "sum_bsi": s("bsi"),
        "sum_ndwi": s("ndwi"),
        "sum_iron": s("iron"),
        "n_iron": np.bincount(lv, weights=idx["iron_px"].ravel()[valid].astype(float), minlength=n),
        "n_water": np.bincount(lv, weights=idx["water_px"].ravel()[valid].astype(float), minlength=n),
    }
    return {k: v[1:] for k, v in out.items()}   # drop label 0


def finalize(df):
    """Turn summed rows into per-site metrics."""
    g = df.groupby(["site_id", "date"], as_index=False).sum(numeric_only=True)
    g = g[g["n_scene"] > 0].copy()
    nv = g["n_valid"].replace(0, np.nan)
    g["ndvi_mean"] = g["sum_ndvi"] / nv
    g["bsi_mean"] = g["sum_bsi"] / nv
    g["ndwi_mean"] = g["sum_ndwi"] / nv
    g["iron_ratio_mean"] = g["sum_iron"] / nv
    g["iron_px_frac"] = g["n_iron"] / nv
    g["water_px_frac"] = g["n_water"] / nv
    g["valid_frac"] = g["n_valid"] / g["n_scene"]
    keep = ["site_id", "date", "n_scene", "n_valid", "valid_frac", "ndvi_mean", "bsi_mean",
            "ndwi_mean", "iron_ratio_mean", "iron_px_frac", "water_px_frac"]
    return g[keep]


# ---------------------------------------------------------------------------
# Geometry helpers
