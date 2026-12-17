"""Geometry helpers: UTM zone, grid cells, site footprints, rasterising, near-water flags.

Geospatial libraries (shapely, geopandas, rasterio, affine) are imported inside
the functions that need them, so importing this module works without them.
"""

import numpy as np
import pandas as pd

from minewatch import config


def utm_epsg(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def make_cells(bbox, step=config.CELL_DEG):
    from shapely.geometry import box
    x0, y0, x1, y1 = bbox
    cells = []
    for x in np.arange(x0, x1, step):
        for y in np.arange(y0, y1, step):
            cells.append(box(x, y, min(x + step, x1), min(y + step, y1)))
    return cells


def prepare_sites(sites, epsg):
    """Project sites to UTM and give points / tiny polygons a footprint."""
    s = sites.to_crs(epsg).copy()
    is_point = s.geometry.geom_type.isin(["Point", "MultiPoint"]).to_numpy()
    small = (~is_point) & (s.geometry.area.to_numpy() < config.MIN_POLY_AREA_M2)
    if is_point.any():
        s.loc[is_point, "geometry"] = s.geometry[is_point].buffer(config.POINT_BUFFER_M)
    if small.any():
        s.loc[small, "geometry"] = s.geometry[small].buffer(config.SMALL_POLY_BUFFER_M)
    return s


def transform_from_coords(ds):
    from affine import Affine
    xs, ys = ds.x.values, ds.y.values
    rx, ry = xs[1] - xs[0], ys[1] - ys[0]
    return Affine(rx, 0, xs[0] - rx / 2, 0, ry, ys[0] - ry / 2)


def rasterize_groups(sites_utm, shape, transform):
    """One label raster per source layer, so overlapping layers do not clash."""
    from rasterio import features
    groups = []
    for src, grp in sites_utm.groupby("source"):
        if grp.empty:
            continue
        shapes = ((g, i + 1) for i, g in enumerate(grp.geometry))
        lab = features.rasterize(shapes, out_shape=shape, transform=transform,
                                 fill=0, dtype="int32", all_touched=True)
        if lab.any():
            groups.append((grp["site_id"].to_numpy(), lab))
    return groups


def near_water_flags(sites):
    """True for sites within NEAR_WATER_M of a mine-water site (and not one themselves)."""
    import geopandas as gpd
    out = pd.Series(False, index=sites.index)
    if "feature_type" not in sites.columns:
        return out
    if "flow_gpm" in sites.columns:
        flow = pd.to_numeric(sites["flow_gpm"], errors="coerce").fillna(0)
    else:
        flow = pd.Series(0, index=sites.index)
    is_water = sites["feature_type"].isin(config.WATER_TYPES) | (flow > 0)
    if not is_water.any() or is_water.all():
        return out
    s = sites.to_crs(5070)
    # Problem-area boundaries enclose their own features, so proximity says nothing.
    container = sites["source"].eq("aml_sites") if "source" in sites.columns else False
    others = s.loc[~is_water & ~container, ["geometry"]]
    water = s.loc[is_water, ["geometry"]]
    j = gpd.sjoin_nearest(others, water, max_distance=config.NEAR_WATER_M, how="inner")
    out.loc[j.index.unique()] = True
    return out
