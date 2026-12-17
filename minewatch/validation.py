"""Validation set tools: geographic split, strata, batches, labels, scoring.

Geospatial imports stay inside functions so the module loads without them.
"""

import hashlib
import math

from . import config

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
