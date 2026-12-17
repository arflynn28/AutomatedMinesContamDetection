"""Shared settings for Minewatch.

Every constant from the top of build_registry.py and s2_sites.py lives here
with its original name and value.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Sentinel-2 settings (from s2_sites.py)
# ---------------------------------------------------------------------------
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
BANDS = ["B02", "B03", "B04", "B08", "B11", "SCL"]
VALID_SCL = (4, 5, 6)          # 4 vegetation, 5 bare soil, 6 water
PA_BBOX = (-80.53, 39.71, -74.68, 42.27)
CELL_DEG = 0.25
RESOLUTION = 10
LOAD_THREADS = 4               # parallel reads per cell (8 used too much RAM on 8 GB)
MAX_CLOUD = 70                 # scene-level cloud cover limit (%)
POINT_BUFFER_M = 30            # radius around point sites
MIN_POLY_AREA_M2 = 400         # smaller polygons are buffered by SMALL_POLY_BUFFER_M
SMALL_POLY_BUFFER_M = 10

IRON_RATIO = 1.5               # pixel B04/B02 above this = iron-coloured (pilot Aug 2026)
IRON_NDVI_MAX = 0.4            # only sparsely vegetated pixels count toward iron
FLAG_IRON_FRAC = 0.05          # minimum share of iron pixels at a flagged site
REF_SOURCES = ["longwall_panels", "ug_permits_active"]   # same-day reference sites
REF_QUANTILE = 0.99            # flag sites above this quantile of the reference
MIN_REF_SITES = 30
MIN_VALID_PX_IRON = 5
# AML feature types that indicate mine water (Module 3). Sites with a recorded
# flow (flow_gpm > 0) also count as water sites.
WATER_TYPES = {"Impacted Water Source", "AMD Ground Saturation",
               "Waters Affected by Impacted Water Source", "Settling Basin"}
# AML feature types that are exposed mine ground (Module 5).
SURFACE_TYPES = {"Coal Surface Mine", "Spoil Area", "Refuse Pile"}
NEAR_WATER_M = 250             # non-surface AML sites this close to a water site count as water
FLAG_NDVI_DROP = 0.20          # drop beyond the same-day shift of all sites (uncalibrated)
MIN_VALID_FRAC_VEG = 0.8       # vegetation flags need a mostly cloud-free site
MIN_SITES_DAY_SHIFT = 30       # sites with baselines needed to estimate a day's shift
MIN_VALID_PX = 3
SEASON_WINDOW_DAYS = 30
MIN_BASELINE_OBS = 3

# ---------------------------------------------------------------------------
# Validation set (spec 2026-12-17-validation-set-design.md, section 7.9)
# ---------------------------------------------------------------------------
SPLIT_SEED = 20261217
SPLIT_BLOCK_M = 10000          # block edge length in EPSG:5070 metres
SPLIT_GAP_M = 1000             # each side of a block edge; together a 2 km strip
SPLIT_SHARES = (60, 20, 20)    # train, tune, test (percent of blocks)
LABEL_BATCH_SIZE = 30
LABEL_TARGET = 50              # positives and negatives per flag type
PERSIST_DAYS = 30
BOOTSTRAP_N = 1000
LABEL_PERIOD_DAYS = 365
IRON_IMAGERY_LOOKBACK_DAYS = 365
REPEAT_SHARE = 0.10
REPEAT_MIN_DAYS = 14
DISTANCE_REPORT_M = 10000
FLAG_TYPES = ("iron_water", "iron_bare_surface", "iron_other", "vegetation_loss")

# ---------------------------------------------------------------------------
# Source layers (from build_registry.py).
# Each entry names an ArcGIS REST service (or folder) and a text match for the
# layer name. The registry builder looks up the layer id at run time, so layer
# renumbering on the server does not break it.
# ---------------------------------------------------------------------------
DEP_DMO = "https://gis.dep.pa.gov/depgisprd/rest/services/DistrictMiningOperations"
PASDA_DEP = "https://services.pasda.psu.edu/server/rest/services/pasda/DEP/MapServer"

SOURCES = [
    {
        "key": "ug_permits_active",
        "folder": DEP_DMO,
        "service_match": "MiningPermitsBituminousUndergroundActive",
        "layer_match": "",
        "site_type": "underground_mine",
        "status": "active",
    },
    {
        "key": "ug_permits_historic",
        "folder": DEP_DMO,
        "service_match": "MiningPermitsCoalUndergroundHistoric",
        "layer_match": "",
        "site_type": "underground_mine",
        "status": "historic",
    },
    {
        "key": "longwall_panels",
        "folder": DEP_DMO,
        "service_match": "Longwall",
        "layer_match": "",
        "site_type": "longwall_panel",
        "status": "mined",
    },
    {
        "key": "aml_sites",
        "service": PASDA_DEP,
        "layer_match": "AML Inventory Site",
        "site_type": "aml_problem_area",
        "status": "abandoned",
    },
    {
        "key": "aml_polygons",
        "service": PASDA_DEP,
        "layer_match": "AML Inventory Polygon",
        "site_type": "aml_feature",
        "status": "abandoned",
    },
    {
        "key": "aml_points",
        "service": PASDA_DEP,
        "layer_match": "AML Inventory Point",
        "site_type": "aml_feature",
        "status": "abandoned",
    },
]

NAME_FIELDS = [
    "MINE_NAME", "mine_name", "NAME", "name", "SITE_NAME", "site_name",
    "PA_NAME", "pa_name", "PANEL_NAME", "panel_name", "PERMIT_NAME", "sf_name",
]
# Extra attributes carried into the registry when a layer has them.
EXTRA_FIELDS = {
    "feature_type": ["sf_type"],          # e.g. Entry Point/Opening, discharge types
    "problem": ["sf_probl_1"],            # e.g. 30 Mine Entry
    "priority": ["sf_prior_1"],
    "flow_gpm": ["flow_gpm"],
}
ID_FIELDS = ["OBJECTID", "objectid", "FID", "fid", "OBJECTID_1"]

HEADERS = {"User-Agent": "minewatch-registry/0.1"}
TIMEOUT = 120
CHUNK = 250


def resolve_root(arg):
    """Return the data root: the argument, else MINEWATCH_ROOT, else ~/minewatch."""
    if arg:
        return Path(arg).expanduser()
    env = os.environ.get("MINEWATCH_ROOT")
    if env:
        return Path(env).expanduser()
    return Path.home() / "minewatch"


def _plain(value):
    """Convert a value to JSON-serialisable types."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        items = [_plain(v) for v in value]
        try:
            return sorted(items)
        except TypeError:
            return items
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def settings_dict():
    """Return every upper-case constant as a JSON-serialisable dict."""
    return {name: _plain(value) for name, value in globals().items()
            if name.isupper() and not name.startswith("_")}
