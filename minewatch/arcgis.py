"""ArcGIS REST helpers: JSON requests, service and layer lookup, layer download."""

import time

import requests

from minewatch.config import CHUNK, HEADERS, TIMEOUT


def get_json(url, params=None, retries=4, post=False):
    """Request a URL and return parsed JSON, retrying on network errors.

    post=True sends parameters in the request body. Use it for queries with
    long object-ID lists: some servers reject long URLs with a 404.
    """
    params = dict(params or {})
    params.setdefault("f", "json")
    for attempt in range(1, retries + 1):
        try:
            if post:
                r = requests.post(url, data=params, headers=HEADERS, timeout=TIMEOUT)
            else:
                r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
            r.raise_for_status()
            data = r.json()
            if isinstance(data, dict) and "error" in data:
                raise RuntimeError(f"ArcGIS error: {data['error']}")
            return data
        except Exception as exc:  # noqa: BLE001
            if attempt == retries:
                raise
            wait = 5 * attempt
            print(f"    retry {attempt}/{retries - 1} in {wait}s ({exc})")
            time.sleep(wait)


def find_service(folder, match):
    """Return the URL of the first service in a folder whose name contains `match`."""
    info = get_json(folder)
    for svc in info.get("services", []):
        short = svc["name"].split("/")[-1]
        if match.lower() in short.lower():
            base = folder.rsplit("/rest/services", 1)[0] + "/rest/services"
            stype = "FeatureServer" if svc["type"] == "FeatureServer" else svc["type"]
            return f"{base}/{svc['name']}/{stype}"
    return None


def find_layer(service_url, match):
    """Return (layer_url, layer_name) for the first layer whose name contains `match`."""
    info = get_json(service_url)
    layers = info.get("layers", [])
    for lyr in layers:
        if lyr.get("subLayerIds"):
            continue  # group layer
        if match.lower() in lyr["name"].lower():
            return f"{service_url}/{lyr['id']}", lyr["name"]
    return None, None


def download_layer(layer_url):
    """Download every feature of a layer as a GeoDataFrame in EPSG:4326."""
    import geopandas as gpd
    import pandas as pd

    ids = get_json(f"{layer_url}/query", {"where": "1=1", "returnIdsOnly": "true"}, post=True)
    oids = sorted(ids.get("objectIds") or [])
    oid_field = ids.get("objectIdFieldName", "OBJECTID")
    if not oids:
        return gpd.GeoDataFrame()

    frames = []
    for i in range(0, len(oids), CHUNK):
        chunk = oids[i:i + CHUNK]
        params = {
            "objectIds": ",".join(map(str, chunk)),
            "outFields": "*",
            "outSR": "4326",
            "returnGeometry": "true",
            "f": "geojson",
        }
        gj = get_json(f"{layer_url}/query", params, post=True)
        if gj.get("features"):
            frames.append(gpd.GeoDataFrame.from_features(gj["features"], crs="EPSG:4326"))
        print(f"    {min(i + CHUNK, len(oids))}/{len(oids)} features")

    gdf = pd.concat(frames, ignore_index=True) if frames else gpd.GeoDataFrame()
    gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs="EPSG:4326")
    gdf.attrs["oid_field"] = oid_field
    return gdf
