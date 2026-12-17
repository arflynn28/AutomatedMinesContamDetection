"""Registry building: resolve source layers, map them to the site schema, merge."""

import json
from pathlib import Path

from minewatch.arcgis import download_layer, find_layer, find_service
from minewatch.config import EXTRA_FIELDS, ID_FIELDS, NAME_FIELDS, SOURCES


def resolve(src):
    """Resolve a SOURCES entry to a concrete layer URL."""
    service = src.get("service")
    if service is None:
        service = find_service(src["folder"], src["service_match"])
        if service is None:
            return None, None
    return find_layer(service, src.get("layer_match", ""))


def pick(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def to_sites(gdf, src, layer_name):
    """Map a source layer to the common registry schema."""
    import geopandas as gpd
    import pandas as pd

    name_col = pick(gdf, NAME_FIELDS)
    id_col = pick(gdf, ID_FIELDS)
    out = gpd.GeoDataFrame(
        {
            "site_id": [
                f"{src['key']}-{v}" for v in (gdf[id_col] if id_col else range(len(gdf)))
            ],
            "source": src["key"],
            "source_layer": layer_name,
            "name": gdf[name_col].astype(str) if name_col else None,
            "site_type": src["site_type"],
            "status": src["status"],
            "geom_type": gdf.geometry.geom_type,
        },
        geometry=gdf.geometry.values,
        crs="EPSG:4326",
    )
    for col, candidates in EXTRA_FIELDS.items():
        c = pick(gdf, candidates)
        out[col] = gdf[c].values if c else None
    out["flow_gpm"] = pd.to_numeric(out["flow_gpm"], errors="coerce")
    out = out[out.geometry.notna() & ~out.geometry.is_empty]
    out["geometry"] = out.geometry.make_valid()
    return out


def build(root: Path, list_only=False, only=None) -> dict:
    """Download layers and build the registry under <root>/data/registry.

    only=None downloads every layer; a list downloads those keys and reuses
    saved files for the rest (an empty list downloads nothing).
    Returns {key: feature_count} for the layers downloaded or reused.
    """
    import geopandas as gpd
    import pandas as pd

    reg_dir = Path(root).expanduser() / "data" / "registry"
    layer_dir = reg_dir / "layers"
    layer_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = reg_dir / "manifest.json"
    old_manifest = {}
    if manifest_path.exists():
        old_manifest = {m["key"]: m for m in json.loads(manifest_path.read_text())}

    all_sites = []
    manifest = []
    for src in SOURCES:
        print(f"[{src['key']}]")
        saved = layer_dir / f"{src['key']}.parquet"
        if only is not None and src["key"] not in only:
            if saved.exists():
                gdf = gpd.read_parquet(saved)
                prev = old_manifest.get(src["key"], {})
                lname = prev.get("layer", src["key"])
                all_sites.append(to_sites(gdf, src, lname))
                manifest.append(prev or {"key": src["key"], "layer": lname,
                                         "features": len(gdf)})
                print(f"    reused saved file ({len(gdf)} features)")
            else:
                print("    skipped (no saved file)")
            continue
        try:
            url, lname = resolve(src)
        except Exception as exc:  # noqa: BLE001
            print(f"    lookup failed: {exc}")
            continue
        if url is None:
            print("    layer not found; check SOURCES in minewatch/config.py")
            continue
        print(f"    {lname}  ->  {url}")
        if list_only:
            continue

        try:
            gdf = download_layer(url)
        except Exception as exc:  # noqa: BLE001
            print(f"    download failed: {exc}")
            continue
        if gdf.empty:
            print("    0 features")
            continue

        gdf.to_parquet(layer_dir / f"{src['key']}.parquet")
        sites = to_sites(gdf, src, lname)
        all_sites.append(sites)
        manifest.append({"key": src["key"], "layer": lname, "url": url,
                         "features": len(gdf), "columns": list(gdf.columns)})
        print(f"    saved {len(gdf)} features")

    summary = {m["key"]: m["features"] for m in manifest}
    if list_only:
        return summary
    if not all_sites:
        print("No layers downloaded.")
        return summary

    reg = pd.concat(all_sites, ignore_index=True)
    reg = gpd.GeoDataFrame(reg, geometry="geometry", crs="EPSG:4326")
    reg.to_parquet(reg_dir / "sites.parquet")
    reg.to_file(reg_dir / "sites.gpkg", layer="sites", driver="GPKG")
    (reg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print("\nRegistry summary")
    print(reg.groupby(["site_type", "status"]).size().to_string())
    print(f"\nTotal sites: {len(reg)}")
    print(f"Written: {reg_dir / 'sites.parquet'}")
    return summary
