"""Tests for minewatch.indices on a synthetic 20 x 30 scene (no network, no geospatial libraries)."""

import numpy as np
import pandas as pd
import pytest

from minewatch.indices import compute_indices, finalize, safe_ratio, zonal_sums

BACKGROUND = dict(b02=0.04, b03=0.06, b04=0.05, b08=0.35, b11=0.2, scl=4)


def one_pixel(**overrides):
    """Return 1 x 1 arrays (b02, b03, b04, b08, b11, scl) at background values unless overridden."""
    values = {**BACKGROUND, **overrides}
    arrays = []
    for name in ("b02", "b03", "b04", "b08", "b11"):
        arrays.append(np.full((1, 1), values[name], dtype="float32"))
    arrays.append(np.full((1, 1), values["scl"], dtype="uint8"))
    return tuple(arrays)


def build_scene():
    shape = (20, 30)
    b02 = np.full(shape, BACKGROUND["b02"], dtype="float32")
    b03 = np.full(shape, BACKGROUND["b03"], dtype="float32")
    b04 = np.full(shape, BACKGROUND["b04"], dtype="float32")
    b08 = np.full(shape, BACKGROUND["b08"], dtype="float32")
    b11 = np.full(shape, BACKGROUND["b11"], dtype="float32")
    scl = np.full(shape, BACKGROUND["scl"], dtype="uint8")
    labels = np.zeros(shape, dtype=int)

    # Site a: 5 x 5 iron patch of bare soil.
    b04[0:5, 0:5] = 0.12
    b08[0:5, 0:5] = 0.13
    scl[0:5, 0:5] = 5
    labels[0:5, 0:5] = 1

    # Site b: 5 x 10, left half cloud shadow (SCL 9).
    scl[10:15, 10:15] = 9
    labels[10:15, 10:20] = 2

    # No-data strip: columns 28-29.
    scl[:, 28:30] = 0
    b02[:, 28:30] = np.nan

    # Site c: 5 x 5, two columns of it in the no-data strip.
    labels[0:5, 25:30] = 3
    return (b02, b03, b04, b08, b11, scl), labels


@pytest.fixture(scope="module")
def f():
    bands, labels = build_scene()
    idx = compute_indices(*bands)
    z = zonal_sums(labels, idx, 3)
    df = pd.DataFrame(z)
    df.insert(0, "site_id", ["a", "b", "c"])
    df.insert(1, "date", "2026-06-10")
    return finalize(df)


def test_iron_patch_fully_iron(f):
    assert f.loc[f.site_id == "a", "iron_px_frac"].item() == 1.0


def test_half_cloud_valid_frac(f):
    assert f.loc[f.site_id == "b", "valid_frac"].item() == pytest.approx(0.5)


def test_nodata_excluded_from_scene(f):
    assert f.loc[f.site_id == "c", "n_scene"].item() == 15


def test_ndvi_formula(f):
    # B08 0.35, B04 0.05 -> (0.35 - 0.05) / (0.35 + 0.05) = 0.75
    assert f.loc[f.site_id == "b", "ndvi_mean"].item() == pytest.approx(0.75, abs=1e-6)


def test_zero_blue_masked():
    # B02 0.004 is below the 0.005 floor: iron is NaN, so the pixel is invalid.
    assert not compute_indices(*one_pixel(b02=0.004))["valid"].any()


def test_safe_ratio_zero_denominator_is_nan():
    out = safe_ratio(np.array([1.0, 0.0, 2.0]), np.array([0.0, 0.0, 4.0]))
    assert np.isnan(out[0]) and np.isnan(out[1])
    assert out[2] == 0.5
