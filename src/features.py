"""Per-city predictor stack on the 100 m grid.

Only predictors that describe land cover, built form and terrain are used, so the same model can
be driven by the 2030 built-up projection (GHSL) in the scenario step. Spectral indices from the
Landsat scenes themselves (NDVI, NDBI) are kept out of the main model on purpose.
"""
import numpy as np
from scipy import ndimage

from . import config as C

STATIC = ["wc_tree", "wc_grass", "wc_crop", "wc_built", "wc_water", "wc_bare",
          "wc_built_300m", "wc_built_1km", "wc_tree_300m", "wc_tree_1km",
          "wc_water_300m", "wc_water_1km", "wc_grass_300m", "wc_grass_1km",
          "elev_rel", "slope", "dist_water", "dist_green"]
GHSL = ["built_h", "built_s", "built_v", "built_s_1km", "built_v_1km"]
CONTEXT = ["hot_days", "summer_days", "elev_city", "log_pop"]   # city scalars (scripts/07b_context.py)
FEATURES = STATIC + GHSL + ["lulc_built", "lulc_tree"] + CONTEXT
_ctx = None


def context(ags):
    global _ctx
    if _ctx is None:
        import pandas as pd
        _ctx = pd.read_csv(C.OUT / "city_context.csv", dtype={"ags": str}).set_index("ags")
    return _ctx.loc[ags]


def city_stack(ags, ghsl_year=2020, ctx_override=None):
    """ctx_override: dict of CONTEXT values (e.g. 2030 hot days). Return (X [F, ny, nx] float32, names). ghsl_year 2020 = observed, 2030 = JRC projection."""
    s = np.load(C.GRID / "static" / f"{ags}.npz")
    g = np.load(C.GRID / "ghsl" / f"{ags}.npz")
    f = {k: s[k] for k in STATIC}
    f["built_h"] = g["built_h"]
    f["built_s"] = g[f"built_s_{ghsl_year}"]
    f["built_v"] = g[f"built_v_{ghsl_year}"] / 1e4          # m3 per cell -> m (volume / cell area)
    f["built_s_1km"] = ndimage.uniform_filter(f["built_s"], 11, mode="nearest")
    f["built_v_1km"] = ndimage.uniform_filter(f["built_v"], 11, mode="nearest")
    f["lulc_built"] = s["lulc_built"][-1]                    # 2023
    f["lulc_tree"] = s["lulc_tree"][-1]
    ctx = context(ags)
    for k in CONTEXT:
        v = (ctx_override or {}).get(k, ctx[k])
        f[k] = np.full(f["elev_rel"].shape, v, "float32")
    X = np.stack([np.asarray(f[k], "float32") for k in FEATURES])
    return X, FEATURES


def target(ags):
    z = np.load(C.GRID / "suhi" / f"{ags}.npz")
    return z["suhi_mean"].astype("float32"), z["inside"]
