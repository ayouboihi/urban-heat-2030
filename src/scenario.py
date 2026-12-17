"""Predictor stacks for the 2030 scenarios (shared by the XGBoost and U-Net scenario scripts).

States (each a [F, ny, nx] stack in src.features.FEATURES order):
  p20           observed predictors, GHSL 2020
  p30           GHSL 2030 (JRC projection)
  lu            p30 + per-cell 2019-2023 Esri LULC trend of built and tree share, extended to 2030
                (2017 and 2018 layers are identical and step-shifted vs 2019, so they are left out;
                linear fit on 300 m smoothed shares, change capped at +-0.3)
  green         lu + 10 percentage points of tree canopy on the hottest fifth of populated cells of each
                city (over grass/crop first, then over sealed surface)
  clim_<ssp>    lu + 2030 hot/summer days (CMIP6 ensemble median) as city context
"""
import numpy as np
import pandas as pd
from scipy import ndimage

from src import config as C
from src.features import FEATURES, city_stack, target

IX = {k: i for i, k in enumerate(FEATURES)}
SSPS = ("ssp245", "ssp585")


def nbr(a, n):
    return ndimage.uniform_filter(np.nan_to_num(a), n, mode="nearest")   # as scripts/04_static.py


def lulc_trend(ags):
    """Per-cell built and tree share change 2023 -> 2030 from a linear fit over 2019-2023."""
    s = np.load(C.GRID / "static" / f"{ags}.npz")
    keep = s["lulc_years"] >= 2019
    yrs = s["lulc_years"][keep].astype(float); t = yrs - yrs.mean()
    out = []
    for k in ("lulc_built", "lulc_tree"):
        a = np.stack([nbr(x.astype("float32"), 3) for x in s[k][keep]])
        slope = np.tensordot(t, a, 1) / (t ** 2).sum()
        out.append(np.clip(slope * (2030 - yrs[-1]), -0.3, 0.3).astype("float32"))
    return out


def apply_lc(X, db, dt):
    """Add built/tree share changes; grass and crop absorb the difference. Recompute neighbourhoods.
    Built, tree, grass and crop only exchange among themselves (their total per cell is kept), so water,
    bare and the other WorldCover classes are unchanged and the shares never exceed 1."""
    X = X.copy()
    wb, wt, wg, wc = (X[IX[k]].copy() for k in ("wc_built", "wc_tree", "wc_grass", "wc_crop"))
    tot = wb + wt + wg + wc
    nb = np.clip(wb + db, 0, tot); nt = np.clip(wt + dt, 0, tot - nb)
    gc = wg + wc; rest = np.clip(tot - nb - nt, 0, None)
    frac = np.where(gc > 0, wg / np.maximum(gc, 1e-6), 0.5)
    X[IX["wc_built"]], X[IX["wc_tree"]] = nb, nt
    X[IX["wc_grass"]], X[IX["wc_crop"]] = rest * frac, rest * (1 - frac)
    for k in ("built", "tree", "grass"):
        X[IX[f"wc_{k}_300m"]] = nbr(X[IX[f"wc_{k}"]], 3)
        X[IX[f"wc_{k}_1km"]] = nbr(X[IX[f"wc_{k}"]], 11)
    X[IX["lulc_built"]] = np.clip(X[IX["lulc_built"]] + (nb - wb), 0, 1)
    X[IX["lulc_tree"]] = np.clip(X[IX["lulc_tree"]] + (nt - wt), 0, 1)
    return X


def climate_proj():
    """CMIP6 ensemble-median 2030 hot/summer days per city (outputs/cmip6_city_summary.csv)."""
    cm = pd.read_csv(C.OUT / "cmip6_city_summary.csv", dtype={"ags": str})
    return cm.pivot_table(index="ags", columns=["scenario", "var"], values="proj_median")


def stacks(ags, proj):
    """Return ({state: X}, green_add) for one city."""
    y, inside = target(ags)
    pop = np.nan_to_num(np.load(C.GRID / "zensus" / f"{ags}.npz")["pop"])
    S = {"p20": city_stack(ags, 2020)[0], "p30": city_stack(ags, 2030)[0]}
    db, dt = lulc_trend(ags)
    S["lu"] = apply_lc(S["p30"], db, dt)
    m0 = inside & (pop > 0)
    hot = m0 & (y >= np.nanpercentile(y[m0], 80))
    wb, wt, ww = (np.nan_to_num(S["lu"][IX[k]]) for k in ("wc_built", "wc_tree", "wc_water"))
    add = np.where(hot, np.minimum(0.10, np.clip(1 - wt - ww, 0, None)), 0).astype("float32")
    unseal = -np.clip(add - np.clip(1 - wb - wt - ww, 0, None), 0, None)
    S["green"] = apply_lc(S["lu"], unseal, add)
    for s in SSPS:
        o = {"hot_days": proj.loc[ags, (s, "hot")], "summer_days": proj.loc[ags, (s, "summer")]}
        S[f"clim_{s}"] = apply_lc(city_stack(ags, 2030, ctx_override=o)[0], db, dt)
    return S, add
