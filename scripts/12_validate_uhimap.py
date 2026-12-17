"""Independent check of the Landsat surface heat island against DWD UHI-MAP v7 (1 km, 2 m air temperature,
CORINE 2018 based, annual means 2013-2024): mean daily-max urban heat island and extra tropical nights.

Both are compared at 1 km: UHI-MAP is warped (nearest) to each city's 100 m grid, then both layers are
averaged over 10 x 10 cell blocks that lie inside the city with >= 50 % SUHI coverage.
Output: outputs/val_uhimap_cells.csv (per 1 km block), outputs/val_uhimap_cities.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
import xarray as xr
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.features import target

SRC = C.RAW / "dwd" / "uhimap"
YEARS = range(2013, 2025)
VARS = {"uhi_daymax": ("uhi_daymax-mean", "meanmaxurbanheatisland"),
        "tropnights": ("tropical-nights_diff", None)}


def load(key):
    pat, var = VARS[key]
    arrs = []
    for y in YEARS:
        ds = xr.open_dataset(SRC / f"uhi-map_v7_clc2018_{pat}_p1y_{y}-01-01.nc")
        v = ds[var] if var else ds[[k for k in ds.data_vars if ds[k].ndim == 3][0]]
        arrs.append(v[0].values.astype("float32"))
    a = np.nanmean(arrs, 0)
    X, Y = ds.X.values, ds.Y.values
    if Y[0] < Y[-1]:
        a, Y = a[::-1], Y[::-1]
    res = float(X[1] - X[0])
    return a, from_origin(X[0] - res / 2, Y[0] + res / 2, res, res)


def blocks(a, k=10):
    ny, nx = a.shape[0] // k, a.shape[1] // k
    return a[: ny * k, : nx * k].reshape(ny, k, nx, k)


def main():
    src = {k: load(k) for k in VARS}
    cities = pd.read_csv(C.OUT / "city_context.csv", dtype={"ags": str})
    cells, rows = [], []
    for ags, city in zip(cities.ags, cities.city):
        y, inside = target(ags)
        b = np.load(C.GRID / "ghsl" / f"{ags}.npz")["bounds"]
        tr = from_origin(b[0], b[3], C.RES, C.RES)
        rec = {}
        for k, (a, atr) in src.items():
            dst = np.full(y.shape, np.nan, "float32")
            reproject(a, dst, src_transform=atr, src_crs="EPSG:3034", src_nodata=np.nan,
                      dst_transform=tr, dst_crs=C.CRS, dst_nodata=np.nan, resampling=Resampling.nearest)
            rec[k] = dst
        yb = blocks(np.where(inside, y, np.nan))
        cov = np.isfinite(yb).mean((1, 3))
        ok = cov >= 0.5
        d = dict(suhi=np.nanmean(yb, (1, 3))[ok])
        for k in VARS:
            d[k] = np.nanmean(blocks(rec[k]), (1, 3))[ok]
        df = pd.DataFrame(d).dropna(); df["ags"], df["city"] = ags, city
        cells.append(df)
        rows.append(dict(ags=ags, city=city, n=len(df), suhi=df.suhi.mean(),
                         **{k: df[k].mean() for k in VARS},
                         **{f"rho_{k}": spearmanr(df.suhi, df[k])[0] if len(df) > 10 else np.nan for k in VARS}))
    cells = pd.concat(cells); cities_v = pd.DataFrame(rows)
    cells.to_csv(C.OUT / "val_uhimap_cells.csv", index=False, float_format="%.4f")
    cities_v.to_csv(C.OUT / "val_uhimap_cities.csv", index=False, float_format="%.4f")
    for k in VARS:
        print(f"{k:12s} pooled 1 km rho {spearmanr(cells.suhi, cells[k])[0]:.2f} (n={len(cells)}) | "
              f"within-city median rho {cities_v[f'rho_{k}'].median():.2f} "
              f"[p10 {cities_v[f'rho_{k}'].quantile(.1):.2f}] | between-city rho {spearmanr(cities_v.suhi, cities_v[k])[0]:.2f}")


if __name__ == "__main__":
    main()
