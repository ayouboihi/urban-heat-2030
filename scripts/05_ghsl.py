"""GHSL R2023A built-up layers on each city's 100 m grid (warped from Mollweide 100 m, bilinear).

- built_h:  average net building height 2018 (m)
- built_s_<year>: built-up surface share of the cell, 2015/2020/2025/2030 (2025 and 2030 are JRC projections)
- built_v_<year>: built-up volume per cell (m3), 2020/2030
Output: data/grid/ghsl/<AGS>.npz
"""
import sys, zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

SRC = C.RAW / "ghsl"
OUTDIR = C.GRID / "ghsl"
LAYERS = {
    "built_h": "GHS_BUILT_H_ANBH_E2018",
    "built_s_2015": "GHS_BUILT_S_E2015", "built_s_2020": "GHS_BUILT_S_E2020",
    "built_s_2025": "GHS_BUILT_S_E2025", "built_s_2030": "GHS_BUILT_S_E2030",
    "built_v_2020": "GHS_BUILT_V_E2020", "built_v_2030": "GHS_BUILT_V_E2030",
}


def tiles(prefix):
    paths = []
    for z in sorted(SRC.glob(f"{prefix}_GLOBE_R2023A_54009_100_V1_0_R*.zip")):
        with zipfile.ZipFile(z) as zz:
            tif = [n for n in zz.namelist() if n.endswith(".tif")][0]
        paths.append(f"/vsizip/{z.as_posix()}/{tif}")
    return paths


def warp(paths, b):
    ny, nx = int((b[3] - b[1]) // C.RES), int((b[2] - b[0]) // C.RES)
    dst = np.full((ny, nx), np.nan, "float32")
    tr = from_origin(b[0], b[3], C.RES, C.RES)
    for p in paths:                       # tiles do not overlap: combine, ignoring NaN
        with rasterio.open(p) as s:
            tmp = np.full_like(dst, np.nan)
            reproject(rasterio.band(s, 1), tmp, dst_transform=tr, dst_crs=C.CRS,
                      resampling=Resampling.bilinear, src_nodata=s.nodata, dst_nodata=np.nan)
            dst = np.fmax(dst, tmp)
    return np.nan_to_num(dst)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    srcs = {k: tiles(v) for k, v in LAYERS.items()}
    assert all(len(v) == 4 for v in srcs.values()), {k: len(v) for k, v in srcs.items()}
    cities = gpd.read_file(C.GRID / "cities.gpkg")
    for row in cities.itertuples():
        out = OUTDIR / f"{row.AGS}.npz"
        if out.exists():
            continue
        b = (row.xmin, row.ymin, row.xmax, row.ymax)
        f = {k: warp(p, b) for k, p in srcs.items()}
        for k in [k for k in f if k.startswith("built_s")]:
            f[k] = f[k] / (C.RES * C.RES)        # m2 per cell -> share of cell
        np.savez_compressed(out, bounds=np.array(b), **f)
        print(f"{row.GEN:<24} h={np.nanmean(f['built_h']):.1f} m  "
              f"S2020={f['built_s_2020'].mean():.3f}  S2030={f['built_s_2030'].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
