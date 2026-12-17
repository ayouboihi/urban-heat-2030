"""City-level context: background climate (DWD 1 km grids), size and position of each city.

These scalars are broadcast to every cell of a city as predictors, so the model can learn why the
same urban form is hotter (relative to its surroundings) in some cities than in others.
Output: outputs/city_context.csv
"""
import gzip, sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

DWD = C.RAW / "dwd"
YEARS = range(2013, 2026)


def read_asc(path):
    with gzip.open(path, "rt") as f:
        h = [f.readline().split() for _ in range(6)]
        hdr = {k.upper(): float(v) for k, v in h}
        a = np.loadtxt(f, dtype="float32")
    a[a == hdr["NODATA_VALUE"]] = np.nan
    return a, hdr


def sample(a, hdr, x, y):
    j = ((x - hdr["XLLCORNER"]) // hdr["CELLSIZE"]).astype(int)
    i = (a.shape[0] - 1 - (y - hdr["YLLCORNER"]) // hdr["CELLSIZE"]).astype(int)
    ok = (i >= 0) & (i < a.shape[0]) & (j >= 0) & (j < a.shape[1])
    return np.nanmean(a[i[ok], j[ok]])


def main():
    cities = gpd.read_file(C.GRID / "cities.gpkg")
    to_gk = Transformer.from_crs(C.CRS, "EPSG:31467", always_xy=True)
    to_ll = Transformer.from_crs(C.CRS, "EPSG:4326", always_xy=True)
    pts = {}
    for c in cities.itertuples():
        s = np.load(C.GRID / "static" / f"{c.AGS}.npz")
        z = np.load(C.GRID / "suhi" / f"{c.AGS}.npz")
        built = z["inside"] & (s["wc_built"] >= 0.5)
        ii, jj = np.nonzero(built)
        x = c.xmin + (jj + 0.5) * C.RES; y = c.ymax - (ii + 0.5) * C.RES
        pts[c.AGS] = to_gk.transform(x, y)
    clim = {k: {a: [] for a in pts} for k in ("summer_days", "hot_days")}
    for var in clim:
        for yr in YEARS:
            f = next((DWD / var).glob(f"*_{yr}_17.asc.gz"))
            a, hdr = read_asc(f)
            for ags, (gx, gy) in pts.items():
                clim[var][ags].append(sample(a, hdr, np.asarray(gx), np.asarray(gy)))
    rows = []
    for c in cities.itertuples():
        lon, lat = to_ll.transform(c.geometry.centroid.x, c.geometry.centroid.y)
        s = np.load(C.GRID / "static" / f"{c.AGS}.npz")
        z = np.load(C.GRID / "suhi" / f"{c.AGS}.npz")
        rows.append(dict(ags=c.AGS, city=c.GEN, lat=lat, lon=lon, log_pop=np.log10(c.pop2022),
                         city_built=np.nanmean(s["wc_built"][z["inside"]]),
                         summer_days=np.mean(clim["summer_days"][c.AGS]), hot_days=np.mean(clim["hot_days"][c.AGS]),
                         elev_city=np.nanmedian(s["elev"][z["inside"]])))
    df = pd.DataFrame(rows)
    df.to_csv(C.OUT / "city_context.csv", index=False, float_format="%.4f")
    suhi = pd.read_csv(C.OUT / "city_suhi.csv", dtype={"ags": str})[["ags", "suhi_popw", "suhi_built"]]
    m = df.merge(suhi, on="ags")
    print(m.drop(columns=["ags", "city"]).corr(method="spearman")[["suhi_popw", "suhi_built"]].round(2).to_string())


if __name__ == "__main__":
    main()
