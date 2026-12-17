"""Static and slowly-changing predictors on each city's 100 m grid (Planetary Computer, no login).

- ESA WorldCover 2021 (10 m): cover fractions per 100 m cell (tree, grass/shrub, crop, built, bare, water)
- Esri/IO annual LULC 2017-2023 (10 m): built and tree fractions per year (urban change trend)
- Copernicus DEM GLO-30: elevation, slope, elevation relative to the city median
- Context: 300 m and 1 km neighbourhood means, distance to water and to large green areas
Output: data/grid/static/<AGS>.npz  (resumable)
"""
import sys, time
from pathlib import Path

import geopandas as gpd
import numpy as np
import planetary_computer
import pystac_client
import stackstac
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.landsat import window_latlon, STAC_URL

OUTDIR = C.GRID / "static"
WC = {"tree": [10], "grass": [20, 30], "crop": [40], "built": [50], "bare": [60], "water": [80, 90]}
LULC_YEARS = list(range(2017, 2024))


def read(collection, asset, b, res, query=None, datetime=None, resampling="nearest"):
    from rasterio.enums import Resampling
    cat = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    items = cat.search(collections=[collection], bbox=window_latlon(b), datetime=datetime,
                       query=query).item_collection()
    da = stackstac.stack(items, assets=[asset], epsg=3035, resolution=res, bounds=tuple(b),
                         dtype="float32", fill_value=np.float32(np.nan), rescale=False,
                         snap_bounds=False, resampling=getattr(Resampling, resampling))
    return stackstac.mosaic(da, dim="time").isel(band=0).values


def fractions(cls, k, groups):
    ny, nx = cls.shape[0] // k, cls.shape[1] // k
    c = cls[: ny * k, : nx * k].reshape(ny, k, nx, k)
    n = np.isfinite(c).sum((1, 3)).astype("float32")
    with np.errstate(invalid="ignore", divide="ignore"):
        return {g: (np.isin(c, v).sum((1, 3)) / n).astype("float32") for g, v in groups.items()}


def block_mean(a, k):
    ny, nx = a.shape[0] // k, a.shape[1] // k
    return np.nanmean(a[: ny * k, : nx * k].reshape(ny, k, nx, k), (1, 3)).astype("float32")


def nbr(a, cells):
    a = np.nan_to_num(a)
    return ndimage.uniform_filter(a, size=cells, mode="nearest").astype("float32")


def do_city(row):
    out = OUTDIR / f"{row.AGS}.npz"
    if out.exists():
        return "skip"
    b = (row.xmin, row.ymin, row.xmax, row.ymax)
    f = {}
    wc = read("esa-worldcover", "map", b, 10, datetime="2021")
    f.update({f"wc_{k}": v for k, v in fractions(wc, 10, WC).items()})
    built, tree = [], []
    for y in LULC_YEARS:
        lc = read("io-lulc-annual-v02", "data", b, 10, datetime=str(y))
        fr = fractions(lc, 10, {"built": [7], "tree": [2]})
        built.append(fr["built"]); tree.append(fr["tree"])
    f["lulc_built"] = np.stack(built); f["lulc_tree"] = np.stack(tree)
    dem = read("cop-dem-glo-30", "data", b, 20, resampling="bilinear")
    elev = block_mean(dem, 5)
    gy, gx = np.gradient(np.nan_to_num(elev, nan=np.nanmean(elev)), C.RES)
    f["elev"] = elev
    f["slope"] = np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")
    f["elev_rel"] = (elev - np.nanmedian(elev)).astype("float32")
    for k in ("wc_built", "wc_tree", "wc_water", "wc_grass"):
        f[k + "_300m"] = nbr(f[k], 3)
        f[k + "_1km"] = nbr(f[k], 11)
    water = np.nan_to_num(f["wc_water"]) > 0.5
    lab, n = ndimage.label(np.nan_to_num(f["wc_tree"] + f["wc_grass"]) > 0.6)
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    big_green = np.isin(lab, 1 + np.where(sizes >= 10)[0])      # >= 10 ha of green
    f["dist_water"] = (ndimage.distance_transform_edt(~water) * C.RES).astype("float32")
    f["dist_green"] = (ndimage.distance_transform_edt(~big_green) * C.RES).astype("float32")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, lulc_years=np.array(LULC_YEARS), bounds=np.array(b), **f)
    return f"{elev.shape}"


def main():
    cities = gpd.read_file(C.GRID / "cities.gpkg")
    if len(sys.argv) > 1:
        cities = cities[cities.AGS.isin(sys.argv[1:])]
    for row in cities.itertuples():
        t0 = time.time()
        for attempt in range(3):
            try:
                r = do_city(row); break
            except (IndexError, KeyError, TypeError, ValueError):
                raise
            except Exception as e:
                r = f"error {type(e).__name__}: {e}"[:200]; time.sleep(20 * (attempt + 1))
        print(f"{row.GEN:<24} {r}  {time.time() - t0:5.0f}s", flush=True)


if __name__ == "__main__":
    main()
