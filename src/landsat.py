"""Landsat 8/9 Collection 2 Level-2 surface temperature and reflectance for one city window.

Each scene is read at 20 m on a grid aligned to the 100 m Zensus grid (nearest resampling of the
30 m product), masked with QA_PIXEL, then averaged to 100 m cells (>= 50 % valid sub-pixels).
"""
import numpy as np
import planetary_computer
import pystac_client
import stackstac
from pyproj import Transformer

from . import config as C

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
FINE = 20                        # read resolution, divides 100 m
K = C.RES // FINE                # 5 x 5 fine pixels per 100 m cell
BANDS = ["lwir11", "qa_pixel", "red", "nir08", "swir16"]
# QA_PIXEL bits: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow, 5 snow
BAD_BITS = sum(1 << b for b in (0, 1, 2, 3, 4, 5))


def window_latlon(bounds):
    t = Transformer.from_crs(C.CRS, "EPSG:4326", always_xy=True)
    xs, ys = t.transform([bounds[0], bounds[2], bounds[0], bounds[2]],
                         [bounds[1], bounds[1], bounds[3], bounds[3]])
    return [min(xs), min(ys), max(xs), max(ys)]


def search(bounds, year):
    cat = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    items = cat.search(
        collections=["landsat-c2-l2"], bbox=window_latlon(bounds),
        datetime=f"{year}-{C.SUMMER[0]}/{year}-{C.SUMMER[1]}",
        query={"eo:cloud_cover": {"lt": C.MAX_CLOUD}, "platform": {"in": ["landsat-8", "landsat-9"]}},
    ).item_collection()
    # one item per acquisition date and path/row; keep all (adjacent rows overlap a city)
    return items


def coarsen(a, valid):
    """Mean of valid 20 m pixels in each 100 m cell; NaN where < 50 % valid."""
    ny, nx = a.shape[0] // K, a.shape[1] // K
    a = np.where(valid, a, 0.0)[: ny * K, : nx * K].reshape(ny, K, nx, K)
    v = valid[: ny * K, : nx * K].reshape(ny, K, nx, K)
    n = v.sum((1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = a.sum((1, 3)) / n
    m[n < K * K / 2] = np.nan
    return m.astype("float32")


def scenes(bounds, year):
    """Yield (date, platform, lst_C, ndvi, ndbi, mndwi_like) at 100 m for each usable scene."""
    items = search(bounds, year)
    if len(items) == 0:
        return
    da = stackstac.stack(
        items, assets=BANDS, epsg=3035, resolution=FINE, bounds=tuple(bounds),
        dtype="float64", fill_value=0.0, rescale=False, chunksize=2048,
        snap_bounds=False,
    )
    # several items can share one date (adjacent rows): merge them per date
    dates = np.array([str(t)[:10] for t in da.time.values])
    for d in sorted(set(dates)):
        sub = da.isel(time=np.where(dates == d)[0])
        try:
            arr = sub.values                               # (t, band, y, x)
        except RuntimeError as e:                          # corrupt/unreadable asset: skip this date
            print(f"    skip {d}: {str(e)[:120]}", flush=True)
            continue
        # first valid observation per pixel among same-date items
        st, qa = arr[:, 0], arr[:, 1].astype("uint16")
        ok = (st > 0) & ((qa & BAD_BITS) == 0)
        idx = np.argmax(ok, axis=0)
        take = lambda b: np.take_along_axis(arr[:, b], idx[None], 0)[0]
        valid = ok.any(0)
        lst = take(0) * 0.00341802 + 149.0 - 273.15
        red, nir, swir = (take(b) * 2.75e-5 - 0.2 for b in (2, 3, 4))
        with np.errstate(invalid="ignore", divide="ignore"):
            ndvi = (nir - red) / (nir + red)
            ndbi = (swir - nir) / (swir + nir)
        plat = str(np.atleast_1d(sub.platform.values)[0]) if "platform" in sub.coords else ""
        yield d, plat, coarsen(lst, valid), coarsen(ndvi, valid), coarsen(ndbi, valid)
