"""Per-scene summer LST and surface urban heat island (SUHI) at 100 m for every city and year.

A first-pass SUHI = LST - median LST of vegetated (NDVI > 0.4) cells in the 3 km rural ring is stored here;
the SUHI used in the study is recomputed in scripts/06_suhi.py (cropland/grass reference, elevation-corrected).
A scene is kept if >= 50 % of the city's cells are clear and the ring has >= 300 clear cells.
Output: data/grid/landsat/<AGS>/<year>.npz (resumable: existing files are skipped).

Usage: ./run.sh scripts/02_landsat.py [AGS ...] [--years 2022 2023]
"""
import argparse, sys, time
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio import features
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src import landsat

OUTDIR = C.GRID / "landsat"


def city_mask(geom, b):
    ny, nx = int((b[3] - b[1]) // C.RES), int((b[2] - b[0]) // C.RES)
    tr = from_origin(b[0], b[3], C.RES, C.RES)
    return features.rasterize([(geom, 1)], out_shape=(ny, nx), transform=tr).astype(bool)


def do_city_year(row, year):
    out = OUTDIR / row.AGS / f"{year}.npz"
    if out.exists():
        return "skip"
    b = (row.xmin, row.ymin, row.xmax, row.ymax)
    inside = city_mask(row.geometry, b)
    recs = {k: [] for k in ("date", "platform", "lst", "suhi", "ndvi", "ndbi", "rural", "clear")}
    for d, plat, lst, ndvi, ndbi in landsat.scenes(b, year):
        lst, ndvi, ndbi = (a[: inside.shape[0], : inside.shape[1]] for a in (lst, ndvi, ndbi))
        clear = np.isfinite(lst[inside]).mean()
        ring = (~inside) & np.isfinite(lst) & (ndvi > 0.4)
        if clear < 0.5 or ring.sum() < 300:
            continue
        rural = float(np.median(lst[ring]))
        for k, v in (("date", d), ("platform", plat), ("lst", lst), ("suhi", lst - rural),
                     ("ndvi", ndvi), ("ndbi", ndbi), ("rural", rural), ("clear", clear)):
            recs[k].append(v)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(recs["date"])
    shape = inside.shape
    stack = lambda k: (np.stack(recs[k]) if n else np.empty((0, *shape))).astype("float16")
    np.savez_compressed(
        out, date=np.array(recs["date"]), platform=np.array(recs["platform"]),
        lst=stack("lst"), suhi=stack("suhi"), ndvi=stack("ndvi"), ndbi=stack("ndbi"),
        rural=np.array(recs["rural"]), clear=np.array(recs["clear"]), inside=inside,
        bounds=np.array(b),
    )
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ags", nargs="*")
    ap.add_argument("--years", nargs="*", type=int, default=C.YEARS)
    a = ap.parse_args()
    cities = gpd.read_file(C.GRID / "cities.gpkg")
    if a.ags:
        cities = cities[cities.AGS.isin(a.ags)]
    for row in cities.itertuples():
        for y in a.years:
            t0 = time.time()
            for attempt in range(3):
                try:
                    n = do_city_year(row, y)
                    break
                except (IndexError, KeyError, TypeError):
                    raise  # code bugs: fail fast
                except Exception as e:  # network hiccups on Planetary Computer
                    n = f"error {type(e).__name__}: {e}"[:200]
                    time.sleep(20 * (attempt + 1))
            print(f"{row.GEN:<24} {y}  scenes={n}  {time.time() - t0:5.0f}s", flush=True)


if __name__ == "__main__":
    main()
