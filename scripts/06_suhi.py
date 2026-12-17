"""Surface urban heat island (SUHI) per 100 m cell with a comparable rural reference for every city.

Reference cells (per city): outside the municipal boundary, cropland + grassland >= 80 %,
built-up < 5 %, water < 5 % (ESA WorldCover 2021), NDVI >= 0.5 in that scene. Forest is excluded because at the Landsat
overpass (~10:30) forest is several kelvin cooler than open land, and its share around cities varies.
Per scene: LST of the reference cells is regressed on elevation (lapse rate clipped to
[-10, 0] K/km), and SUHI = LST - (a + b * elevation of the cell), i.e. elevation-corrected.

Outputs: data/grid/suhi/<AGS>.npz (suhi per year = median of scenes, mean over years),
         outputs/scenes.csv (one row per city-scene with reference diagnostics),
         outputs/city_suhi.csv (city indicators: built-up cells, population-weighted)
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

OUTDIR = C.GRID / "suhi"
MIN_REF = 200
MIN_NDVI = 0.5   # green open land in that scene (excludes harvested, bare fields)


def reference_mask(s, inside, strict=True):
    open_land = s["wc_crop"] + s["wc_grass"]
    thr = 0.8 if strict else 0.6
    return (~inside) & (open_land >= thr) & (s["wc_built"] < 0.05) & (s["wc_water"] < 0.05)


def fit_reference(lst, elev, ref, ndvi):
    m = ref & np.isfinite(lst) & np.isfinite(elev) & (ndvi >= MIN_NDVI)
    t, e = lst[m], elev[m]
    if t.size < MIN_REF:
        return None
    lo, hi = np.percentile(t, [5, 95])
    k = (t >= lo) & (t <= hi)
    t, e = t[k], e[k]
    if np.ptp(e) >= 50:
        b, a = np.polyfit(e, t, 1)
        b = float(np.clip(b, -0.010, 0.0))
    else:
        b = 0.0
    a = float(np.median(t - b * e))
    return a, b, int(m.sum())


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    scene_rows, city_rows = [], []
    for c in gpd.read_file(C.GRID / "cities.gpkg").itertuples():
        s = np.load(C.GRID / "static" / f"{c.AGS}.npz")
        zz = np.load(C.GRID / "zensus" / f"{c.AGS}.npz")
        elev = s["elev"]
        per_year, n_year = [], []
        inside = None
        for y in C.YEARS:
            z = np.load(C.GRID / "landsat" / c.AGS / f"{y}.npz")
            inside = z["inside"]
            strict = reference_mask(s, inside, True)
            loose = reference_mask(s, inside, False)
            ys = []
            for i, d in enumerate(z["date"]):
                lst = z["lst"][i].astype("float32")
                ndvi = z["ndvi"][i].astype("float32")
                ref, kind = strict, "strict"
                fit = fit_reference(lst, elev, ref, ndvi)
                if fit is None:
                    ref, kind = loose, "loose"
                    fit = fit_reference(lst, elev, ref, ndvi)
                if fit is None:
                    continue
                a, b, n = fit
                ys.append(lst - (a + b * elev))
                scene_rows.append(dict(city=c.GEN, ags=c.AGS, date=d, platform=z["platform"][i],
                                       clear=z["clear"][i], ref_kind=kind, n_ref=n, ref_T=a + b * np.nanmedian(elev[inside]),
                                       lapse_K_per_km=b * 1000, old_rural=z["rural"][i]))
            n_year.append(len(ys))
            per_year.append(np.nanmedian(np.stack(ys), 0) if ys else np.full(elev.shape, np.nan, "float32"))
        per_year = np.stack(per_year).astype("float32")
        with np.errstate(all="ignore"):
            mean = np.nanmean(per_year, 0)
        np.savez_compressed(OUTDIR / f"{c.AGS}.npz", years=np.array(C.YEARS), suhi_year=per_year.astype("float16"),
                            suhi_mean=mean, n_scenes=np.array(n_year), inside=inside)
        built = inside & (s["wc_built"] >= 0.5) & np.isfinite(mean)
        pop = np.where(inside & np.isfinite(mean), zz["pop"], 0)
        city_rows.append(dict(
            city=c.GEN, ags=c.AGS, pop2022=c.pop2022, scenes=int(sum(n_year)),
            suhi_all=np.nanmean(mean[inside]), suhi_built=np.nanmean(mean[built]),
            suhi_popw=np.nansum(np.nan_to_num(mean) * pop) / pop.sum(),
            suhi_built_p90=np.nanpercentile(mean[built], 90),
            built_share=built.sum() / inside.sum(), forest_share=np.nanmean(s["wc_tree"][inside]),
        ))
        print(f"{c.GEN:<24} built {city_rows[-1]['suhi_built']:5.2f}  popw {city_rows[-1]['suhi_popw']:5.2f}", flush=True)
    pd.DataFrame(scene_rows).to_csv(C.OUT / "scenes.csv", index=False, float_format="%.3f")
    pd.DataFrame(city_rows).sort_values("suhi_popw", ascending=False).to_csv(
        C.OUT / "city_suhi.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
