"""Layers and data for the interactive web map (docs/, GitHub Pages).

For each city, four 100 m layers are warped from EPSG:3035 to Web Mercator and written as small palette PNGs
(transparent outside the city): surface heat island today, change by 2030 (land-cover trend), effect of the
canopy scenario, heat-risk index 2030 (SSP2-4.5). City metrics and legends go to docs/data/meta.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

DOCS = C.ROOT / "docs"
LAYERS = DOCS / "layers"
HEAT = ["#fdf1e9", "#fbd9c1", "#f9c39f", "#f6a273", "#f47230", "#db5f24", "#c2501a", "#9e3f13", "#7a2e0b"]
DIV = ["#0e3d7e", "#2370cd", "#519ced", "#9dc8f7", "#efefef", "#f6b896", "#f18a59", "#d0503a", "#a3201f"]
RISK = ["#f2eefb", "#d9cff5", "#bba9ec", "#9b82e0", "#7b5bd2", "#5f3fb8", "#472d94", "#311f6c"]
LAYER_DEF = {   # key: (breaks, colours, legend label)
    "suhi": ([1, 2, 3, 4, 5, 6, 7, 8], HEAT, "Surface heat island, summer 2013–2025 (K)"),
    "d2030": ([-.6, -.3, -.15, -.05, .05, .15, .3, .6], DIV, "Change by 2030 from the land-cover trend (K)"),
    "green": ([-.6, -.3, -.15, -.05, .05, .15, .3, .6], DIV, "Effect of +10 % tree canopy on the hottest fifth (K)"),
    "hri": (None, RISK, "Heat-risk index 2030, SSP2-4.5 (hazard × exposure × age 65+)"),
}


def save_png(a, breaks, cols, path):
    idx = np.where(np.isnan(a), 0, 1 + np.digitize(np.nan_to_num(a), breaks)).astype(np.uint8)
    im = Image.fromarray(idx, mode="P")
    pal = [0, 0, 0]
    for c in cols:
        pal += [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    im.putpalette(pal + [0] * (768 - len(pal)))
    im.save(path, transparency=0, optimize=True)


def main():
    LAYERS.mkdir(parents=True, exist_ok=True); (DOCS / "data").mkdir(exist_ok=True)
    ctx = pd.read_csv(C.OUT / "city_context.csv", dtype={"ags": str}).set_index("ags")
    c30 = pd.read_csv(C.OUT / "city_2030.csv", dtype={"ags": str}).set_index("ags")
    cv = pd.read_csv(C.OUT / "cv_compare.csv", dtype={"ags": str}).set_index("ags")
    val = pd.read_csv(C.OUT / "val_uhimap_cities.csv", dtype={"ags": str}).set_index("ags")
    # national class breaks of the heat-risk index: deciles 20..90 of 2030 populated cells
    allh = np.concatenate([np.load(C.GRID / "scenario" / f"{a}.npz")["hri_2030_ssp245"].ravel() for a in ctx.index])
    hb = [round(float(v), 4) for v in np.nanpercentile(allh, [30, 50, 70, 80, 90, 95, 98])]
    LAYER_DEF["hri"] = (hb, RISK, LAYER_DEF["hri"][2])
    to_ll = Transformer.from_crs(3857, 4326, always_xy=True)
    cities = []
    for ags in ctx.index:
        z = np.load(C.GRID / "scenario" / f"{ags}.npz")
        b = np.load(C.GRID / "ghsl" / f"{ags}.npz")["bounds"]
        ins = z["inside"]
        r, c = np.where(ins)                                   # crop to the city (Hamburg: drop the empty sea window)
        from scipy import ndimage
        lab, n = ndimage.label(ins)
        main_part = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
        r, c = np.where(main_part)
        r0, r1, c0, c1 = max(r.min() - 5, 0), r.max() + 6, max(c.min() - 5, 0), c.max() + 6
        sl = (slice(r0, r1), slice(c0, c1))
        ny, nx = r1 - r0, c1 - c0
        x0, y1 = b[0] + c0 * C.RES, b[3] - r0 * C.RES
        src_tr = from_origin(x0, y1, C.RES, C.RES)
        dst_tr, w, h = calculate_default_transform(C.CRS, 3857, nx, ny, x0, y1 - ny * C.RES, x0 + nx * C.RES, y1, resolution=100)
        layers = {"suhi": z["suhi_2020"], "d2030": z["d_lu"], "green": z["d_green"] - z["d_lu"], "hri": z["hri_2030_ssp245"]}
        for k, a in layers.items():
            a = np.where(ins, a, np.nan)[sl].astype("float32")
            out = np.full((h, w), np.nan, "float32")
            reproject(a, out, src_transform=src_tr, src_crs=C.CRS, dst_transform=dst_tr, dst_crs=3857,
                      resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
            br, cols, _ = LAYER_DEF[k]
            save_png(out, br, cols, LAYERS / f"{k}_{ags}.png")
        (w0, s0), (e0, n0) = to_ll.transform(dst_tr.c, dst_tr.f + h * dst_tr.e), to_ll.transform(dst_tr.c + w * dst_tr.a, dst_tr.f)
        rr, q = c30.loc[ags], cv.loc[ags]
        cities.append(dict(
            ags=ags, name=ctx.loc[ags, "city"], lat=round(ctx.loc[ags, "lat"], 4), lon=round(ctx.loc[ags, "lon"], 4),
            bounds=[[round(s0, 5), round(w0, 5)], [round(n0, 5), round(e0, 5)]], pop=int(rr["pop"]),
            suhi=round(rr.suhi_popw_2020, 2), d_lu=round(rr.d_lu_popw, 3), d_green=round(rr.d_green_popw, 3),
            hot=round(rr.hot_2020, 1), hot245=round(rr.hot_2030_ssp245, 1), hot585=round(rr.hot_2030_ssp585, 1),
            hri20=round(rr.hri_2020, 4), hri245=round(rr.hri_2030_ssp245, 4), hri245g=round(rr.hri_2030_ssp245_green, 4),
            p5_20=int(rr.pop_suhi_gt5_2020), p5_30=int(rr.pop_suhi_gt5_2030), p5_30g=int(rr.pop_suhi_gt5_2030_green),
            green_ha=round(float(rr.green_ha)), r2=round(q.r2_ens, 3), rho_dwd=round(val.loc[ags, "rho_uhi_daymax"], 2)))
    summ = pd.read_csv(C.OUT / "cv_compare_summary.csv").set_index("model")
    meta = dict(layers={k: dict(breaks=v[0], colors=v[1], label=v[2]) for k, v in LAYER_DEF.items()},
                cities=sorted(cities, key=lambda d: -d["hri245"]),
                skill={k: dict(r2=round(summ.loc[k, "r2_pooled"], 3), rmse=round(summ.loc[k, "rmse"], 2)) for k in summ.index},
                totals=dict(pop=int(c30["pop"].sum()), p5_20=int(c30.pop_suhi_gt5_2020.sum()),
                            p5_30=int(c30.pop_suhi_gt5_2030.sum()), p5_30g=int(c30.pop_suhi_gt5_2030_green.sum()),
                            green_ha=int(c30.green_ha.sum())))
    (DOCS / "data" / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size = sum(p.stat().st_size for p in LAYERS.glob("*.png")) / 1e6
    print(f"{len(cities)} cities, {len(list(LAYERS.glob('*.png')))} layers, {size:.1f} MB")


if __name__ == "__main__":
    main()
