"""2030 scenario: surface heat (SUHI), hazard, exposure and heat-risk index per 100 m cell.

Scenario states are built in src/scenario.py. SUHI 2030 = observed SUHI (2013-2025) + model change,
so model error in the baseline cancels. The model is the mean of XGBoost and U-Net (best in the
leave-city-out test, scripts/09b_compare.py) when U-Net predictions exist (scripts/11a_unet_scenario.py),
else XGBoost alone.
  d_ghsl    : p30 - p20      GHSL 2030 projection (almost flat)
  d_lu      : lu - p20       + observed 2019-2023 LULC trend           [main: urban growth]
  d_green   : green - p20    + 10 pp canopy on the hottest fifth       [adaptation]
  d_clim_*  : clim_* - p20   + 2030 hot days as city context           [sensitivity only: the hot-days
              effect is learned across cities, a space-for-time swap]
Hazard  H = 0.5 * scaled SUHI + 0.5 * scaled city hot days (2030: + CMIP6 median delta)
Exposure E = scaled log(1 + population), Sensitivity S = share of residents aged 65+ (Zensus 2022)
Scales are fixed on the 2020 distribution of all populated cells (p1-p99), so 2030 can exceed 1.
HRI = H * E * S on populated cells. Population and age structure are held at 2022 (see DESIGN.md).
Output: data/grid/scenario/<AGS>.npz, outputs/city_2030.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.features import target
from src.scenario import SSPS, climate_proj, stacks

OUT = C.GRID / "scenario"


def predict(model, X):
    F, ny, nx = X.shape
    return model.predict(X.reshape(F, -1).T).reshape(ny, nx)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = xgb.XGBRegressor(); model.load_model(C.OUT / "xgb_final.json")
    ctx = pd.read_csv(C.OUT / "city_context.csv", dtype={"ags": str}).set_index("ags")
    proj = climate_proj()
    cm = pd.read_csv(C.OUT / "cmip6_city_summary.csv", dtype={"ags": str})
    dhot = cm[cm["var"] == "hot"].pivot_table(index="ags", columns="scenario", values="median")
    n_ens = 0

    cells = {}
    for ags in ctx.index:
        y, inside = target(ags)
        z = np.load(C.GRID / "zensus" / f"{ags}.npz")
        S, add = stacks(ags, proj)
        P = {k: predict(model, X) for k, X in S.items()}
        uf = C.GRID / "scenario_unet" / f"{ags}.npz"
        if uf.exists():
            u = np.load(uf); P = {k: (P[k] + u[k]) / 2 for k in P}; n_ens += 1
        d = lambda k: (P[k] - P["p20"]).astype("float32")
        rec = dict(suhi_obs=y, inside=inside, pop=np.nan_to_num(z["pop"]), share65=z["share65"],
                   d_ghsl=d("p30"), d_lu=d("lu"), d_green=d("green"), green_add=add,
                   **{f"d_clim_{s}": d(f"clim_{s}") for s in SSPS})
        cells[ags] = rec
        print(ags, ctx.loc[ags, "city"], f"d_lu built-cell mean {np.nanmean(rec['d_lu'][inside & (rec['pop'] > 0)]):+.3f} K", flush=True)
    print(f"model: {'XGBoost + U-Net' if n_ens else 'XGBoost'} ({n_ens}/{len(cells)} cities with U-Net)")

    # national scaling on 2020 populated cells inside the cities
    allv = lambda f: np.concatenate([f(a, r)[(r["inside"]) & (r["pop"] > 0)].ravel() for a, r in cells.items()])
    def scaler(v):
        lo, hi = np.nanpercentile(v, [1, 99]); return lambda x: (x - lo) / (hi - lo)
    sS = scaler(allv(lambda a, r: r["suhi_obs"]))
    sH = scaler(allv(lambda a, r: np.full(r["pop"].shape, ctx.loc[a, "hot_days"])))
    sE = scaler(allv(lambda a, r: np.log1p(r["pop"])))

    rows = []
    for ags, r in cells.items():
        m = r["inside"] & (r["pop"] > 0) & np.isfinite(r["suhi_obs"])   # a few populated cells have no clear Landsat data
        S = np.nan_to_num(r["share65"]) / 100
        E = np.clip(sE(np.log1p(r["pop"])), 0, None)
        hot = ctx.loc[ags, "hot_days"]
        out = dict(suhi_2020=r["suhi_obs"], suhi_2030=r["suhi_obs"] + r["d_lu"], suhi_2030_green=r["suhi_obs"] + r["d_green"])
        out["hri_2020"] = (0.5 * sS(out["suhi_2020"]) + 0.5 * sH(hot)) * E * S
        row = dict(ags=ags, city=ctx.loc[ags, "city"], pop=r["pop"][r["inside"]].sum(), pop_cov=r["pop"][m].sum() / r["pop"][r["inside"]].sum(),
                   suhi_popw_2020=np.average(out["suhi_2020"][m], weights=r["pop"][m]),
                   d_ghsl_popw=np.average(r["d_ghsl"][m], weights=r["pop"][m]),
                   d_lu_popw=np.average(r["d_lu"][m], weights=r["pop"][m]),
                   d_green_popw=np.average(r["d_green"][m], weights=r["pop"][m]),
                   green_ha=r["green_add"].sum(),
                   hot_2020=hot, hri_2020=np.average(out["hri_2020"][m], weights=r["pop"][m]))
        for s in ("ssp245", "ssp585"):
            h30 = hot + dhot.loc[ags, s]
            out[f"hri_2030_{s}"] = (0.5 * sS(out["suhi_2030"]) + 0.5 * sH(h30)) * E * S
            row[f"hot_2030_{s}"] = h30
            row[f"d_clim_popw_{s}"] = np.average(r[f"d_clim_{s}"][m], weights=r["pop"][m])
            row[f"hri_2030_{s}"] = np.average(out[f"hri_2030_{s}"][m], weights=r["pop"][m])
            out[f"hri_2030_{s}_green"] = (0.5 * sS(out["suhi_2030_green"]) + 0.5 * sH(h30)) * E * S
            row[f"hri_2030_{s}_green"] = np.average(out[f"hri_2030_{s}_green"][m], weights=r["pop"][m])
        row["pop_suhi_gt5_2020"] = r["pop"][m & (out["suhi_2020"] > 5)].sum()
        row["pop_suhi_gt5_2030"] = r["pop"][m & (out["suhi_2030"] > 5)].sum()
        row["pop_suhi_gt5_2030_green"] = r["pop"][m & (out["suhi_2030_green"] > 5)].sum()
        rows.append(row)
        np.savez_compressed(OUT / f"{ags}.npz", inside=r["inside"], pop=r["pop"].astype("float32"),
                            d_ghsl=r["d_ghsl"], d_lu=r["d_lu"], d_green=r["d_green"], green_add=r["green_add"],
                            d_clim_ssp245=r["d_clim_ssp245"], d_clim_ssp585=r["d_clim_ssp585"],
                            **{k: np.where(m | (k.startswith("suhi")), v, np.nan).astype("float32") for k, v in out.items()})

    df = pd.DataFrame(rows).sort_values("hri_2030_ssp245", ascending=False)
    df.to_csv(C.OUT / "city_2030.csv", index=False, float_format="%.4f")
    print(df[["city", "suhi_popw_2020", "d_ghsl_popw", "d_lu_popw", "d_green_popw", "d_clim_popw_ssp245",
              "hot_2020", "hot_2030_ssp245", "hri_2020", "hri_2030_ssp245", "hri_2030_ssp245_green"]].head(15).round(3).to_string(index=False))
    print("\nall cities (popw mean): d_ghsl %+.3f | d_lu %+.3f | d_green %+.3f K | greened %.0f ha"
          % (df.d_ghsl_popw.mean(), df.d_lu_popw.mean(), df.d_green_popw.mean(), df.green_ha.sum()))
    print("people with SUHI > 5 K: %.2f M (2020) -> %.2f M (2030 trend) -> %.2f M (2030 + greening)"
          % (df.pop_suhi_gt5_2020.sum() / 1e6, df.pop_suhi_gt5_2030.sum() / 1e6, df.pop_suhi_gt5_2030_green.sum() / 1e6))
    print("largest urban-growth change:"); print(df.sort_values("d_lu_popw")[["city", "d_lu_popw", "d_green_popw"]].tail(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
