"""Per-city change in hot days / summer days, 2026-2035 vs 2013-2022, from the NEX-GDDP-CMIP6 counts.

Each city takes the mean of the 3x3 0.25 deg cells around its centroid (~75 km), per model.
Delta method: projected = observed DWD climatology (city_context.csv) + model delta, clipped at 0.
Output: outputs/cmip6_city_deltas.csv (long: city x scenario x model) and
        outputs/cmip6_city_summary.csv (ensemble median, p10, p90 per city x scenario).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

D = C.GRID / "cmip6"
MODELS = ["ACCESS-CM2", "CNRM-ESM2-1", "EC-Earth3", "GFDL-ESM4", "IPSL-CM6A-LR",
          "MIROC6", "MPI-ESM1-2-HR", "MRI-ESM2-0", "NorESM2-MM", "UKESM1-0-LL"]
BASE, FUT = range(2013, 2023), range(2026, 2036)


def stack(m, s, years):
    arrs = []
    for y in years:
        sc = s if s != "base" else ("historical" if y <= 2014 else "ssp245")
        f = D / f"{m}_{sc}_{y}.npz"
        if not f.exists():
            return None
        arrs.append(np.load(f))
    return {k: np.mean([a[k] for a in arrs], 0) for k in ("hot", "summer")}, arrs[0]["lat"], arrs[0]["lon"]


def main():
    ctx = pd.read_csv(C.OUT / "city_context.csv", dtype={"ags": str})
    rows = []
    for m in MODELS:
        b = stack(m, "base", BASE)
        if b is None:
            print(m, "baseline incomplete, skipped"); continue
        (base, lat, lon) = b
        iy = np.abs(lat[:, None] - ctx.lat.values).argmin(0)
        ix = np.abs(lon[:, None] - ctx.lon.values).argmin(0)
        win = lambda a: np.array([a[max(i-1, 0):i+2, max(j-1, 0):j+2].mean() for i, j in zip(iy, ix)])
        for s in ("ssp245", "ssp585"):
            f = stack(m, s, FUT)
            if f is None:
                print(m, s, "incomplete, skipped"); continue
            fut = f[0]
            for k in ("hot", "summer"):
                d = win(fut[k]) - win(base[k])
                for a, c, v, bv in zip(ctx.ags, ctx.city, d, win(base[k])):
                    rows.append(dict(ags=a, city=c, scenario=s, model=m, var=k, base_model=bv, delta=v))
    df = pd.DataFrame(rows)
    df.to_csv(C.OUT / "cmip6_city_deltas.csv", index=False, float_format="%.3f")
    print("models used:", df.model.nunique(), "| rows", len(df))

    g = df.groupby(["ags", "city", "scenario", "var"]).delta
    summ = pd.concat({"median": g.median(), "p10": g.quantile(.1), "p90": g.quantile(.9), "n": g.size()}, axis=1).reset_index()
    obs = ctx.set_index("ags")[["hot_days", "summer_days"]].rename(columns={"hot_days": "hot", "summer_days": "summer"})
    summ["obs"] = [obs.loc[a, v] for a, v in zip(summ.ags, summ["var"])]
    for q in ("median", "p10", "p90"):
        summ[f"proj_{q}"] = (summ.obs + summ[q]).clip(lower=0)
    summ.to_csv(C.OUT / "cmip6_city_summary.csv", index=False, float_format="%.3f")
    print(summ.groupby(["scenario", "var"])[["obs", "median", "p10", "p90", "proj_median"]].mean().round(2))


if __name__ == "__main__":
    main()
