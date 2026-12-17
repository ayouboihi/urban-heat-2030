"""Uncertainty and sensitivity of the 2030 heat-risk index (HRI), from the cells saved by 11_scenario.py.

Uncertainty (climate models): the HRI 2030 is recomputed with the hot-days change of each of the ten
CMIP6 models instead of the ensemble median -> per city p10 / p50 / p90 of the HRI change, and the share
of models in which a city is among the ten highest-risk cities.

Sensitivity (index design): the city ranking in 2030 (SSP2-4.5, ensemble median) is recomputed with
  - other hazard weights (SUHI share 0, 0.3, 0.7, 1 instead of 0.5),
  - no age term (S = 1),
  - linear instead of log population exposure,
and compared with the main index (Spearman rank correlation, overlap of the top 10).
Output: outputs/robust_climate.csv, outputs/robust_index.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

SC = C.GRID / "scenario"
SSPS = ("ssp245", "ssp585")


def load():
    ctx = pd.read_csv(C.OUT / "city_context.csv", dtype={"ags": str}).set_index("ags")
    cells = {}
    for ags in ctx.index:
        z, zz = np.load(SC / f"{ags}.npz"), np.load(C.GRID / "zensus" / f"{ags}.npz")
        pop = z["pop"].astype("float64"); base = z["inside"] & (pop > 0)
        m = base & np.isfinite(z["suhi_2020"])
        cells[ags] = dict(base=dict(suhi=z["suhi_2020"][base], pop=pop[base]),
                          suhi20=z["suhi_2020"][m], suhi30=z["suhi_2030"][m], pop=pop[m],
                          s65=np.nan_to_num(zz["share65"])[m] / 100, hot=ctx.loc[ags, "hot_days"])
    return ctx, cells


def scaler(v):
    lo, hi = np.nanpercentile(v, [1, 99]); return lambda x: (x - lo) / (hi - lo)


def main():
    ctx, cells = load()
    # same national scales as 11_scenario.py (2020, populated cells inside the cities)
    sS = scaler(np.concatenate([c["base"]["suhi"] for c in cells.values()]))
    sH = scaler(np.concatenate([np.full(c["base"]["pop"].size, c["hot"]) for c in cells.values()]))
    sE = scaler(np.concatenate([np.log1p(c["base"]["pop"]) for c in cells.values()]))
    sEl = scaler(np.concatenate([c["base"]["pop"] for c in cells.values()]))

    def hri(c, hot, suhi="suhi30", w=0.5, age=True, linpop=False):
        E = np.clip((sEl(c["pop"]) if linpop else sE(np.log1p(c["pop"]))), 0, None)
        S = c["s65"] if age else 1.0
        H = w * sS(c[suhi]) + (1 - w) * sH(hot)
        return np.average(H * E * S, weights=c["pop"])

    main_tab = pd.read_csv(C.OUT / "city_2030.csv", dtype={"ags": str}).set_index("ags")
    chk = pd.Series({a: hri(c, c["hot"], "suhi20") for a, c in cells.items()})
    err = (chk - main_tab.hri_2020.reindex(chk.index)).abs().max()
    assert err < 1e-3, f"does not reproduce 11_scenario.py (max diff {err})"

    # --- uncertainty: one HRI per CMIP6 model ---
    dl = pd.read_csv(C.OUT / "cmip6_city_deltas.csv", dtype={"ags": str})
    dl = dl[dl["var"] == "hot"]
    rows = []
    for s in SSPS:
        piv = dl[dl.scenario == s].pivot_table(index="ags", columns="model", values="delta")
        H = pd.DataFrame({mod: {a: hri(c, max(c["hot"] + piv.loc[a, mod], 0)) for a, c in cells.items()}
                          for mod in piv.columns})
        h20 = pd.Series({a: hri(c, c["hot"], "suhi20") for a, c in cells.items()})
        ch = H.div(h20, axis=0).sub(1).mul(100)
        top10 = (H.rank(ascending=False) <= 10).mean(axis=1)
        for a in cells:
            q = ch.loc[a].quantile([.1, .5, .9]).values; dq = piv.loc[a].quantile([.1, .5, .9]).values
            rows.append(dict(ags=a, city=ctx.loc[a, "city"], scenario=s,
                             dhot_p10=dq[0], dhot_p50=dq[1], dhot_p90=dq[2],
                             dhri_pct_p10=q[0], dhri_pct_p50=q[1], dhri_pct_p90=q[2],
                             models_hotter=(piv.loc[a] > 0).sum(), n_models=piv.shape[1], top10_share=top10.loc[a]))
    rc = pd.DataFrame(rows)
    rc.to_csv(C.OUT / "robust_climate.csv", index=False, float_format="%.3f")

    # --- sensitivity: index design (2030, SSP2-4.5, ensemble median) ---
    hot30 = main_tab["hot_2030_ssp245"]
    ref = pd.Series({a: hri(c, hot30[a]) for a, c in cells.items()})
    variants = {"SUHI weight 0.0 (hot days only)": dict(w=0.0), "SUHI weight 0.3": dict(w=0.3),
                "SUHI weight 0.5 (main)": dict(w=0.5), "SUHI weight 0.7": dict(w=0.7),
                "SUHI weight 1.0 (SUHI only)": dict(w=1.0), "no age term": dict(age=False),
                "linear population exposure": dict(linpop=True)}
    top_ref = set(ref.nlargest(10).index)
    rows = []
    for name, kw in variants.items():
        v = pd.Series({a: hri(c, hot30[a], **kw) for a, c in cells.items()})
        rows.append(dict(variant=name, spearman=spearmanr(ref, v[ref.index])[0],
                         top10_overlap=len(top_ref & set(v.nlargest(10).index)),
                         top5=", ".join(ctx.loc[v.nlargest(5).index, "city"])))
    ri = pd.DataFrame(rows)
    ri.to_csv(C.OUT / "robust_index.csv", index=False, float_format="%.3f")

    pd.set_option("display.width", 200)
    for s in SSPS:
        r = rc[rc.scenario == s]
        print(f"\n{s}: HRI change % across models, median city: p10 {r.dhri_pct_p10.median():+.1f} | p50 {r.dhri_pct_p50.median():+.1f} | p90 {r.dhri_pct_p90.median():+.1f}"
              f"; hot days p10..p90 {r.dhot_p10.median():+.1f}..{r.dhot_p90.median():+.1f}"
              f"; cities where >= 8 of 10 models agree on more hot days: {(r.models_hotter >= 8).sum()}/78")
        print(r.sort_values("top10_share", ascending=False)[["city", "top10_share", "dhot_p10", "dhot_p90", "dhri_pct_p10", "dhri_pct_p90"]].head(12).round(2).to_string(index=False))
    print("\n" + ri.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
