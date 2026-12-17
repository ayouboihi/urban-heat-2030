"""Leave-city-out comparison of XGBoost, U-Net and their mean (ensemble) on the same cells.
Output: outputs/cv_compare.csv (per city), outputs/cv_compare_summary.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.features import target


def r2(o, p):
    return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()


def main():
    cv = pd.read_csv(C.OUT / "cv_cities.csv", dtype={"ags": str})
    rows, pooled = [], {k: [] for k in ("obs", "xgb", "unet", "ens")}
    for ags, city in zip(cv.ags, cv.city):
        y, inside = target(ags)
        px = np.load(C.OUT / "preds" / f"xgb_{ags}.npy"); pu = np.load(C.OUT / "preds" / f"unet_{ags}.npy")
        m = inside & np.isfinite(y) & np.isfinite(px) & np.isfinite(pu)
        o, a, b = y[m], px[m], pu[m]; e = (a + b) / 2
        rows.append(dict(ags=ags, city=city, n=m.sum(), **{f"r2_{k}": r2(o, p) for k, p in (("xgb", a), ("unet", b), ("ens", e))},
                         **{f"rmse_{k}": np.sqrt(((o - p) ** 2).mean()) for k, p in (("xgb", a), ("unet", b), ("ens", e))}))
        for k, v in (("obs", o), ("xgb", a), ("unet", b), ("ens", e)):
            pooled[k].append(v)
    df = pd.DataFrame(rows); df.to_csv(C.OUT / "cv_compare.csv", index=False, float_format="%.4f")
    P = {k: np.concatenate(v) for k, v in pooled.items()}
    summ = pd.DataFrame([dict(model=k, r2_pooled=r2(P["obs"], P[k]), rmse=np.sqrt(((P["obs"] - P[k]) ** 2).mean()),
                              mae=np.abs(P["obs"] - P[k]).mean(), r2_city_median=df[f"r2_{k}"].median(),
                              best_in=(df[[f"r2_{j}" for j in ("xgb", "unet", "ens")]].idxmax(1) == f"r2_{k}").sum())
                         for k in ("xgb", "unet", "ens")])
    summ.to_csv(C.OUT / "cv_compare_summary.csv", index=False, float_format="%.4f")
    print(summ.round(3).to_string(index=False))
    print("\nworst 5 (ensemble):"); print(df.nsmallest(5, "r2_ens")[["city", "r2_xgb", "r2_unet", "r2_ens"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
