"""XGBoost model of summer SUHI at 100 m with leave-city-out validation, plus SHAP drivers.

Validation: cities are split into 6 groups (GroupKFold); each group is predicted by a model that
never saw any of its cells. Baseline: ridge regression on the same features.
Outputs: outputs/cv_cells.csv (per held-out city metrics), outputs/cv_summary.csv,
         outputs/preds/xgb_<AGS>.npy (full-window prediction from the fold model),
         outputs/xgb_final.json, outputs/shap_importance.csv, outputs/fig_shap.png
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.features import city_stack, target

N_TRAIN = 15_000          # sampled training cells per city (inside the boundary)
N_RING = 3_000            # plus cells of the rural ring, so the model also sees open land
PARAMS = dict(n_estimators=800, learning_rate=0.05, max_depth=8, subsample=0.8,
              colsample_bytree=0.8, min_child_weight=20, reg_lambda=1.0,
              tree_method="hist", n_jobs=8, random_state=0)
rng = np.random.default_rng(0)


def load():
    data = {}
    for c in gpd.read_file(C.GRID / "cities.gpkg").itertuples():
        X, names = city_stack(c.AGS)
        y, inside = target(c.AGS)
        pop = np.load(C.GRID / "zensus" / f"{c.AGS}.npz")["pop"]
        ok = np.isfinite(y) & np.all(np.isfinite(X), 0)
        ii = np.flatnonzero((inside & ok).ravel())
        rr = np.flatnonzero((~inside & ok).ravel())
        tr = np.concatenate([rng.choice(ii, min(N_TRAIN, ii.size), replace=False),
                             rng.choice(rr, min(N_RING, rr.size), replace=False)])
        Xf = X.reshape(len(names), -1).T
        data[c.AGS] = dict(name=c.GEN, X=X, Xf=Xf, y=y.ravel(), inside=inside.ravel(), ok=ok.ravel(),
                           pop=pop.ravel(), tr=tr, test=ii, shape=y.shape)
    return data, names


def r2(o, p):
    return 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)


def main():
    (C.OUT / "preds").mkdir(parents=True, exist_ok=True)
    data, names = load()
    ags = np.array(sorted(data))
    rng.shuffle(ags)
    rows = []
    pooled = {"xgb": ([], []), "ridge": ([], [])}
    for k, (tr_i, te_i) in enumerate(GroupKFold(6).split(ags, groups=ags)):
        tr_c, te_c = ags[tr_i], ags[te_i]
        Xtr = np.concatenate([data[a]["Xf"][data[a]["tr"]] for a in tr_c])
        ytr = np.concatenate([data[a]["y"][data[a]["tr"]] for a in tr_c])
        m = xgb.XGBRegressor(**PARAMS).fit(Xtr, ytr)
        lin = make_pipeline(StandardScaler(), Ridge(1.0)).fit(Xtr, ytr)
        for a in te_c:
            d = data[a]
            full = m.predict(np.nan_to_num(d["Xf"])).astype("float32")
            full[~d["ok"]] = np.nan
            np.save(C.OUT / "preds" / f"xgb_{a}.npy", full.reshape(d["shape"]))
            o, p, pl = d["y"][d["test"]], full[d["test"]], lin.predict(d["Xf"][d["test"]])
            w = d["pop"][d["test"]]
            pooled["xgb"][0].append(o); pooled["xgb"][1].append(p)
            pooled["ridge"][0].append(o); pooled["ridge"][1].append(pl)
            rows.append(dict(fold=k, city=d["name"], ags=a, n=o.size,
                             r2_xgb=r2(o, p), r2_ridge=r2(o, pl),
                             rmse_xgb=np.sqrt(np.mean((o - p) ** 2)), rmse_ridge=np.sqrt(np.mean((o - pl) ** 2)),
                             r_xgb=np.corrcoef(o, p)[0, 1], bias_xgb=np.mean(p - o),
                             obs_popw=np.sum(o * w) / w.sum(), pred_popw=np.sum(p * w) / w.sum()))
        print(f"fold {k}: " + ", ".join(data[a]["name"] for a in te_c), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.OUT / "cv_cities.csv", index=False, float_format="%.4f")
    summ = []
    for mdl, (o, p) in pooled.items():
        o, p = np.concatenate(o), np.concatenate(p)
        summ.append(dict(model=mdl, cells=o.size, r2=r2(o, p), rmse=np.sqrt(np.mean((o - p) ** 2)),
                         mae=np.mean(np.abs(o - p)),
                         median_city_r2=df[f"r2_{mdl}"].median()))
    summ = pd.DataFrame(summ)
    summ["city_popw_r"] = [np.corrcoef(df.obs_popw, df.pred_popw)[0, 1], np.nan]
    summ.to_csv(C.OUT / "cv_summary.csv", index=False, float_format="%.4f")
    print(summ.round(3).to_string(index=False))
    print(df[["city", "r2_xgb", "r2_ridge", "rmse_xgb", "bias_xgb"]].sort_values("r2_xgb").round(2).to_string(index=False))

    # final model on all cities + SHAP
    import shap
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    Xall = np.concatenate([data[a]["Xf"][data[a]["tr"]] for a in ags])
    yall = np.concatenate([data[a]["y"][data[a]["tr"]] for a in ags])
    final = xgb.XGBRegressor(**PARAMS).fit(Xall, yall)
    final.save_model(C.OUT / "xgb_final.json")
    sub = Xall[rng.choice(len(Xall), 20_000, replace=False)]
    sv = shap.TreeExplainer(final).shap_values(sub)
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(C.OUT / "shap_importance.csv", index=False, float_format="%.4f")
    print(imp.round(3).to_string(index=False))
    np.savez_compressed(C.OUT / "shap_values.npz", X=sub, shap=sv, names=np.array(names))
    shap.summary_plot(sv, sub, feature_names=names, show=False, max_display=15)
    plt.tight_layout(); plt.savefig(C.OUT / "fig_shap.png", dpi=130); plt.close()


if __name__ == "__main__":
    main()
