"""Paper figures (static PNG, light surface). Colours: one-hue ramps for magnitude, blue <-> red with a
gray midpoint for change, categorical slots in fixed order (dataviz reference palette).
Output: outputs/fig*.png
"""
import os, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.features import target

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOT = ["#257de0", "#f47230", "#00b894"]                     # blue, orange, aqua
HEAT = LinearSegmentedColormap.from_list("heat", ["#fdf1e9", "#f9c39f", "#f47230", "#c2501a", "#7a2e0b"])
DIV = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#519ced", "#efefef", "#f18a59", "#a3201f"])
HEAT.set_bad("#f4f4f4"); DIV.set_bad("#f4f4f4")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
# FIG_DPI / FIG_OUT: high-resolution copies for journal submission without touching outputs/
FIG = Path(os.environ.get("FIG_OUT", C.OUT)); FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams["savefig.dpi"] = int(os.environ.get("FIG_DPI", 150))
CITIES = {"11000000": "Berlin", "02000000": "Hamburg", "09162000": "München",
          "05315000": "Köln", "06412000": "Frankfurt am Main", "08111000": "Stuttgart"}


def mapax(ax, title):
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(title, loc="left", fontsize=9, color=INK)


def crop(mask, *arrs, pad=10):
    """Crop to the largest connected part of the city (Hamburg includes Neuwerk island in the North Sea)."""
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n > 1:
        mask = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    r, c = np.where(mask)
    sl = (slice(max(r.min() - pad, 0), r.max() + pad), slice(max(c.min() - pad, 0), c.max() + pad))
    return [a[sl] for a in (mask,) + arrs]


def scalebar(ax, shape, km=5):
    ny, nx = shape
    ax.plot([nx * .05, nx * .05 + km * 10], [ny * .95] * 2, color=INK, lw=2, solid_capstyle="butt")
    ax.text(nx * .05, ny * .93, f"{km} km", fontsize=7, color=INK2, va="bottom")


def fig_suhi():
    fig, axs = plt.subplots(2, 3, figsize=(10, 7.2))
    for ax, (ags, name) in zip(axs.flat, CITIES.items()):
        y, inside = target(ags)
        inside, y = crop(inside, y)
        im = ax.imshow(np.where(inside, y, np.nan), cmap=HEAT, vmin=0, vmax=10, interpolation="nearest")
        mapax(ax, name); scalebar(ax, y.shape)
    cb = fig.colorbar(im, ax=axs, shrink=.6, pad=.02, extend="both")
    cb.set_label("Summer surface heat island 2013–2025 (K)", color=INK2); cb.outline.set_visible(False)
    fig.suptitle("Daytime surface urban heat island, Landsat 8/9, 100 m", x=.12, ha="left", fontsize=11)
    fig.savefig(FIG / "fig1_suhi_cities.png"); plt.close(fig)


def fig_cv():
    d = pd.read_csv(C.OUT / "cv_compare.csv", dtype={"ags": str}).sort_values("r2_ens")
    s = pd.read_csv(C.OUT / "cv_compare_summary.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(6.5, 11))
    yy = np.arange(len(d))
    ax.hlines(yy, d[["r2_xgb", "r2_unet"]].min(1), d[["r2_xgb", "r2_unet"]].max(1), color=GRID, lw=2, zorder=1)
    for k, lab, c, mk in (("xgb", "XGBoost", SLOT[0], "o"), ("unet", "U-Net", SLOT[1], "s"), ("ens", "Mean of both", SLOT[2], "D")):
        ax.scatter(d[f"r2_{k}"], yy, s=22 if k != "ens" else 26, color=c, marker=mk, zorder=3, edgecolor="white", lw=.8,
                   label=f"{lab}  (pooled R² {s.loc[k, 'r2_pooled']:.3f}, RMSE {s.loc[k, 'rmse']:.2f} K)")
    ax.set_yticks(yy, d.city, fontsize=7); ax.set_xlim(.5, 1)
    ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.set_xlabel("R² in the held-out city (leave-city-out, 6 folds)")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_title("Prediction skill in cities the model never saw", loc="left", fontsize=11)
    fig.savefig(FIG / "fig2_cv_cities.png"); plt.close(fig)


def fig_validation():
    c = pd.read_csv(C.OUT / "val_uhimap_cells.csv")
    fig, ax = plt.subplots(figsize=(5, 4.4))
    hb = ax.hexbin(c.suhi, c.uhi_daymax, gridsize=45, cmap=LinearSegmentedColormap.from_list(
        "b", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"]), mincnt=1, bins="log", lw=0)
    from scipy.stats import spearmanr
    ax.text(.03, .95, f"Spearman ρ = {spearmanr(c.suhi, c.uhi_daymax)[0]:.2f}\nn = {len(c):,} 1 km cells, 78 cities",
            transform=ax.transAxes, va="top", fontsize=8, color=INK)
    ax.set_xlabel("Landsat surface heat island (K)"); ax.set_ylabel("DWD UHI-MAP daily-max air UHI (K)")
    cb = fig.colorbar(hb, ax=ax, pad=.02); cb.set_label("cells", color=INK2); cb.outline.set_visible(False)
    ax.set_title("Check against DWD air-temperature heat island", loc="left", fontsize=10)
    fig.savefig(FIG / "fig3_validation_uhimap.png"); plt.close(fig)


def fig_change(ags="08222000", name="Mannheim"):
    z = np.load(C.GRID / "scenario" / f"{ags}.npz")
    ins, s20, dlu, dgr = crop(z["inside"], z["suhi_2020"], z["d_lu"], z["d_green"])
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.6))
    im0 = axs[0].imshow(np.where(ins, s20, np.nan), cmap=HEAT, vmin=0, vmax=10, interpolation="nearest")
    mapax(axs[0], f"{name}: surface heat island today (K)")
    norm = TwoSlopeNorm(0, -1, 1)
    im1 = axs[1].imshow(np.where(ins, dlu, np.nan), cmap=DIV, norm=norm, interpolation="nearest")
    mapax(axs[1], "Change by 2030, land-cover trend (K)")
    axs[2].imshow(np.where(ins, dgr - dlu, np.nan), cmap=DIV, norm=norm, interpolation="nearest")
    mapax(axs[2], "Effect of +10 % canopy on the hottest fifth (K)")
    for a in axs: scalebar(a, ins.shape)
    for im, a, lab in ((im0, axs[0], "K"), (im1, axs[1:], "K change")):
        cb = fig.colorbar(im, ax=a, orientation="horizontal", shrink=.7, pad=.04); cb.outline.set_visible(False)
    fig.savefig(FIG / "fig4_change_mannheim.png"); plt.close(fig)


def fig_cities_2030():
    d = pd.read_csv(C.OUT / "city_2030.csv", dtype={"ags": str}).head(25).iloc[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(10, 7), sharey=True)
    yy = np.arange(len(d))
    ax = axs[0]
    ax.hlines(yy, d.hot_2020, d.hot_2030_ssp585.combine(d.hot_2030_ssp245, max), color=GRID, lw=2)
    for col, lab, c, mk in (("hot_2020", "2013–2025 observed (DWD)", INK2, "o"),
                            ("hot_2030_ssp245", "2026–2035 SSP2-4.5", SLOT[0], "o"),
                            ("hot_2030_ssp585", "2026–2035 SSP5-8.5", SLOT[1], "s")):
        ax.scatter(d[col], yy, color=c, marker=mk, s=24, zorder=3, edgecolor="white", lw=.8, label=lab)
    ax.set_yticks(yy, d.city, fontsize=8); ax.set_xlabel("Hot days per year (Tmax ≥ 30 °C)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.07), ncol=2); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.set_title("Hot days, CMIP6 ensemble median", loc="left", fontsize=10)
    ax = axs[1]
    ax.hlines(yy, d.hri_2020, d.hri_2030_ssp245, color=GRID, lw=2)
    for col, lab, c, mk in (("hri_2020", "today", INK2, "o"), ("hri_2030_ssp245", "2030 SSP2-4.5", SLOT[0], "o"),
                            ("hri_2030_ssp245_green", "2030 SSP2-4.5 + canopy", SLOT[2], "D")):
        ax.scatter(d[col], yy, color=c, marker=mk, s=24, zorder=3, edgecolor="white", lw=.8, label=lab)
    ax.set_xlabel("Heat-risk index, population-weighted"); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.07), ncol=2)
    ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.set_title("Heat risk (hazard × exposure × age 65+)", loc="left", fontsize=10)
    fig.suptitle("25 cities with the highest heat risk in 2030", x=.08, ha="left", fontsize=11)
    fig.savefig(FIG / "fig5_cities_2030.png"); plt.close(fig)


def fig_robustness():
    order = pd.read_csv(C.OUT / "city_2030.csv", dtype={"ags": str}).head(25).ags
    rc = pd.read_csv(C.OUT / "robust_climate.csv", dtype={"ags": str})
    rc = rc[rc.scenario == "ssp245"].set_index("ags").loc[order].iloc[::-1]
    ri = pd.read_csv(C.OUT / "robust_index.csv").iloc[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(10, 7), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=.9))
    ax = axs[0]; yy = np.arange(len(rc))
    ax.axvline(0, color=AXIS, lw=1)
    ax.hlines(yy, rc.dhri_pct_p10, rc.dhri_pct_p90, color=SLOT[0], alpha=.35, lw=4, capstyle="round")
    ax.scatter(rc.dhri_pct_p50, yy, color=SLOT[0], s=26, zorder=3, edgecolor="white", lw=.8)
    for y, (s, x) in enumerate(zip(rc.top10_share, rc.dhri_pct_p90)):
        ax.text(x + 1, y, f"{s * 10:.0f}/10", va="center", fontsize=7, color=INK2)
    ax.set_yticks(yy, rc.city, fontsize=8); ax.set_xlabel("Change in heat risk 2020 → 2030, SSP2-4.5 (%)")
    ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.set_title("Climate-model uncertainty\n(dot: median of 10 CMIP6 models, bar: p10–p90;\nlabel: models that place the city in the top 10)",
                 loc="left", fontsize=9)
    ax = axs[1]; y2 = np.arange(len(ri))
    main = ri.variant.str.contains("main")
    ax.barh(y2, ri.spearman, color=np.where(main, INK2, SLOT[1]), height=.55)
    for y, (r, o) in enumerate(zip(ri.spearman, ri.top10_overlap)):
        ax.text(max(r, 0) + .02, y, f"ρ {r:.2f} · top 10: {o}/10", va="center", fontsize=7.5, color=INK)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(y2, ri.variant, fontsize=8); ax.set_xlim(-.1, 1.45); ax.set_xticks([0, .25, .5, .75, 1])
    ax.set_xlabel("Spearman rank correlation with the main index (78 cities)")
    ax.set_title("Index-design sensitivity\n(city ranking 2030, SSP2-4.5)", loc="left", fontsize=9)
    fig.savefig(FIG / "fig6_robustness.png"); plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["suhi", "cv", "validation", "change", "cities_2030", "robustness"]
    for w in which:
        globals()[f"fig_{w}"](); print("ok", w)
