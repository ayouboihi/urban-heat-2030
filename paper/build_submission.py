"""Build the Urban Climate submission package from paper/manuscript.md and outputs/.

  paper/submission/manuscript.docx       manuscript with title page, embedded figures and declarations
  paper/submission/supplementary.docx    Table S1 (predictors), Table S2 (all cities), Fig. S1 (SHAP)
  paper/submission/figures/*.png         300 dpi figures (FIG_OUT=paper/submission/figures FIG_DPI=300 scripts/13_figures.py)
Run from the repository root: ./run.sh paper/build_submission.py   (needs pandoc on PATH or PANDOC=path)
"""
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER, SUB, OUT = ROOT / "paper", ROOT / "paper" / "submission", ROOT / "outputs"

S1 = [  # name, description, source
    ("wc_tree, wc_grass, wc_crop, wc_built, wc_water, wc_bare", "Share of the 100 m cell covered by each class", "ESA WorldCover 2021"),
    ("wc_built_300m, wc_tree_300m, wc_grass_300m, wc_water_300m", "Mean share within 300 m (3 × 3 cells)", "ESA WorldCover 2021"),
    ("wc_built_1km, wc_tree_1km, wc_grass_1km, wc_water_1km", "Mean share within 1 km (11 × 11 cells)", "ESA WorldCover 2021"),
    ("lulc_built, lulc_tree", "Built-up and tree share 2023", "Esri/IO annual LULC"),
    ("built_s, built_v", "Built-up surface share and built-up volume", "GHSL R2023A (2020)"),
    ("built_s_1km, built_v_1km", "1 km means of built-up surface and volume", "GHSL R2023A (2020)"),
    ("built_h", "Average building height", "GHSL R2023A (2018)"),
    ("elev_rel, slope", "Elevation relative to the city median; slope", "Copernicus DEM GLO-30"),
    ("dist_water, dist_green", "Distance to water and to green areas ≥ 10 ha", "ESA WorldCover 2021"),
    ("hot_days, summer_days", "City mean of annual days with Tmax ≥ 30 °C and ≥ 25 °C, 2013–2025, at built-up cells", "DWD Climate Data Center"),
    ("elev_city, log_pop", "City median elevation; log of city population", "Copernicus DEM; Zensus 2022"),
]


def md_table(df):
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def supplementary():
    s1 = pd.DataFrame(S1, columns=["Predictor(s)", "Description", "Source"])
    suhi = pd.read_csv(OUT / "city_suhi.csv", dtype={"ags": str}).set_index("ags")
    cv = pd.read_csv(OUT / "cv_compare.csv", dtype={"ags": str}).set_index("ags")
    val = pd.read_csv(OUT / "val_uhimap_cities.csv", dtype={"ags": str}).set_index("ags")
    sc = pd.read_csv(OUT / "city_2030.csv", dtype={"ags": str}).set_index("ags")
    rb = pd.read_csv(OUT / "robust_climate.csv", dtype={"ags": str})
    rb = rb[rb.scenario == "ssp245"].set_index("ags")
    d = pd.DataFrame({
        "City": sc.city,
        "Residents (k)": (sc["pop"] / 1e3).round(0).astype(int),
        "Scenes": suhi.scenes.reindex(sc.index),
        "SUHI pop.-w. (K)": sc.suhi_popw_2020.round(2),
        "R² (ens.)": cv.r2_ens.reindex(sc.index).round(2),
        "ρ UHI-MAP": val.rho_uhi_daymax.reindex(sc.index).round(2),
        "Hot days obs.": sc.hot_2020.round(1),
        "Hot days 2030": sc.hot_2030_ssp245.round(1),
        "HRI 2020": (100 * sc.hri_2020).round(1),
        "HRI 2030": (100 * sc.hri_2030_ssp245).round(1),
        "ΔHRI % (p10–p90)": [f"{a:+.0f} ({b:+.0f} to {c:+.0f})" for a, b, c in
                             zip(100 * (sc.hri_2030_ssp245 / sc.hri_2020 - 1), rb.dhri_pct_p10.reindex(sc.index), rb.dhri_pct_p90.reindex(sc.index))],
        "Rank 2030": range(1, len(sc) + 1),
    })
    text = f"""# Supplementary material

**Urban heat in Germany's 78 large cities: a 100 m surface heat island model validated on unseen cities, and heat risk around 2030**

Ayoub Oihi

## Table S1. Predictors (29 per 100 m cell)

{md_table(s1)}

The four city-level context variables (hot_days, summer_days, elev_city, log_pop) take the same value for every cell of a city.

## Table S2. Results for all 78 cities

Sorted by the heat-risk index (HRI, × 100) in 2030 under SSP2-4.5 (ensemble-median hot days). SUHI pop.-w.: population-weighted surface urban heat island 2013–2025. R² (ens.): leave-city-out R² of the XGBoost + U-Net mean within the city. ρ UHI-MAP: Spearman correlation with the DWD daily-maximum air-temperature heat island on 1 km blocks. ΔHRI: change 2020–2030 with the ensemble median, and 10th–90th percentile over the ten CMIP6 models.

{md_table(d)}

## Fig. S1

![**Fig. S1.** SHAP values of the final XGBoost model for 20,000 random cells: the 15 most important predictors. Each dot is a cell; colour shows the predictor value, the horizontal position its contribution to the predicted SUHI (K).](figures/figS1_shap.png){{width=14cm}}
"""
    (SUB / "supplementary.md").write_text(text, encoding="utf-8")


def pandoc(src, dst, cwd):
    subprocess.run([os.environ.get("PANDOC", shutil.which("pandoc") or "pandoc"), src.name, "-o", str(dst), "--resource-path", str(cwd)], cwd=cwd, check=True)


def main():
    SUB.mkdir(parents=True, exist_ok=True)
    supplementary()
    pandoc(PAPER / "manuscript.md", SUB / "manuscript.docx", PAPER)
    pandoc(SUB / "supplementary.md", SUB / "supplementary.docx", SUB)
    shutil.copy(OUT / "city_2030.csv", SUB / "city_results_2030.csv")
    for f in sorted(SUB.iterdir()):
        print(f.name)


if __name__ == "__main__":
    main()
