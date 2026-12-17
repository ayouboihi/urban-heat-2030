"""Zensus 2022 100 m grid on each city's analysis grid (cells are identical: EPSG:3035, 100 m).

- pop:      inhabitants
- share65:  share of inhabitants aged 65+ (%), NaN where suppressed for confidentiality
- under6:   inhabitants under 6 (count), NaN where suppressed
- age67:    inhabitants aged 67+ (count), NaN where suppressed
Output: data/grid/zensus/<AGS>.npz
"""
import sys, zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

OUTDIR = C.GRID / "zensus"


def read(zipname, member, cols):
    with zipfile.ZipFile(C.ZENSUS / zipname) as z, z.open(member) as f:
        df = pd.read_csv(f, sep=";", usecols=["x_mp_100m", "y_mp_100m", *cols], dtype=str)
    for c in cols:
        df[c] = pd.to_numeric(df[c].str.replace(",", "."), errors="coerce")   # "–" -> NaN
    df["x_mp_100m"] = df["x_mp_100m"].astype(int); df["y_mp_100m"] = df["y_mp_100m"].astype(int)
    return df


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    pop = read("Zensus2022_Bevoelkerungszahl.zip", "Zensus2022_Bevoelkerungszahl_100m-Gitter.csv", ["Einwohner"])
    s65 = read("Anteil_ab_65-jaehrige_in_Gitterzellen.zip", "Zensus2022_Anteil_ueber_65_100m-Gitter.csv", ["AnteilUeber65"])
    age = read("Alter_in_infrastrukturellen_Altersgruppen.zip",
               "Alter_in_infrastrukturellen_Altersgruppen/Zensus2022_Alter_INFR_100m-Gitter.csv",
               ["Unter3", "a3bis5", "a67bis74", "a75undaelter"])
    age["under6"] = age.Unter3 + age.a3bis5
    age["age67"] = age.a67bis74 + age.a75undaelter
    layers = [(pop, "Einwohner", "pop", 0.0), (s65, "AnteilUeber65", "share65", np.nan),
              (age, "under6", "under6", np.nan), (age, "age67", "age67", np.nan)]
    for c in gpd.read_file(C.GRID / "cities.gpkg").itertuples():
        ny, nx = int((c.ymax - c.ymin) // C.RES), int((c.xmax - c.xmin) // C.RES)
        out = {}
        for df, col, name, fill in layers:
            sel = df[(df.x_mp_100m > c.xmin) & (df.x_mp_100m < c.xmax) &
                     (df.y_mp_100m > c.ymin) & (df.y_mp_100m < c.ymax)]
            a = np.full((ny, nx), fill, "float32")
            i = ((c.ymax - sel.y_mp_100m) // C.RES).astype(int).values
            j = ((sel.x_mp_100m - c.xmin) // C.RES).astype(int).values
            a[i, j] = sel[col].values
            out[name] = a
        np.savez_compressed(OUTDIR / f"{c.AGS}.npz", **out)
        inside_pop = out["pop"].sum()
        print(f"{c.GEN:<24} window pop {inside_pop:>10,.0f}  65+ cells {np.isfinite(out['share65']).sum():>6}", flush=True)


if __name__ == "__main__":
    main()
