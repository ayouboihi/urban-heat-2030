"""Select all German cities with >= 100,000 inhabitants (Zensus 2022) and save their boundaries.

Population is summed from the Zensus 100 m grid (cell centres inside the municipality),
so the threshold uses exactly the same data as the exposure layer.
Output: data/grid/cities.gpkg  (one row per city, EPSG:3035, with population and bbox)
"""
import sys, zipfile
import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from src.config import ZENSUS, VG250, GRID, OUT, CRS, MIN_POP, BUFFER, RES


def read_population():
    with zipfile.ZipFile(ZENSUS / "Zensus2022_Bevoelkerungszahl.zip") as z:
        with z.open("Zensus2022_Bevoelkerungszahl_100m-Gitter.csv") as f:
            df = pd.read_csv(f, sep=";", usecols=["x_mp_100m", "y_mp_100m", "Einwohner"])
    df["Einwohner"] = pd.to_numeric(df["Einwohner"], errors="coerce").fillna(0)
    return df


def main():
    GRID.mkdir(parents=True, exist_ok=True)
    gem = gpd.read_file(VG250, layer="vg250_gem", columns=["AGS", "GEN", "BEZ", "GF", "SN_L"])
    gem = gem[gem["GF"] == 4].to_crs(CRS)          # GF 4 = land area with population
    gem = gem.dissolve("AGS", as_index=False, aggfunc="first")

    pop = read_population()
    pts = gpd.GeoDataFrame(pop, geometry=gpd.points_from_xy(pop.x_mp_100m, pop.y_mp_100m), crs=CRS)
    joined = gpd.sjoin(pts, gem[["AGS", "geometry"]], predicate="within", how="inner")
    tot = joined.groupby("AGS")["Einwohner"].sum().rename("pop2022")
    print(f"Zensus total: {pop.Einwohner.sum():,.0f} inhabitants")

    cities = gem.merge(tot, on="AGS")
    cities = cities[cities.pop2022 >= MIN_POP].sort_values("pop2022", ascending=False).reset_index(drop=True)
    # analysis window: city boundary + rural ring, snapped outward to the 100 m grid
    b = cities.geometry.buffer(BUFFER).bounds
    cities["xmin"] = (b.minx // RES) * RES
    cities["ymin"] = (b.miny // RES) * RES
    cities["xmax"] = -(-b.maxx // RES) * RES
    cities["ymax"] = -(-b.maxy // RES) * RES
    cities["area_km2"] = cities.geometry.area / 1e6
    cities.to_file(GRID / "cities.gpkg", driver="GPKG")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ags.txt").write_text(" ".join(cities.AGS), encoding="utf-8")   # city list for 02_landsat_all.sh
    print(f"{len(cities)} cities >= {MIN_POP:,}; {cities.pop2022.sum():,.0f} inhabitants "
          f"({cities.pop2022.sum() / pop.Einwohner.sum():.0%} of Germany)")
    print(cities[["GEN", "SN_L", "pop2022", "area_km2"]].to_string())


if __name__ == "__main__":
    main()
