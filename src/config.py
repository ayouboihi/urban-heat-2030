"""Shared paths and constants for the Urban Heat 2030 project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
GRID = ROOT / "data" / "grid"
OUT = ROOT / "outputs"
DOCS = ROOT / "docs"

CRS = "EPSG:3035"          # same LAEA grid as Zensus 2022 (100 m cells)
RES = 100                   # analysis resolution in metres
MIN_POP = 100_000           # "Grossstadt" threshold (Zensus 2022)
BUFFER = 3_000              # rural ring around the city boundary, metres

YEARS = list(range(2013, 2026))   # Landsat 8 (2013+) and 9 (2021+)
SUMMER = ("06-01", "08-31")
MAX_CLOUD = 40              # scene cloud cover, percent (city-level clear fraction is checked later)

ZENSUS = RAW / "zensus"
VG250 = RAW / "vg250" / "vg250_ebenen_0101" / "DE_VG250.gpkg"
