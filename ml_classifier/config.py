from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

STUDY = "beed"
TRAIN = ["ahilyanagar", "latur", "kolhapur"]
VALIDATION = "jalna"
YEARS = list(range(2015, 2025))
LABEL_YEAR = 2021
OCTOBER, MAY = 10, 5

# Landsat Collection 2 grid: UTM zone 43N, 30 m pixels, pixel edges at odd multiples of 15 m
EPSG = 32643
PIXEL = 30.0

BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22"]
CLASSES = ["water", "trees", "built", "green", "bare"]
VEGETATION = ["trees", "green"]
