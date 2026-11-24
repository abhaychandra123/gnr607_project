"""Reference land-cover labels on the 30 m grid from two independent 10 m maps (2021).

ESA WorldCover (lon/lat grid) and Esri/Impact Observatory LULC (UTM grid). The 10 m
cells whose centres fall in each 30 m pixel are counted per class; a pixel is labelled
only if both maps agree and each is at least 90% that class. 0 = no label.
"""

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

from config import DATA, EPSG, LABEL_YEAR, PIXEL
from download import GDAL, search, signed
from geo import bbox_lonlat, grid, mask, utm43

LABELS = ["water", "trees", "cropland", "grass_shrub", "built", "bare"]
OTHER = len(LABELS) + 1  # a map class we don't use; still counts against purity
WORLDCOVER = {80: 1, 10: 2, 40: 3, 20: 4, 30: 4, 50: 5, 60: 6}
ESRI = {1: 1, 2: 2, 5: 3, 11: 4, 7: 5, 8: 6}
PURITY = 0.9
STRIP = 400  # rows read at a time, to keep memory low


def labels_path(region):
    return DATA / "labels" / f"{region}_{LABEL_YEAR}.tif"


def lookup(mapping):
    table = np.full(256, OTHER, np.uint8)
    table[0] = 0  # no data
    for value, label in mapping.items():
        table[value] = label
    return table


def add_votes(votes, rows, cols, labels, g):
    ok = (labels > 0) & (rows >= 0) & (rows < g["height"]) & (cols >= 0) & (cols < g["width"])
    if not ok.any():
        return
    r, c, k = rows[ok], cols[ok], labels[ok].astype(np.int64) - 1
    lo, hi = r.min(), r.max() + 1
    counts = np.bincount((k * (hi - lo) + r - lo) * g["width"] + c, minlength=OTHER * (hi - lo) * g["width"])
    votes[:, lo:hi] += counts.reshape(OTHER, hi - lo, g["width"]).astype(np.uint8)


def map_items(collection, region):
    items = search(collection, region, f"{LABEL_YEAR}-01-01T00:00:00Z", f"{LABEL_YEAR}-12-31T23:59:59Z")
    return [i for i in items if i["properties"]["start_datetime"].startswith(str(LABEL_YEAR))]


def esri_votes(region, g):
    votes = np.zeros((OTHER, g["height"], g["width"]), np.uint8)
    table = lookup(ESRI)
    for item in map_items("io-lulc-annual-v02", region):
        with rasterio.Env(**GDAL), rasterio.open(signed(item["assets"]["data"]["href"])) as src:
            t = src.transform  # 10 m UTM 43N grid
            c0 = max(0, int((g["x0"] - t.c) // 10))
            c1 = min(src.width, int((g["x0"] + g["width"] * PIXEL - t.c) // 10) + 1)
            r0 = max(0, int((t.f - g["y0"]) // 10))
            r1 = min(src.height, int((t.f - g["y0"] + g["height"] * PIXEL) // 10) + 1)
            cols = np.floor((t.c + (np.arange(c0, c1) + 0.5) * 10 - g["x0"]) / PIXEL).astype(np.int64)
            for s in range(r0, r1, STRIP):
                e = min(r1, s + STRIP)
                rows = np.floor((g["y0"] - t.f + (np.arange(s, e) + 0.5) * 10) / PIXEL).astype(np.int64)
                rr, cc = np.meshgrid(rows, cols, indexing="ij")
                add_votes(votes, rr, cc, table[src.read(1, window=Window(c0, s, c1 - c0, e - s))], g)
    return votes


def worldcover_votes(region, g):
    votes = np.zeros((OTHER, g["height"], g["width"]), np.uint8)
    table = lookup(WORLDCOVER)
    lon_min, lat_min, lon_max, lat_max = bbox_lonlat(region)
    for item in map_items("esa-worldcover", region):
        with rasterio.Env(**GDAL), rasterio.open(signed(item["assets"]["map"]["href"])) as src:
            t = src.transform  # lon/lat grid, so every cell centre is projected to UTM
            c0, c1 = max(0, int((lon_min - t.c) / t.a) - 2), min(src.width, int((lon_max - t.c) / t.a) + 3)
            r0, r1 = max(0, int((t.f - lat_max) / -t.e) - 2), min(src.height, int((t.f - lat_min) / -t.e) + 3)
            if c1 <= c0 or r1 <= r0:
                continue
            lon = t.c + (np.arange(c0, c1) + 0.5) * t.a
            for s in range(r0, r1, STRIP):
                e = min(r1, s + STRIP)
                lon2, lat2 = np.meshgrid(lon, t.f + (np.arange(s, e) + 0.5) * t.e)
                x, y = utm43(lon2, lat2)
                cols = np.floor((x - g["x0"]) / PIXEL).astype(np.int64)
                rows = np.floor((g["y0"] - y) / PIXEL).astype(np.int64)
                add_votes(votes, rows, cols, table[src.read(1, window=Window(c0, s, c1 - c0, e - s))], g)
    return votes


def pure(votes):
    best = votes[:len(LABELS)].argmax(axis=0)
    share = np.take_along_axis(votes, best[None], axis=0)[0] / np.maximum(votes.sum(axis=0), 1)
    return np.where(share >= PURITY, best + 1, 0)


def build_labels(region):
    out = labels_path(region)
    if out.exists():
        return
    g = grid(region)
    a, b = pure(worldcover_votes(region, g)), pure(esri_votes(region, g))
    labels = np.where((a == b) & mask(region), a, 0).astype(np.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "width": g["width"], "height": g["height"], "count": 1, "dtype": "uint8",
               "crs": f"EPSG:{EPSG}", "nodata": 0, "compress": "deflate",
               "transform": Affine(PIXEL, 0, g["x0"], 0, -PIXEL, g["y0"])}
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(labels, 1)


def read_labels(region):
    with rasterio.open(labels_path(region)) as src:
        return src.read(1)
