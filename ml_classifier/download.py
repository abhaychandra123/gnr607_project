"""Monthly Landsat 8/9 surface-reflectance composites from Microsoft Planetary Computer.

For every scene in the month only the district window is read, cloudy pixels are
dropped using QA_PIXEL, and the clear reflectance is averaged per pixel. Only the
composite is saved: data/composites/<region>_<period>.tif (int16, reflectance x10000), where
the period is a month ("2018-10") or a single acquisition date ("2018-10-25"). The thermal
product "st" (surface temperature, degrees C x100) goes to <region>_<period>_st.tif.
"""

import calendar
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import rasterio
import requests
from rasterio.errors import RasterioIOError
from rasterio.transform import Affine
from rasterio.windows import Window

from config import BANDS, DATA, EPSG, PIXEL
from geo import bbox_lonlat, grid, mask

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/{account}/{container}"
GDAL = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "5",
        "GDAL_HTTP_RETRY_DELAY": "2", "GDAL_HTTP_TIMEOUT": "120"}
NODATA = -32768
# product: (bands, DN scale, DN offset, valid DN range, storage scale); Landsat Collection 2 Level-2 values
PRODUCTS = {"sr": (BANDS, 0.0000275, -0.2, (7273, 43636), 10000),
            "st": (["lwir11"], 0.00341802, 149.0 - 273.15, (293, 61440), 100)}  # surface temperature in deg C

_tokens, _lock = {}, threading.Lock()


def month(year, m):
    return f"{year}-{m:02d}"


def composite_path(region, period, product="sr"):
    return DATA / "composites" / f"{region}_{period}{'' if product == 'sr' else '_' + product}.tif"


def time_range(period):
    """Start and end timestamps of a month ("2018-10") or a day ("2018-10-25")."""
    year, m, *day = (int(v) for v in period.split("-"))
    first, last = (day[0], day[0]) if day else (1, calendar.monthrange(year, m)[1])
    return f"{year}-{m:02d}-{first:02d}T00:00:00Z", f"{year}-{m:02d}-{last:02d}T23:59:59Z"


def landsat_scenes(region, period):
    return search("landsat-c2-l2", region, *time_range(period),
                  {"platform": {"in": ["landsat-8", "landsat-9"]}, "landsat:collection_category": {"eq": "T1"}})


def signed(href):
    """Append a (cached) anonymous access token to a blob URL."""
    account, container = href.split("/")[2].split(".")[0], href.split("/")[3]
    with _lock:
        token, expires = _tokens.get((account, container), (None, 0))
        if time.time() > expires:
            for attempt in range(6):
                r = requests.get(TOKEN.format(account=account, container=container), timeout=60)
                if r.status_code != 429:
                    break
                time.sleep(10 * (attempt + 1))
            r.raise_for_status()
            token, expires = r.json()["token"], time.time() + 30 * 60
            _tokens[(account, container)] = (token, expires)
    return f"{href}?{token}"


def search(collection, region, start, end, query=None):
    body = {"collections": [collection], "bbox": [float(v) for v in bbox_lonlat(region)],
            "datetime": f"{start}/{end}", "limit": 200}
    if query:
        body["query"] = query
    r = requests.post(STAC, json=body, timeout=120)
    r.raise_for_status()
    return r.json()["features"]


def read_window(href, g):
    """Part of one band overlapping the grid -> (array, row offset, col offset), or None."""
    with rasterio.open(signed(href)) as src:
        col = (src.transform.c - g["x0"]) / PIXEL
        row = (g["y0"] - src.transform.f) / PIXEL
        if src.crs.to_epsg() != EPSG or col != round(col) or row != round(row):
            raise RuntimeError(f"scene not on the Landsat lattice: {href}")
        col, row = int(col), int(row)
        c0, r0 = max(0, col), max(0, row)
        c1, r1 = min(g["width"], col + src.width), min(g["height"], row + src.height)
        if c1 <= c0 or r1 <= r0:
            return None
        return src.read(1, window=Window(c0 - col, r0 - row, c1 - c0, r1 - r0)), r0, c0


def clear(qa):
    # QA_PIXEL bits 0-5 (fill, dilated cloud, cirrus, cloud, shadow, snow) off and bit 6 (clear) on
    return (qa & 0b111111 == 0) & (qa >> 6 & 1 == 1)


def corrupt(error):
    """A few provider files are damaged (e.g. LC08_L2SP_146046_20221029 green is not a TIFF,
    LC09_L2SP_146046_20220514 green has a bad tile); those scenes are skipped. Network errors are not."""
    signs = ("not recognized as being in a supported file format", "TIFFReadEncodedTile() failed")
    while error is not None:
        if any(s in str(error) for s in signs):
            return True
        error = error.__cause__
    return False


def scene_reflectance(item, g, product="sr"):
    """Raw bands (n, h, w), clear-pixel mask and window offsets for one scene."""
    bands, _, _, valid_dn, _ = PRODUCTS[product]
    with rasterio.Env(**GDAL):
        first = read_window(item["assets"]["qa_pixel"]["href"], g)
        if first is None:
            return None
        qa, r0, c0 = first
        try:
            dn = np.stack([read_window(item["assets"][b]["href"], g)[0] for b in bands])
        except RasterioIOError as error:
            if corrupt(error):
                return None
            raise
    valid = clear(qa) & np.all((dn >= valid_dn[0]) & (dn <= valid_dn[1]), axis=0)
    return dn, valid, r0, c0


def build_composite(region, period, product="sr"):
    """Average clear values over all scenes in the period. Returns False if there are none."""
    bands, scale, offset, _, store = PRODUCTS[product]
    out = composite_path(region, period, product)
    if out.exists():
        return True
    items = landsat_scenes(region, period)
    if not items:
        return False
    g, inside = grid(region), mask(region)

    sums = np.zeros((len(bands), g["height"], g["width"]), np.float32)
    counts = np.zeros((g["height"], g["width"]), np.uint8)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(scene_reflectance, item, g, product) for item in items]
        for job in as_completed(jobs):
            result = job.result()
            if result is not None:
                dn, valid, r0, c0 = result
                h, w = valid.shape
                valid &= inside[r0:r0 + h, c0:c0 + w]
                for i in range(len(bands)):
                    sums[i, r0:r0 + h, c0:c0 + w][valid] += dn[i][valid] * scale + offset
                counts[r0:r0 + h, c0:c0 + w][valid] += 1

    seen = counts > 0
    composite = np.full(sums.shape, NODATA, np.int16)
    for i in range(len(bands)):
        composite[i][seen] = np.round(sums[i][seen] / counts[seen] * store)

    out.parent.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "width": g["width"], "height": g["height"], "count": len(bands),
               "dtype": "int16", "crs": f"EPSG:{EPSG}", "nodata": NODATA, "compress": "deflate",
               "transform": Affine(PIXEL, 0, g["x0"], 0, -PIXEL, g["y0"])}
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(composite)
    return True


def read_composite(region, period, product="sr"):
    """(bands, H, W) float32 values, NaN where never observed."""
    with rasterio.open(composite_path(region, period, product)) as src:
        data = src.read().astype(np.float32)
    data[data == NODATA] = np.nan
    return data / PRODUCTS[product][4]
