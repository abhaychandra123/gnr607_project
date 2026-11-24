import json
import math

import numpy as np

from config import DATA, PIXEL


def utm43(lon, lat):
    """WGS84 lon/lat -> UTM zone 43N metres (Snyder's transverse Mercator series). Works on arrays."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    phi, lam = np.radians(lat), np.radians(lon) - math.radians(75)

    n = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    t = np.tan(phi) ** 2
    c = ep2 * np.cos(phi) ** 2
    A = lam * np.cos(phi)
    m = a * (
        (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * phi
        - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * phi)
        + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * phi)
        - (35 * e2**3 / 3072) * np.sin(6 * phi)
    )
    x = k0 * n * (A + (1 - t + c) * A**3 / 6 + (5 - 18 * t + t * t + 72 * c - 58 * ep2) * A**5 / 120)
    y = k0 * (m + n * np.tan(phi) * (A**2 / 2 + (5 - t + 9 * c + 4 * c * c) * A**4 / 24
                                     + (61 - 58 * t + t * t + 600 * c - 330 * ep2) * A**6 / 720))
    return x + 500000.0, y


def polygons(region):
    geometry = json.loads((DATA / "boundaries" / f"{region}.geojson").read_text())["features"][0]["geometry"]
    return geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]


def rings(region):
    """Polygon rings of a district in UTM coordinates."""
    out = []
    for polygon in polygons(region):
        for ring in polygon:
            lon, lat = np.array(ring).T
            out.append(np.array(utm43(lon, lat)).T)
    return out


def bbox_lonlat(region):
    points = np.array([p for polygon in polygons(region) for ring in polygon for p in ring])
    return [points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()]


def grid(region):
    """Pixel grid covering the district, snapped to the Landsat lattice."""
    points = np.vstack(rings(region))
    x0 = math.floor((points[:, 0].min() - 15) / PIXEL) * PIXEL + 15
    y0 = math.ceil((points[:, 1].max() - 15) / PIXEL) * PIXEL + 15
    width = math.ceil((points[:, 0].max() - x0) / PIXEL)
    height = math.ceil((y0 - points[:, 1].min()) / PIXEL)
    return {"x0": x0, "y0": y0, "width": width, "height": height}


def mask(region):
    """True for pixels whose centre is inside the district (even-odd scanline fill)."""
    g = grid(region)
    inside = np.zeros((g["height"], g["width"]), bool)
    xs = g["x0"] + (np.arange(g["width"]) + 0.5) * PIXEL
    edges = rings(region)
    for row in range(g["height"]):
        y = g["y0"] - (row + 0.5) * PIXEL
        crossings = []
        for ring in edges:
            (x1, y1), (x2, y2) = ring[:-1].T, ring[1:].T
            hit = (y1 > y) != (y2 > y)
            crossings += list(x1[hit] + (y - y1[hit]) * (x2[hit] - x1[hit]) / (y2[hit] - y1[hit]))
        crossings.sort()
        for left, right in zip(crossings[::2], crossings[1::2]):
            inside[row] ^= (xs > left) & (xs <= right)
    return inside
