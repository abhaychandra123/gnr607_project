"""Training data, training and prediction.

Training pixels per class:
  water, trees, built  October 2021 reflectance on those reference labels
  green                October 2021 reflectance on cropland + grass/shrub labels
  bare                 May 2021 reflectance on the same labels (pre-monsoon: harvested, dry fields)

The reference maps have almost no bare ground, because a dry October field is still
"cropland" to them, so the dry season supplies the bare examples instead.
"""

import numpy as np

import mlc
from config import CLASSES, LABEL_YEAR, MAY, OCTOBER, TRAIN
from download import month, read_composite
from labels import LABELS, read_labels

SAMPLES = 3000  # per class per training district
SUBCLASSES = {"green": 2, "bare": 3}  # these classes are multimodal, so split them with k-means
MAX_BARE_NDVI = 0.5  # a May cluster greener than this is irrigated crop, not bare land


def ndvi(reflectance):
    red, nir = reflectance[..., 2], reflectance[..., 3]
    return (nir - red) / (nir + red)


def sample(image, labels, names, rng):
    """Up to SAMPLES random observed pixels with one of the given labels, as (n, 6) rows."""
    wanted = np.isin(labels, [LABELS.index(n) + 1 for n in names]) & ~np.isnan(image[0])
    rows, cols = np.nonzero(wanted)
    pick = rng.choice(len(rows), min(SAMPLES, len(rows)), replace=False)
    return image[:, rows[pick], cols[pick]].T.astype(np.float64)


def training_pixels(seed=0):
    rng = np.random.default_rng(seed)
    pixels = {c: [] for c in CLASSES}
    for region in TRAIN:
        labels = read_labels(region)
        october = read_composite(region, month(LABEL_YEAR, OCTOBER))
        for name in ("water", "trees", "built"):
            pixels[name].append(sample(october, labels, [name], rng))
        pixels["green"].append(sample(october, labels, ["cropland", "grass_shrub"], rng))
        may = read_composite(region, month(LABEL_YEAR, MAY))
        pixels["bare"].append(sample(may, labels, ["cropland", "grass_shrub"], rng))
    return {c: np.vstack(p) for c, p in pixels.items()}


def train(seed=0):
    """List of Gaussian models, each tagged with its class."""
    models = []
    for name, x in training_pixels(seed).items():
        groups = [x]
        if name in SUBCLASSES:
            centres, cluster = mlc.kmeans(x, SUBCLASSES[name], seed=seed)
            groups = [x[cluster == k] for k in range(len(centres))
                      if not (name == "bare" and ndvi(centres[k]) > MAX_BARE_NDVI)]
        for group in groups:
            models.append({**mlc.fit(group), "class": name, "n": len(group)})
    return models


def predict(image, inside, models):
    """Class map: 1-based index into CLASSES, 0 where unobserved or outside the district."""
    to_class = np.array([CLASSES.index(m["class"]) + 1 for m in models], np.uint8)
    seen = inside & ~np.isnan(image[0])
    out = np.zeros(seen.shape, np.uint8)
    rows, cols = np.nonzero(seen)
    for s in range(0, len(rows), 1_000_000):  # in chunks to limit memory
        x = image[:, rows[s:s + 1_000_000], cols[s:s + 1_000_000]].T.astype(np.float64)
        out[rows[s:s + 1_000_000], cols[s:s + 1_000_000]] = to_class[mlc.classify(x, models)]
    return out
