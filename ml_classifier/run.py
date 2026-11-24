"""Run everything: download missing data, train, classify, evaluate, plot.

Usage:
  python run.py [--image]                     October 2015-2024 for Beed (--image: all results on one image)
  python run.py --date 2018-10-25 [--region beed]   classify a single Landsat acquisition date
"""

import csv
import json
import sys
from functools import partial

import numpy as np
import rasterio
from rasterio.transform import Affine

import figures
from config import CLASSES, DATA, EPSG, LABEL_YEAR, MAY, OCTOBER, OUTPUTS, PIXEL, STUDY, TRAIN, VALIDATION, VEGETATION, YEARS
from download import build_composite, landsat_scenes, month, read_composite
from geo import grid, mask
from labels import LABELS, build_labels, read_labels
from train import ndvi, predict, train

REFERENCE_YEAR = 2022  # the reference sites were interpreted from October 2022 Sentinel-2 images


class Progress:
    """One-line progress bar: call it with the name of each step as the step starts."""

    def __init__(self, total):
        self.total, self.done = total, 0

    def __call__(self, label):
        self.draw(label)
        self.done += 1

    def draw(self, label):
        filled = 30 * self.done // self.total
        sys.stdout.write(f"\r[{'#' * filled}{'.' * (30 - filled)}] {self.done}/{self.total}  {label:<45.45}")
        sys.stdout.flush()

    def finish(self, message):
        self.done = self.total
        self.draw(message)
        sys.stdout.write("\n")


def data_tasks(study=True):
    """(label, function) for every composite and label map needed; each is skipped if already on disk."""
    tasks = []
    for region in TRAIN:
        for period in (month(LABEL_YEAR, OCTOBER), month(LABEL_YEAR, MAY)):
            tasks.append((f"data: {region} {period}", partial(build_composite, region, period)))
        tasks.append((f"data: {region} labels", partial(build_labels, region)))
    if study:
        tasks.append((f"data: {VALIDATION} {LABEL_YEAR}-{OCTOBER}", partial(build_composite, VALIDATION, month(LABEL_YEAR, OCTOBER))))
        tasks.append((f"data: {VALIDATION} labels", partial(build_labels, VALIDATION)))
        for year in YEARS:
            tasks.append((f"data: {STUDY} {year}-{OCTOBER}", partial(build_composite, STUDY, month(year, OCTOBER))))
    return tasks


def accuracy(truth, pred, names):
    """Confusion matrix (rows = reference) with overall, balanced and kappa agreement."""
    k = len(names)
    matrix = np.array([[np.sum((truth == t) & (pred == p)) for p in range(k)] for t in range(k)])
    n = matrix.sum()
    overall = np.trace(matrix) / n
    chance = (matrix.sum(axis=0) * matrix.sum(axis=1)).sum() / n**2
    recall = np.diag(matrix) / matrix.sum(axis=1)
    return {"classes": names, "matrix": matrix.tolist(), "n": int(n), "overall": overall,
            "balanced": recall.mean(), "kappa": (overall - chance) / (1 - chance),
            "recall": dict(zip(names, recall))}


def validate_district(models):
    """Held-out district vs the reference land-cover labels (green and bare both mean crop/grass)."""
    landcover = ["water", "trees", "built", "crop/grass"]
    from_label = {"water": 0, "trees": 1, "built": 2, "cropland": 3, "grass_shrub": 3}
    from_class = {"water": 0, "trees": 1, "built": 2, "green": 3, "bare": 3}
    labels = read_labels(VALIDATION)
    pred = predict(read_composite(VALIDATION, month(LABEL_YEAR, OCTOBER)), mask(VALIDATION), models)
    truth = np.full(labels.shape, -1)
    for name, i in from_label.items():
        truth[labels == LABELS.index(name) + 1] = i
    guess = np.full(pred.shape, -1)
    for name, i in from_class.items():
        guess[pred == CLASSES.index(name) + 1] = i
    ok = (truth >= 0) & (guess >= 0)
    return {"district": VALIDATION, **accuracy(truth[ok], guess[ok], landcover)}


def validate_sites(classified):
    """Vegetation vs not at the independently interpreted reference sites, against NDVI thresholds."""
    g = grid(STUDY)
    image = read_composite(STUDY, month(REFERENCE_YEAR, OCTOBER))
    rows = []
    for site in csv.DictReader(open(DATA / "reference_sites.csv")):
        r = int((g["y0"] - float(site["y"])) // PIXEL)
        c = int((float(site["x"]) - g["x0"]) // PIXEL)
        cls = classified[r, c]
        v = float(ndvi(image[:, r, c]))
        rows.append({"id": site["id"], "label": site["label"], "truth": int(site["label"] == "green"),
                     "classifier": CLASSES[cls - 1] if cls else "unobserved",
                     "mlc": int(cls > 0 and CLASSES[cls - 1] in VEGETATION),
                     "ndvi": round(v, 3), "ndvi>0.55": int(v > 0.55), "ndvi>0.30": int(v > 0.30)})
    truth = np.array([r["truth"] for r in rows])
    scores = {m: accuracy(truth, np.array([r[m] for r in rows]), ["other", "vegetation"])
              for m in ("mlc", "ndvi>0.55", "ndvi>0.30")}
    return rows, scores


def save_raster(path, data, region):
    g = grid(region)
    profile = {"driver": "GTiff", "width": g["width"], "height": g["height"], "count": 1, "dtype": "uint8",
               "crs": f"EPSG:{EPSG}", "nodata": 0, "compress": "deflate",
               "transform": Affine(PIXEL, 0, g["x0"], 0, -PIXEL, g["y0"])}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def single_date(date, region):
    """Classify one acquisition date (all scenes over the district on that day)."""
    tasks = data_tasks(study=False)
    progress = Progress(len(tasks) + 3)
    for label, task in tasks:
        progress(label)
        task()
    progress(f"data: {region} {date}")
    if not build_composite(region, date):
        dates = sorted({s["properties"]["datetime"][:10] for s in landsat_scenes(region, date[:7])})
        sys.exit(f"\nNo Landsat 8/9 scene over {region} on {date}. Dates with scenes that month: {', '.join(dates) or 'none'}")
    progress("training")
    models = train()

    progress(f"classifying {region} {date}")
    inside = mask(region)
    classes = predict(read_composite(region, date), inside, models)
    seen = (classes > 0).sum()
    if seen == 0:
        sys.exit(f"\n{region} on {date} is completely cloudy; try another date.")
    share = {c: 100 * (classes == i + 1).sum() / seen for i, c in enumerate(CLASSES)}
    share["vegetation"] = sum(share[c] for c in VEGETATION)
    observed = 100 * seen / inside.sum()

    out = OUTPUTS / "single"
    out.mkdir(parents=True, exist_ok=True)
    save_raster(out / f"{region}_{date}.tif", classes, region)
    figures.single(classes, inside, region, date, share, observed, out / f"{region}_{date}.png")
    warning = f" (only {observed:.1f}% cloud-free: not representative)" if observed < 10 else ""
    progress.finish(f"done: outputs/single/{region}_{date}.png{warning}")


def main(single_image=False):
    (OUTPUTS / "classified").mkdir(parents=True, exist_ok=True)
    tasks = data_tasks()
    progress = Progress(len(tasks) + len(YEARS) + 4)
    for label, task in tasks:
        progress(label)
        task()
    progress("training")
    models = train()

    inside = mask(STUDY)
    classified, series = {}, []
    for year in YEARS:
        progress(f"classifying {STUDY} {year}")
        classified[year] = predict(read_composite(STUDY, month(year, OCTOBER)), inside, models)
        save_raster(OUTPUTS / "classified" / f"{STUDY}_{year}.tif", classified[year], STUDY)
        seen = (classified[year] > 0).sum()
        share = {c: 100 * (classified[year] == i + 1).sum() / seen for i, c in enumerate(CLASSES)}
        series.append({"year": year, "observed_pct": 100 * seen / inside.sum(),
                       "vegetation_pct": sum(share[c] for c in VEGETATION),
                       **{f"{c}_pct": share[c] for c in CLASSES}})

    progress("evaluating")
    district = validate_district(models)
    site_rows, sites = validate_sites(classified[REFERENCE_YEAR])

    write_csv(OUTPUTS / "beed_vegetation.csv", [{k: round(v, 2) for k, v in r.items()} for r in series])
    write_csv(OUTPUTS / "reference_sites.csv", site_rows)
    metrics = {"held_out_district": district, "reference_sites": sites,
               "model": [{"class": m["class"], "pixels": m["n"], "mean_reflectance": m["mean"].round(4).tolist()}
                         for m in models]}
    (OUTPUTS / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))

    progress(f"classifying all districts {LABEL_YEAR}")
    districts = {}
    for region in [STUDY, VALIDATION] + TRAIN:
        inside = mask(region)
        classes = predict(read_composite(region, month(LABEL_YEAR, OCTOBER)), inside, models)
        districts[region] = (classes, inside)

    progress("figures")
    figures.maps(classified, series)
    figures.vegetation(series, sites)
    figures.districts(districts)
    if single_image:
        figures.summary(classified, series, district, sites)
    progress.finish("done: results in outputs/")


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


if __name__ == "__main__":
    if "--date" in sys.argv:
        single_date(option("--date"), option("--region", STUDY))
    else:
        main("--image" in sys.argv)
