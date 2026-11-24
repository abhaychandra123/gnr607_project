"""Experiment: does adding the May image and October surface temperature help?

Feature vector per pixel:
  october   6 October bands (the main model)
  +may      6 October + 6 May bands of the same year
  +temp     6 October bands + October surface temperature
  +may+temp all 13
  +temp anomaly  6 October bands + temperature minus the district median on that image

With May or temperature in the vector, bare examples can no longer come from May
(a May pixel is ~15 C hotter, and its "May" part would just repeat itself). These
runs take bare examples from October 2018, a drought year, on the same cropland/grass
labels in the training districts. "october" is run with both bare sources to keep
the two changes apart. The temperature anomaly removes each month's weather, so it
works with bare examples from May 2021, like the main model.

Usage: python compare_features.py   (downloads anything missing, ~1 GB)
Writes outputs/feature_comparison.csv, .json and .png
"""

import json

import numpy as np

import mlc
from config import CLASSES, LABEL_YEAR, MAY, OCTOBER, OUTPUTS, STUDY, TRAIN, VALIDATION, VEGETATION, YEARS
from download import build_composite, month, read_composite
from geo import mask
from labels import LABELS, build_labels, read_labels
from run import REFERENCE_YEAR, Progress, accuracy, validate_sites, write_csv
from train import MAX_BARE_NDVI, SUBCLASSES, ndvi, predict, sample

DROUGHT_YEAR = 2018
VARIANTS = [  # (name, extra features, year the bare examples come from)
    ("october, bare from May 2021", (), "may"),
    ("october", (), DROUGHT_YEAR),
    ("+may", ("may",), DROUGHT_YEAR),
    ("+temp", ("temp",), DROUGHT_YEAR),
    ("+may+temp", ("may", "temp"), DROUGHT_YEAR),
    ("+temp anomaly", ("temp anomaly",), "may"),
]


def features(region, year, extra, m=OCTOBER):
    """(bands, H, W) feature image for month m; a pixel missing any feature is NaN in all of them."""
    parts = [read_composite(region, month(year, m))]
    if "may" in extra:
        parts.append(read_composite(region, month(year, MAY)))
    if "temp" in extra:
        parts.append(read_composite(region, month(year, m), "st"))
    if "temp anomaly" in extra:
        temp = read_composite(region, month(year, m), "st")
        parts.append(temp - np.nanmedian(temp))
    image = np.concatenate(parts)
    image[:, np.isnan(image).any(axis=0)] = np.nan
    return image


def data_tasks():
    tasks = []
    for region in TRAIN:
        tasks += [(region, month(y, m), p) for y in (LABEL_YEAR, DROUGHT_YEAR)
                  for m, p in ((OCTOBER, "sr"), (MAY, "sr"), (OCTOBER, "st"))]
    tasks += [(region, month(LABEL_YEAR, MAY), "st") for region in TRAIN]
    tasks += [(VALIDATION, month(LABEL_YEAR, m), p) for m, p in ((OCTOBER, "sr"), (MAY, "sr"), (OCTOBER, "st"))]
    tasks += [(STUDY, month(y, m), p) for y in YEARS for m, p in ((OCTOBER, "sr"), (MAY, "sr"), (OCTOBER, "st"))]
    return tasks


def train_variant(extra, bare_from, seed=0):
    """Same recipe as train.train, on the chosen features and bare source."""
    rng = np.random.default_rng(seed)
    pixels = {c: [] for c in CLASSES}
    for region in TRAIN:
        labels = read_labels(region)
        image = features(region, LABEL_YEAR, extra)
        for name in ("water", "trees", "built"):
            pixels[name].append(sample(image, labels, [name], rng))
        pixels["green"].append(sample(image, labels, ["cropland", "grass_shrub"], rng))
        dry = features(region, LABEL_YEAR, extra, MAY) if bare_from == "may" else features(region, bare_from, extra)
        pixels["bare"].append(sample(dry, labels, ["cropland", "grass_shrub"], rng))
    models = []
    for name, x in ((c, np.vstack(p)) for c, p in pixels.items()):
        groups = [x]
        if name in SUBCLASSES:
            centres, cluster = mlc.kmeans(x[:, :6], SUBCLASSES[name], seed=seed)  # on reflectance only: degrees C would dominate
            groups = [x[cluster == k] for k in range(len(centres))
                      if not (name == "bare" and ndvi(centres[k]) > MAX_BARE_NDVI)]
        models += [{**mlc.fit(g), "class": name, "n": len(g)} for g in groups]
    return models


def jalna(models, extra):
    """Held-out district vs the land-cover labels, as in run.validate_district."""
    names = ["water", "trees", "built", "crop/grass"]
    from_label = {"water": 0, "trees": 1, "built": 2, "cropland": 3, "grass_shrub": 3}
    from_class = {"water": 0, "trees": 1, "built": 2, "green": 3, "bare": 3}
    labels = read_labels(VALIDATION)
    pred = predict(features(VALIDATION, LABEL_YEAR, extra), mask(VALIDATION), models)
    truth, guess = np.full(labels.shape, -1), np.full(pred.shape, -1)
    for name, i in from_label.items():
        truth[labels == LABELS.index(name) + 1] = i
    for name, i in from_class.items():
        guess[pred == CLASSES.index(name) + 1] = i
    ok = (truth >= 0) & (guess >= 0)
    return accuracy(truth[ok], guess[ok], names)


def beed(models, extra):
    inside = mask(STUDY)
    maps, series = {}, []
    for year in YEARS:
        maps[year] = predict(features(STUDY, year, extra), inside, models)
        seen = (maps[year] > 0).sum()
        share = {c: 100 * (maps[year] == i + 1).sum() / seen for i, c in enumerate(CLASSES)}
        series.append({"year": year, "observed": 100 * seen / inside.sum(),
                       "vegetation": sum(share[c] for c in VEGETATION), "bare": share["bare"]})
    return maps, series


def figure(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = {"october, bare from May 2021": ("#2a78d6", "-o", "main model (October, bare from May 2021)"),
             "october": ("#eb6834", "--s", "October, bare from October 2018"),
             "+may+temp": ("#1baf7a", "-^", "October + May + temperature"),
             "+temp anomaly": ("#e87ba4", "-D", "October + temperature anomaly")}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharex=True)
    for ax, key, title in zip(axes, ("vegetation", "bare"), ("Vegetation (% of observed area)", "Bare / dry land (% of observed area)")):
        for r in results:
            if r["variant"] in shown:
                colour, style, label = shown[r["variant"]]
                ax.plot(YEARS, [s[key] for s in r["beed"]], style, color=colour, lw=2, ms=7, label=label)
        ax.set_title(title, color="#222222", loc="left")
        ax.set_ylim(0, 100)
        ax.set_xticks(YEARS)
        ax.tick_params(colors="#6b6b6b")
        ax.grid(axis="y", color="#e4e4e4")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"{STUDY.title()}, October: effect of the feature set", color="#222222")
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(OUTPUTS / "feature_comparison.png", dpi=150)


def main():
    tasks = data_tasks()
    progress = Progress(len(tasks) + len(TRAIN) + 1 + len(VARIANTS) + 1)
    for region, period, product in tasks:
        progress(f"data: {region} {period} {product}")
        build_composite(region, period, product)
    for region in TRAIN + [VALIDATION]:
        progress(f"data: {region} labels")
        build_labels(region)

    results = []
    for name, extra, bare_from in VARIANTS:
        progress(f"variant: {name}")
        models = train_variant(extra, bare_from)
        maps, series = beed(models, extra)
        district = jalna(models, extra)
        _, sites = validate_sites(maps[REFERENCE_YEAR])
        results.append({"variant": name, "features": 6 + 6 * ("may" in extra) + len({"temp", "temp anomaly"} & set(extra)),
                        "jalna": district, "sites": sites["mlc"], "beed": series})

    progress("writing results")
    rows = []
    for r in results:
        rows.append({"variant": r["variant"], "features": r["features"],
                     "sites_correct": int(np.trace(r["sites"]["matrix"])), "sites_n": r["sites"]["n"],
                     "jalna_overall": round(r["jalna"]["overall"], 3), "jalna_balanced": round(r["jalna"]["balanced"], 3),
                     "jalna_kappa": round(r["jalna"]["kappa"], 3),
                     **{f"jalna_recall_{c}": round(v, 3) for c, v in r["jalna"]["recall"].items()},
                     **{f"veg_{s['year']}": round(s["vegetation"], 1) for s in r["beed"]},
                     **{f"bare_{s['year']}": round(s["bare"], 1) for s in r["beed"]},
                     **{f"observed_{s['year']}": round(s["observed"], 1) for s in r["beed"]}})
    write_csv(OUTPUTS / "feature_comparison.csv", rows)
    (OUTPUTS / "feature_comparison.json").write_text(json.dumps(results, indent=1, default=float))
    figure(results)
    progress.finish("done: outputs/feature_comparison.*")


if __name__ == "__main__":
    main()
