import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import numpy as np  # noqa: E402

from config import CLASSES, LABEL_YEAR, OUTPUTS, STUDY, TRAIN, VALIDATION, VEGETATION, YEARS  # noqa: E402
from geo import mask  # noqa: E402

STEP = 8  # maps show every 8th pixel (240 m) to keep images small
COLOURS = ["#ffffff", "#2a78d6", "#1d6b2f", "#c0392b", "#7cc850", "#d9b26f", "#d4d4d4"]  # outside, CLASSES, cloud
NAMES = ["Water", "Trees", "Built-up", "Green crop / grass", "Bare / dry land"]
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
LOW_YEAR = 2018  # the clearest drought year in these results


def draw_map(ax, classes, inside, step=STEP):
    small, inside = classes[::step, ::step], inside[::step, ::step]
    shown = np.where(inside & (small == 0), 6, small)  # inside the district but never cloud-free
    ax.imshow(shown, cmap=ListedColormap(COLOURS), vmin=0, vmax=6, interpolation="nearest")
    ax.axis("off")


def draw_maps(axes, classified, series):
    by_year = {r["year"]: r for r in series}
    inside = mask(STUDY)
    for ax, year in zip(axes, YEARS):
        draw_map(ax, classified[year], inside)
        r = by_year[year]
        ax.set_title(f"{year}\nvegetation {r['vegetation_pct']:.0f}% · bare {r['bare_pct']:.0f}%", fontsize=9,
                     color=INK, fontweight="bold" if year == LOW_YEAR else "normal")


def legend(fig):
    handles = [Patch(color=c, label=n) for c, n in zip(COLOURS[1:], NAMES + ["Cloud / not observed"])]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9)


def draw_vegetation(ax, series):
    years = [r["year"] for r in series]
    ax.plot(years, [r["vegetation_pct"] for r in series], "-o", color="#2a78d6", lw=2, ms=7, label="Vegetation")
    ax.plot(years, [r["bare_pct"] for r in series], "-s", color="#eb6834", lw=2, ms=7, label="Bare / dry land")
    ax.set_ylim(0, 100)
    ax.set_xticks(years)
    ax.set_ylabel("% of observed area", color=INK)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="center right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def maps(classified, series):
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    draw_maps(axes.ravel(), classified, series)
    legend(fig)
    fig.suptitle(f"{STUDY.title()}, October {YEARS[0]}–{YEARS[-1]}: maximum likelihood classification (Landsat 8/9, 30 m)",
                 color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(OUTPUTS / "maps.png", dpi=150)
    plt.close(fig)


def vegetation(series, sites):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    draw_vegetation(ax, series)
    s = sites["mlc"]
    ax.set_title(f"{STUDY.title()}, October vegetation from the classifier "
                 f"({round(s['overall'] * s['n'])}/{s['n']} reference sites correct)", color=INK)
    fig.tight_layout()
    fig.savefig(OUTPUTS / "vegetation.png", dpi=150)
    plt.close(fig)


def summary(classified, series, district, sites):
    """Everything on one image: maps, vegetation chart and accuracy."""
    fig = plt.figure(figsize=(16, 9))
    top = fig.add_gridspec(2, 5, top=0.92, bottom=0.44, left=0.01, right=0.99, hspace=0.15, wspace=0.03)
    draw_maps([fig.add_subplot(top[i // 5, i % 5]) for i in range(10)], classified, series)
    draw_vegetation(fig.add_axes([0.06, 0.09, 0.5, 0.3]), series)

    lines = ["Accuracy", "",
             f"Held-out district ({district['district'].title()}, vs land-cover maps)",
             f"  overall {district['overall']:.0%}, balanced {district['balanced']:.0%}, kappa {district['kappa']:.2f}", "",
             "Reference sites (Sentinel-2 interpreted, vegetation vs not)"]
    for method, label in (("mlc", "classifier"), ("ndvi>0.55", "NDVI > 0.55"), ("ndvi>0.30", "NDVI > 0.30")):
        s = sites[method]
        lines.append(f"  {label:12s} {round(s['overall'] * s['n'])}/{s['n']} correct")
    fig.text(0.62, 0.37, "\n".join(lines), va="top", family="monospace", fontsize=10, color=INK)
    legend(fig)
    fig.suptitle(f"{STUDY.title()}, October {YEARS[0]}–{YEARS[-1]}: maximum likelihood classifier", fontsize=14, color=INK)
    fig.savefig(OUTPUTS / "summary.png", dpi=130)
    plt.close(fig)


def single(classes, inside, region, date, share, observed, path):
    """Full-resolution map of one acquisition date."""
    fig, ax = plt.subplots(figsize=(10, 7))
    draw_map(ax, classes, inside, step=2)
    ax.set_title(f"{region.title()}, {date}: vegetation {share['vegetation']:.0f}% · bare {share['bare']:.0f}% "
                 f"of the cloud-free area ({observed:.0f}% of district)", color=INK)
    legend(fig)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def districts(maps):
    """The same October classified in every district, for comparison."""
    role = {STUDY: "study area", VALIDATION: "held out"} | {r: "training" for r in TRAIN}
    fig, axes = plt.subplots(1, len(maps), figsize=(4 * len(maps), 4.6))
    for ax, (region, (classes, inside)) in zip(axes, maps.items()):
        draw_map(ax, classes, inside)
        seen = (classes > 0).sum()
        vegetation = 100 * np.isin(classes, [CLASSES.index(c) + 1 for c in VEGETATION]).sum() / seen
        bare = 100 * (classes == CLASSES.index("bare") + 1).sum() / seen
        ax.set_title(f"{region.title()} ({role[region]})\nvegetation {vegetation:.0f}% · bare {bare:.0f}%",
                     fontsize=10, color=INK)
    legend(fig)
    fig.suptitle(f"October {LABEL_YEAR}, all districts: maximum likelihood classification "
                 "(each map at its own scale)", color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    fig.savefig(OUTPUTS / "districts.png", dpi=150)
    plt.close(fig)
