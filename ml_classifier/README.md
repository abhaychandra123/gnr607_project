# Maximum likelihood classification of October vegetation in Beed

A Gaussian maximum likelihood classifier, trained on three other Maharashtra districts, maps October land cover in drought-prone Beed for 2015–2024 using Landsat 8/9 surface reflectance at 30 m.

## Run

Requirements: Python 3.10+ and an internet connection. The first run creates `.venv/` and installs the four packages in `requirements.txt`. All data comes anonymously from Microsoft Planetary Computer, and anything already downloaded is skipped.

**Full study: Beed, October 2015–2024**

```sh
./run.sh            # downloads any missing data, trains, classifies, evaluates, plots
./run.sh --image    # same, plus every result on one image: outputs/summary.png
```

**A single acquisition date instead of a month**

```sh
./run.sh --date 2018-10-02                      # Beed on one date
./run.sh --date 2021-10-17 --region jalna       # any district in data/boundaries/
```

- This downloads only the training data and that one date, trains, and classifies the image.
- It writes `outputs/single/<region>_<date>.png` (map) and `.tif` (GeoTIFF), and prints the class shares.
- Landsat passes over a given spot only every few days. If there is no scene on the date you give, the script lists the dates that do have one that month.
- If less than 10% of the district is cloud-free, it warns that the percentages are not representative. For example, 2018-10-25 is almost fully cloudy over Beed, while 2018-10-02 is 73% clear.

## Method

**Districts**

| Role | District |
|---|---|
| Training | Ahilyanagar (formerly Ahmednagar), Latur, Kolhapur |
| Held-out validation | Jalna |
| Study area (never used in training) | Beed |

**Input.** For each pixel, the mean October surface reflectance in six bands: blue, green, red, NIR, SWIR 1 and SWIR 2. Cloudy pixels are removed using `QA_PIXEL`.

**Ground truth.** There are no field data for Beed, so two kinds of independent reference are used.
1. **Training labels:** where ESA WorldCover 2021 and Esri/Impact Observatory LULC 2021 agree, and each map is at least 90% one class inside the 30 m pixel.
2. **Independent check:** 43 Beed sites interpreted from October 2022 Sentinel-2 images (`data/reference_sites.csv`, from the team's reference experiment).

**The two reference maps**

| | ESA WorldCover | Esri / Impact Observatory LULC |
|---|---|---|
| Producer | European Space Agency | Esri and Impact Observatory |
| Resolution | 10 m, global | 10 m, global |
| Years available | 2020, 2021 | 2017–2023, annual |
| Made from | Sentinel-1 radar and Sentinel-2 optical images, machine-learning classification | Sentinel-2 optical images, deep-learning model trained on hand-labelled examples |
| Classes | 11: tree cover, shrubland, grassland, cropland, built-up, bare/sparse vegetation, snow/ice, permanent water, herbaceous wetland, mangroves, moss/lichen | 9: water, trees, flooded vegetation, crops, built area, bare ground, snow/ice, clouds, rangeland |
| Reported accuracy | about 75% overall worldwide (ESA's own validation) | — |
| Licence | CC-BY 4.0 | CC-BY 4.0 |

- **Why both.** The maps come from different teams, methods and training data, so they make different mistakes. Keeping only pixels where both agree, and where each is at least 90% one class, removes much of either map's individual error. Where both are confident they agree 82–95% of the time. The cost is that 16–40% of each district gets no label.
- **Why 2021.** Agreement needs both maps for the same year, and WorldCover exists only for 2020 and 2021. 2021 is the newer edition, made with ESA's improved method.
- **Key limitation.** Each map gives one land-cover class per pixel for the whole year, describing land cover rather than greenness on a given date. A field is "cropland" whether it is green in October or bare in May. That is why the maps show almost no bare ground here, and why the bare class is trained on May imagery (below).
- **Combining the classes.** Both maps are reduced to six shared classes: water, trees, cropland, grass/shrub, built-up and bare. Classes not used (wetland, mangroves, snow, clouds and so on) still count against the 90% purity rule.

**Classes**

| Class | Training pixels |
|---|---|
| Water, trees, built-up | October 2021, on those labels |
| Green crop/grass | October 2021, on cropland and grass/shrub labels |
| Bare/dry land | May 2021 (pre-monsoon, harvested fields), on the same labels |

- The maps contain almost no bare ground, because a dry October field is still "cropland" to them. The dry season supplies the bare examples instead.
- Green and bare are each split into spectral subclasses with k-means. A May subclass that is still green (irrigated sugarcane) is dropped.
- Vegetation = trees + green crop/grass.

**Classifier.** Each subclass is a multivariate normal distribution. A pixel goes to the most likely class, with equal priors. The covariance inverse and log-determinant come from a hand-written Cholesky factorisation (`mlc.py`).

## Results

| Test | Result |
|---|---|
| 43 Beed reference sites (vegetation vs not) | classifier **42/43**, NDVI > 0.55 41/43, NDVI > 0.30 39/43 |
| Jalna (held out) vs land-cover labels | 78% overall, 84% balanced, kappa 0.16 |

| October | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vegetation % | 79 | 79 | 83 | **51** | 90 | 90 | 81 | 81 | 79 | 81 |
| Bare/dry % | 14 | 15 | 9 | **42** | 2 | 1 | 13 | 12 | 16 | 12 |

- **2018, an official drought year, is the clear outlier:** 42% of Beed was bare or dry, against 1–16% in every other year.
- **Vegetation is not declining year on year.**
- **2015 (also a drought year) is not low,** because its crops were moderately green. The classifier counts moderately green crops as vegetation, so it behaves much like an NDVI ≈ 0.40 threshold.
- **2019 and 2020 rest on only 54% and 39% of the district** (late-monsoon cloud).
- **Low kappa on Jalna:** it comes mostly from dense green crops being labelled "trees". Both count as vegetation, so the vegetation totals are unaffected.

**Other districts, October 2021** (`outputs/districts.png`)

| District | Role | Vegetation % | Bare/dry % |
|---|---|---:|---:|
| Beed | study area | 81 | 13 |
| Jalna | held out | 86 | 6 |
| Ahilyanagar | training | 79 | 12 |
| Latur | training | 90 | 2 |
| Kolhapur | training | 91 | 4 |

- 2021 was a wet year, so every district is mostly green.
- Kolhapur's forest along the Western Ghats shows as trees.
- Beed and Ahilyanagar, both drought-prone, have the most bare land.
- The three training districts are not independent tests (the classifier was trained on pixels from them). Parts of Latur and Ahilyanagar were cloudy.

**Single-date examples** (`outputs/single/`, made with `./run.sh --date <date> --region <district>`)

| District | Date | Cloud-free % of district | Vegetation % | Bare/dry % |
|---|---|---:|---:|---:|
| Beed | 2015-10-10 | 89 | 75 | 20 |
| Beed | 2016-10-28 | 89 | 70 | 25 |
| Beed | 2018-10-02 | 73 | 63 | 31 |
| Beed | 2022-10-29 | 88 | 78 | 14 |
| Beed | 2024-10-26 | 85 | 82 | 13 |
| Kolhapur | 2018-10-09 | 56 | 91 | 3 |
| Kolhapur | 2023-10-24 | 68 | 86 | 8 |

- **Same month, two districts.** In October 2018 Beed was 31% bare on the 2nd, while Kolhapur was only 3% bare a week later.
- **Single dates also reflect harvest timing.** Beed on 2016-10-28 was 25% bare despite a good monsoon: by late October many kharif fields have already been harvested. For this reason the year-to-year comparison uses October monthly means, which average over all dates in the month.

**Limitations**
- Labels come from 2021 maps and are applied to other years.
- The bare class comes from May rather than October.
- The reference sites were interpreted from images by one reviewer, not visited in the field.

## Why not a neural network?

A neural network was considered as an alternative to the maximum likelihood classifier.

**Exploratory attempt.** A neural classifier was implemented separately and trained on a university lab machine.
- With the full feature set, training was too slow to be practical.
- A reduced feature subset was then tried to make training feasible. Even after 1–2 hours of training, it performed worse than the maximum likelihood classifier.

**Why it is unlikely to help with the current ground truth.**
- **The same label errors carry over.** A network trained on the same reference labels learns the same weaknesses: 2021 land-cover maps applied to other years, the bare class taken from May rather than October, and the maps not separating dense crops from trees. A more flexible model tends to fit these errors more closely rather than correct them.
- **There is no room to show an improvement.** The independent check has only 43 sites, and the classifier already gets 42 right. Even a perfect model could gain only one site, which is not evidence of better accuracy.
- **Accuracy is limited by the labels, not by model capacity.** The maximum likelihood classifier is fast and transparent, and every step is written by hand, as the course requires.

**When a neural network would be worthwhile.** With better reference data: October-specific field observations, more independently checked sites across several years, or date-specific labels such as Google's Dynamic World. A patch-based network could then also use field shape and texture, which a per-pixel classifier cannot see.

## Files

| File | Purpose |
|---|---|
| `run.py` | runs everything and evaluates |
| `download.py` | Landsat composites (a month or a single date) from Planetary Computer |
| `labels.py` | reference labels from the two land-cover maps |
| `train.py` | training pixels, training, prediction |
| `mlc.py` | maximum likelihood classifier and k-means |
| `geo.py` | UTM projection, district grid and mask |
| `figures.py` | maps, chart, single summary image |
| `config.py` | districts, years, bands, classes |
| `data/boundaries/` | district polygons (Survey of India 2025) |
| `data/reference_sites.csv` | the 43 interpreted reference sites |

Outputs go to `outputs/`:
- `single/`: single-date maps (`--date`), with seven examples included
- `metrics.json`: accuracy and model summary
- `beed_vegetation.csv`: yearly class shares
- `reference_sites.csv`: per-site predictions
- `maps.png`, `vegetation.png`, `summary.png`: figures for Beed
- `districts.png`: all five districts, October 2021
- `classified/`: one GeoTIFF per year

