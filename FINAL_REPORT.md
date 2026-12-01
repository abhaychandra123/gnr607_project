# Ten Octobers of vegetation cover in Beed, Maharashtra

GNR 607 | Course project and supplementary experimental report

**Objective.** Identify a recurrently drought-prone district, estimate its October vegetation-covered area for 2015–2024 from downloaded satellite imagery, plot the ten-year series, and assess whether cover is low or declining. We additionally tested whether vegetation indicators correspond to rainfall and agricultural outcomes. Beed (LGD 523) was selected using its [district disaster management plan](../data/assignment/sources/beed_ddmp_2022_2023.pdf), which documents recurrent drought. The official Survey of India ABDB 2025 district polygon was held fixed; its centre-based MODIS raster area is 10,635.7 km².

## 1. Data and primary methodology

| Input | Role |
|---|---|
| Terra MOD09A1 C6.1 (43 eight-day composites, seven reflectance bands plus QA, StateQA and DayOfYear; 463.313 m grid) | Main October area calculation, 2015–2024 |
| MOD13A2 NDVI, MOD11A2 eight-day LST and MOD11A1 daily LST | Historical VCI, TCI and VHI reconstruction, 2001–2024 |
| Landsat 8 C2 L2 (67 scenes, 573 tiles); separate Landsat 8/9 C2 L2 composites (30 m) | Strict-QA NDVI and later multispectral classification, respectively |
| CHIRPS daily precipitation (1981–2024); 125 official crop records (25 agricultural years, five crops) | SPI and exploratory crop-impact analysis |
| Survey of India ABDB 2025; ESA WorldCover and Esri/Impact Observatory LULC 2021; Sentinel-2 October 2022 | Boundary, cropland weights, classifier labels and interpreted reference sites |

The core MODIS algorithm projects polygon vertices to the native sinusoidal grid, applies an even-odd scanline district mask, decodes QA flags and accepts pixels using actual October observation dates. It calculates NDVI = (NIR − red)/(NIR + red) for each accepted observation, averages NDVI by pixel and classifies vegetation using NDVI > 0.30. Classified area equals the pixel count × 0.214659 km². Missing observations are unknown, never bare. The fixed temporal footprint is the intersection of the ten annual valid masks. Core assignment calculations are explicit loops/arithmetic; rasterio handles I/O, NumPy stores arrays and Matplotlib displays results. The later MLC uses explicit statistical formulas and NumPy array operations. See [assignment method and run instructions](../pipeline/assignment/README.md).

![Required vegetation-area plot](../results/assignment/year_vs_vegetation_area.png)

## 2. Completed experiments and findings

| Experiment | Result / interpretation |
|---|---|
| Literature review (Taji & Keskar, Somni et al., Andure et al.; Kulkarni et al. screened) | Predicting VHI from VCI and TCI, its defining components, can reconstruct an identity rather than demonstrate forecasting skill. [Review](../literature/notes/paper_review.md) |
| VHI reconstruction; date and QA audits | Initial October 2020 VHI ≈91.4 on only 26.17% of provisional district support; October 2024 ≈107 on 0.97%. Actual selected-pixel dates and quality flags materially affect coverage. [Pilot](../results/andure/pilot_review.md), [date audit](../results/andure/date_audit_review.md), [QA audit](../results/andure/detailed_quality_review.md) |
| Four processing policies (A strict/start dates; B actual dates; C screened marginal NDVI; D daily LST) | With corrected cropland weighting, October 2024 VHI coverage rose 0.69 → 14.31 → 63.82 → 63.85%. Coverage is not accuracy; current values may exceed historical extrema. Reference period 2001–2019; evaluation 2020–2024. [Controlled results](../results/study/research_results.md), [corrected results](../results/study_corrected/research_results.md) |
| Boundary and crop-weight corrections | 8.56% of the old GAUL polygon lay outside official Beed. WorldCover-derived crop fractions total 76.81% of the corrected grid-integrated area. Repeated the analysis on the official boundary; fixed 2021 crop fractions are not historical field maps. [Boundary audit](../results/study/boundary_validation.json), [weight sensitivity](../results/study_corrected/crop_weight_effect.csv) |
| Observation-count and footprint sensitivity | Requiring two valid observations per October leaves 4.24% common coverage; one leaves 65.66% (32,532 pixels; 6,983.3 km²). Omitting 2024 yields 86.37%; 10,263 pixels are missing only that year. [Coverage audit](../results/assignment/coverage_by_omitted_year.csv) |
| Primary area, trends and threshold tests | From 2023 to 2024 observed coverage fell 93.3% → 69.1%; observed vegetation area fell ~2,577 km² but common-footprint area fell only ~0.64 km². At 0.30, area fell four times and rose five times; OLS slope +1.67 and Sen slope +0.29 km²/year. No setting in the original 3 thresholds × 2 observation rules decreased every year. [Annual table](../results/assignment/year_vs_vegetation_area.csv), [six settings](../results/assignment/area_all_sensitivities.csv) |
| NDVI distributions, maps and drought response | At 0.30, 99.1–100% of the fixed footprint is classified as vegetation. In 2018 mean NDVI was 0.439, versus 0.620 in 2019. Coarse mixed pixels and a permissive threshold can hide changes in vegetation density. [Maps](../results/assignment/october_vegetation_maps.png), [false colour](../results/assignment/october_false_colour.png) |
| Rainfall reconstruction | CHIRPS district rainfall; gamma-based SPI-1/3/6/12 using a 1981–2019 reference, with fit diagnostics and exploratory seasonal trends. October SPI-3 was −1.69 (2018) and −1.13 (2023), the two driest in the decade. Rainfall agreement is construct validity, not pixel classification accuracy. [SPI](../results/study_corrected/rainfall_spi.csv), [fit diagnostics](../results/study_corrected/spi_gamma_fit_review.csv) |
| Strict Landsat NDVI and aerosol sensitivity | Valid coverage 0.41–97.2%; only 79 pixels (0.0711 km²) common to all ten years. Allowing high aerosol in a diagnostic increases common coverage to 13.44%, without establishing reflectance quality. Pairwise 2017–18 net threshold-crossing loss 358.3 km² on 29.1% shared district support; pairs cannot be added into a decade change. [Landsat report](../results/landsat/landsat_report.md) |
| Sentinel-2 and kNN reference pilot | CropHarvest had only five Beed labels, unsuitable for October 2022 live vegetation. Of 64 selected sites, 14 lacked suitable imagery and seven were ambiguous. One AI interpreter labelled 43 usable sites; western training (18) and eastern test (25) were spatially separated. Standardized five-band 3-NN agreed on 25/25 test sites; NDVI >0.30 on 24/25. One disagreement; nine of 12 non-green test sites were water. [Protocol](../results/reference/protocol.md), [evaluation](../results/reference/evaluation.json) |

## 3. Additional classifier and feature experiments

The separate Landsat 8/9 maximum likelihood classifier uses October mean blue, green, red, NIR, SWIR1 and SWIR2 reflectance. It accepts clear QA_PIXEL and valid DN ranges, unlike the older strict-QA Landsat pipeline, which also excludes high aerosol, saturation and other flags. The two coverages must not be conflated.

Training uses Ahilyanagar, Latur and Kolhapur; Jalna is geographically held out and Beed is excluded from training. ESA WorldCover and Esri 2021 maps must agree at ≥90% purity. Six source label categories map to five output classes (water, trees, built, green crop/grass, bare); vegetation = trees + green. Bare examples come from May 2021 agricultural pixels. Green is split into two k-means clusters and bare into three, with the greener May cluster dropped (centroid NDVI >0.5). Seven Gaussian components remain (40,272 retained samples), using equal component scores, maximum log-likelihood and handwritten Cholesky factorization. No covariance regularization is implemented in the inspected code.

| Saved feature experiment | Jalna map agreement | Beed interpreted sites |
|---|---:|---:|
| October, bare training from May 2021 (primary) | 77.7% | 42/43 |
| October, bare training from October 2018 | 77.5% | 40/43 |
| October + May bands | 96.4% | 36/43 |
| October + surface temperature | 90.2% | 37/43 |
| October + May + temperature | 95.8% | 38/43 |

Additional features improved agreement with Jalna's annual land-cover labels but reduced agreement with the selected Beed live-greenness reference sites. Jalna validation combines green and bare into crop/grass; it cannot validate their separation. Primary kappa is 0.163. The temperature-anomaly variant appears in code but has no saved result. The classifier README also describes a separate neural-network trial; its code, logs and quantitative results are not in the inspected commit, so no performance claim is made here. Model selection using the 43-site comparison makes these exploratory, not an untouched test set.

In 2018 the primary classifier maps 51.04% vegetation and 41.68% bare/dry among classified pixels; 2023 has 15.62% bare. Annual coverage falls to 53.66% in 2019 and 38.54% in 2020. The ten-year mean bare share is ~13.6% versus ~0.12% MODIS below-threshold area, but sensor, dates, QA, classifier, classes and support differ. Single-date examples and October 2021 five-district maps also illustrate spatial detail and harvest timing; training districts are not independent tests. [Classifier](../ml_classifier/README.md), [feature results](../ml_classifier/outputs/feature_comparison.csv), [annual results](../ml_classifier/outputs/beed_vegetation.csv), [confusion matrices](../ml_classifier/outputs/metrics.json).

## 4. Crop outcomes and supplementary presentation analysis

For chickpea, rabi jowar and wheat, detrended-yield calibrations used 2001–2019 and evaluated 2020–2024. Previous-year yield outperformed all 30 tested indicator calibrations. Policy C crop-weighted VHI MAEs were 168.5, 592.1 and 668.8 kg/ha, versus 94.7, 258.1 and 316.6 for persistence. All 15 held-out crop-years exceeded their fitted historical trends, so below-trend crop-loss detection was not evaluated. This is retrospective evidence, not operational forecast validation. [Impact results](../results/study_corrected/research_results.md).

The presentation additionally reports an extended NDVI threshold sweep, clipped linear fractional vegetation cover (FVC; soil/canopy endmembers 0.15/0.90 and sensitivity alternatives), Mann–Kendall tests, rainfall correlations and leave-one-year-out correlation checks. Reported October 2018 FVC is about 38% of the fixed footprint; Spearman agreement with SPI-3 increases from 0.49 at threshold 0.30 to 0.87 at 0.50. These are presentation-reported analyses; the generating scripts and full extended result tables should accompany the final submission. The 0.50 cutoff was selected in-sample and FVC is a model-based NDVI transformation, not measured canopy area.

## 5. Conclusion and reproducibility

No sustained year-on-year vegetation loss was detected on the fixed MODIS footprint; an absolute definition of low cover requires an external ecological benchmark. The 2018 drought signal is clear, while the 2023 rainfall deficit is poorly represented by the saturated 0.30 rule. Coverage, mixed pixels and threshold choice are key methodological limitations. The remaining 34.34% of Beed is not represented by the common footprint, and ten annual observations have limited trend-detection power. Rainfall and interpreted imagery corroborate aspects of the result but do not replace field validation.

The historical audit records 38 passing tests, source hash and grid checks, 90 independent sampled MODIS pixel-year reconstructions and 1,050 Landsat pixel-year checks. These concern computation, not physical classification truth. See [MODIS validation](../results/assignment/validation.json), [Landsat validation](../results/landsat/validation.json) and the [repository guide](../README.md). Large Landsat caches must be reacquired to rebuild; the later MLC also requires the five original district polygons and reference-site input CSV. AI was used in code implementation and in the single-interpreter Sentinel-2 pilot; its use does not establish independent ground truth.
