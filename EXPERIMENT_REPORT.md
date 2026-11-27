# Experiment Report

## 1. Experiments Performed

| # | Experiment | What it tested | What it produced |
| --- | --- | --- | --- |
| 1 | MODIS NDVI pipeline reproduction | Re-derived October NDVI for 2018 directly from raw MOD09A1 tiles and compared to the committed output | Exact match (max difference 0.0), confirming `vegetation.py`/`common.py` reflect the raw data with no silent drift |
| 2 | NDVI threshold sensitivity sweep | Vegetated-area response to the classification cutoff, from NDVI>0.30 up to NDVI>0.50, across all ten years | At 0.30 the footprint moves only 62.9 km² (0.9%) over the decade; at 0.50 it moves 5,196 km² — the low threshold is saturated |
| 3 | Fixed-footprint vs. naive observed-area comparison | Whether a per-year "observed area" denominator biases the trend relative to a constant 10-year common footprint | Fixed footprint of 32,532 pixels (6,983 km², 65.7% of the district) used for every year; naive comparison was found to inflate apparent change |
| 4 | Fractional Vegetation Cover (FVC) and exact trend tests | Linear endmember mixing (soil=0.15, vegetation=0.90, with sensitivity runs at 0.05/0.95, 0.20/0.85, and pooled percentiles) over the ten Octobers, tested with the exact (not normal-approximation) Mann-Kendall test and Sen's slope | No statistically significant monotonic trend at n=10; Sen's slope +0.29 km²/yr at NDVI>0.30, OLS slope +1.67 km²/yr |
| 5 | Rainfall cross-validation | Correlation of vegetation metrics with CHIRPS SPI-1/3/6, plus a leave-one-year-out (LOYO) robustness check | Pearson r=0.87 between October vegetated area and SPI at NDVI>0.50; LOYO mean 0.86 (range 0.82–0.87) across the ten omit-one-year refits |
| 6 | 30 m Landsat Gaussian Maximum-Likelihood classification (separate codebase) | A hand-written Gaussian MLC trained on Ahilyanagar/Latur/Kolhapur, held out on Jalna, then applied to Beed, to cross-check the 463 m MODIS classification at finer resolution | Jalna hold-out: 78% overall accuracy, 84% balanced accuracy, kappa 0.16; Beed bare-land fraction 13.6% vs. 0.12% under MODIS (116×) |
| 7 | Four-policy QA/processing experiment (A–D) | Effect of progressively looser MODIS QA filtering (A: strict QA + composite dates, B: strict QA + actual pixel dates, C: + marginal-quality observations, D: C + daily LST) on data coverage and output validity | Coverage rose from 0.69% to 63.85% for 2024 from policy A to C; policy D added only 0.03 pp over C; up to 67% of policy-C area returned VHI values outside the valid [0,100] range |
| 8 | Crop-yield validation | Whether vegetation-index-based indicators (30 calibrations tested) predict official district crop yields (125 records, 5 crops, 25 years; calibrated on 2001–2019, evaluated on 2020–2024) better than a trivial previous-year-yield baseline | Negative result — every indicator calibration was beaten by the previous-year baseline on held-out years |
| 9 | Independent reference-site check | Comparison of the MODIS NDVI classification against 43 Sentinel-2-interpreted reference sites, evaluated both as a kNN classifier and a simple NDVI threshold baseline | kNN confusion matrix tn=12/fp=0/fn=0/tp=13; NDVI baseline tn=11/fp=1 — both consistent with the MODIS-based result |

Experiments 1–5 and 9 use the primary MODIS pipeline in this repository; experiment 6 uses the separate 30 m Landsat MLC codebase, included here because its result is cross-checked against the MODIS output rather than run independently.

## 2. How to Run the Pipeline

The repository does not use `uv` or a `main.py` entry point; it is a plain Python project run module by module. The verified steps:

1. Clone the repository and move into it: `git clone https://github.com/abhaychandra123/gnr605 && cd gnr605`.
2. Install the MODIS pipeline's dependencies: `pip install --break-system-packages -r pipeline/assignment/requirements.txt`.
3. Run the core NDVI/vegetation pipeline: `cd pipeline/assignment && python3 vegetation.py`. This reads the raw MOD09A1 tiles under `data/assignment/raw/<year>/` and writes the processed NDVI and observation rasters to `data/assignment/processed/`.
4. Run the cover-metrics analysis (fractional vegetation cover, exact Mann-Kendall trend test, Sen's slope, rainfall correlation): `python3 cover_metrics.py`. This writes `results/assignment/cover_metrics.csv`, `trend_tests.json`, and `rainfall_validation.json`.
5. For the four-policy QA experiment and crop-yield validation, run the corresponding scripts under `pipeline/` that produce `results/study_corrected/research_results.md` and `results/study_corrected/crop_yields.csv`.
6. For the Landsat classifier (separate codebase, not part of this repository), follow its own README: install its dependencies, then run `download.py`, `labels.py`, `train.py`, and `run.py` in sequence to reproduce the Gaussian Maximum-Likelihood classification and figures.

On a Linux cluster node, the Landsat compiled-extension build step (`pipeline/landsat/analyze.py`, `transitions.py`, `aerosol_audit.py`) needs a one-line patch: those scripts hardcode a macOS `clang++ -dynamiclib` build command, which fails on Linux. Building with `extra_compile_args`/`extra_link_args` set to `['-shared', '-fPIC']` and a `.so` output extension instead of `.dylib` fixes this; a tested patch for this is available separately (`linux-build.patch`).

## 3. Observations

- The MODIS NDVI pipeline reproduces exactly from raw tiles (max difference 0.0 against the committed 2018 output), so downstream metrics are trustworthy as a function of the raw data.
- The commonly used NDVI>0.30 vegetation threshold is saturated for this district: it reclassifies only 0.9% of the fixed 6,983 km² footprint across the full decade, versus 5,196 km² at NDVI>0.50 — so low-threshold "no change" results mostly reflect where the cutoff sits, not the land.
- Using a fixed ten-year common footprint (32,532 pixels, 65.7% of the district) rather than each year's own observed area removes a source of apparent, non-physical year-to-year change.
- The exact Mann-Kendall test (not the normal approximation, appropriate for n=10) found no statistically significant monotonic trend in fractional vegetation cover over 2015–2024; Sen's slope and OLS slope are both small and positive (+0.29 and +1.67 km²/yr respectively at NDVI>0.30), so the data fails to reject "no trend" rather than proving one.
- October vegetated area correlates strongly with CHIRPS rainfall (SPI) at the higher NDVI>0.50 threshold (Pearson r=0.87), and this holds up under a leave-one-year-out refit (mean 0.86, range 0.82–0.87) — though the threshold itself was chosen after inspecting the same ten years, so this checks year-robustness, not threshold-selection bias.
- The independent 30 m Landsat classifier (separate codebase) generalizes moderately to held-out data (Jalna: 78% overall accuracy, kappa 0.16) and finds substantially more bare land in Beed than MODIS does (13.6% vs. 0.12%, a 116× difference). This is consistent with a mixed-pixel effect at 463 m resolution, but sensor, classifier, acquisition dates, footprint, and class definitions all differ at once, so the comparison does not isolate resolution as the cause.
- Loosening MODIS QA filtering substantially increases usable 2024 coverage (0.69% → 63.85% from the strictest to the third policy), but the loosest policy adds negligible further coverage (+0.03 pp) while up to 67% of the third policy's area returns Vegetation Health Index values outside the valid [0,100] range — looser QA trades coverage for validity, not a free gain.
- None of 30 tested vegetation-index-based calibrations beat a trivial previous-year-yield baseline when predicting official crop yields on held-out years (2020–2024) — a negative result for using this vegetation signal as a yield predictor in its current form.
- An independent check against 43 Sentinel-2-interpreted reference sites (kNN and NDVI-threshold baseline) is consistent with the main MODIS classification, with no false negatives and at most one false positive across both methods.

## 4. Conclusion

The experiments establish that the MODIS-based pipeline reproduces the raw data exactly and that its apparent decade-long stability in vegetation cover is largely an artifact of a saturated classification threshold rather than evidence of no change: at a higher, non-saturated threshold the same data shows meaningfully more area in transition, though still without a statistically significant monotonic trend at n=10. Three independent checks — CHIRPS rainfall correlation, a 30 m Landsat classifier, and Sentinel-2-interpreted reference sites — are each consistent with the MODIS-based classification, which supports its basic validity even though none of them isolates a single confounding factor (such as resolution) in full. The project's two negative results — QA loosening trading coverage for validity rather than providing a free gain, and no vegetation-index calibration beating a trivial previous-year-yield baseline — are genuine findings about the limits of this data and this approach, not failures of the pipeline itself.
