# Supplementary results: per-batch, per-phase drift tables

These tables expand the PSI and MDM tables of Section 3 of the companion
SoftwareX paper (*Drift_detectors_pack: an extensible and dependency-frugal toolkit for drift monitoring of industrial soft sensors*) to all ten test batches (91-100) and all four
fermentation phases. The paper reports PSI for three representative fault
batches only (substrate-feed 91 and 95; aeration 94); the six fault batches
are 91, 94, 95, 97, 99 and 100, and the four near-in-control batches are 92,
93, 96 and 98. The tables are numbered R1-R4 (repository tables) so that they
are not confused with Tables S1-S3 of the paper's supplementary material.

All values are computed against the LSTM training set (in-control batches
1-60) of Metcalfe *et al.* (2025).

Source JSON for the same numbers:

- `expA_per_phase.json` --- PSI / KS per fermentation phase (Tables R1, R2).
- `expA_multivar_per_phase.json` --- MMD / PCA-CD / KDQ-Tree per phase (Table R4).
- `expB_per_phase.json` --- soft-sensor CV / MAE / RMSE and MDM per phase for the four-model panel RF, CART, SVM, LSTM (Table R3 and the MDM table of the paper).
- `ablation_results.json` --- ablation of the MDM design choices (Table S2 of the paper), written by `run_ablation.py`.
- `predictions_dump.json` --- per-batch, per-phase predictions of the four models and the ground truth, so that `run_ablation.py --from-dump` runs without the models.

---

## Table R1. Per-variable PSI per fermentation phase, all ten test batches

| Phase | Batch | PSI Fs | PSI Aer | PSI DO2 | PSI CO2 |
|---|---|---|---|---|---|
| lag | 91 | 3.443 | 0.000 | 1.587 | 3.788 |
| lag | 92 | 0.000 | 0.000 | 1.063 | 0.278 |
| lag | 93 | 0.000 | 0.000 | 1.149 | 0.296 |
| lag | 94 | 0.000 | 2.391 | 1.775 | 2.164 |
| lag | 95 | 3.443 | 0.000 | 2.511 | 3.794 |
| lag | 96 | 0.000 | 0.000 | 0.292 | 0.049 |
| lag | 97 | 3.443 | 0.000 | 2.601 | 3.789 |
| lag | 98 | 0.000 | 0.000 | 0.345 | 0.308 |
| lag | 99 | 0.000 | 2.391 | 0.984 | 2.167 |
| lag | 100 | 0.000 | 2.391 | 1.783 | 2.295 |
| log | 91 | 3.755 | 0.000 | 0.662 | 6.622 |
| log | 92 | 0.000 | 0.000 | 2.335 | 0.473 |
| log | 93 | 0.000 | 0.000 | 2.743 | 0.433 |
| log | 94 | 0.000 | 1.888 | 2.983 | 1.917 |
| log | 95 | 3.755 | 0.000 | 3.660 | 6.530 |
| log | 96 | 0.000 | 0.000 | 0.470 | 0.421 |
| log | 97 | 3.755 | 0.000 | 2.481 | 6.426 |
| log | 98 | 0.000 | 0.000 | 2.349 | 0.549 |
| log | 99 | 0.000 | 1.888 | 1.833 | 1.844 |
| log | 100 | 0.000 | 1.888 | 0.187 | 2.080 |
| stationary | 91 | 3.741 | 0.000 | 14.858 | 24.209 |
| stationary | 92 | 3.741 | 0.000 | 1.475 | 2.166 |
| stationary | 93 | 3.741 | 0.000 | 4.195 | 2.386 |
| stationary | 94 | 3.741 | 0.000 | 16.241 | 14.881 |
| stationary | 95 | 3.741 | 0.000 | 18.440 | 24.204 |
| stationary | 96 | 3.741 | 0.000 | 5.256 | 2.379 |
| stationary | 97 | 3.741 | 0.000 | 5.571 | 2.960 |
| stationary | 98 | 3.741 | 0.000 | 2.371 | 2.449 |
| stationary | 99 | 3.741 | 0.000 | 8.968 | 11.020 |
| stationary | 100 | 3.741 | 0.000 | 4.194 | 2.741 |
| death | 91 | 6.528 | 0.062 | 12.248 | 28.028 |
| death | 92 | 8.055 | 1.014 | 11.632 | 9.390 |
| death | 93 | 8.055 | 1.029 | 11.262 | 10.709 |
| death | 94 | 8.055 | 1.014 | 15.155 | 16.345 |
| death | 95 | 20.795 | 1.026 | 16.383 | 19.867 |
| death | 96 | 8.055 | 1.014 | 8.289 | 7.462 |
| death | 97 | 7.868 | 1.015 | 10.989 | 7.484 |
| death | 98 | 8.055 | 1.014 | 9.498 | 7.818 |
| death | 99 | 8.055 | 0.057 | 8.265 | 15.623 |
| death | 100 | 8.055 | 1.014 | 10.727 | 11.898 |

## Table R2. Kolmogorov-Smirnov statistic per fermentation phase, batches 91-100 vs reference 1-60

| Phase | Batch | KS Fs | KS Aer | KS DO2 | KS CO2 |
|---|---|---|---|---|---|
| lag | 91 | 0.336 | 0.000 | 0.288 | 0.261 |
| lag | 92 | 0.000 | 0.000 | 0.118 | 0.052 |
| lag | 93 | 0.000 | 0.000 | 0.223 | 0.092 |
| lag | 94 | 0.000 | 0.141 | 0.128 | 0.150 |
| lag | 95 | 0.336 | 0.000 | 0.352 | 0.240 |
| lag | 96 | 0.000 | 0.000 | 0.143 | 0.060 |
| lag | 97 | 0.336 | 0.000 | 0.320 | 0.263 |
| lag | 98 | 0.000 | 0.000 | 0.094 | 0.113 |
| lag | 99 | 0.000 | 0.141 | 0.156 | 0.169 |
| lag | 100 | 0.000 | 0.141 | 0.129 | 0.234 |
| log | 91 | 0.182 | 0.000 | 0.379 | 0.398 |
| log | 92 | 0.000 | 0.000 | 0.307 | 0.182 |
| log | 93 | 0.000 | 0.000 | 0.371 | 0.104 |
| log | 94 | 0.000 | 0.113 | 0.426 | 0.182 |
| log | 95 | 0.182 | 0.000 | 0.531 | 0.506 |
| log | 96 | 0.000 | 0.000 | 0.156 | 0.138 |
| log | 97 | 0.182 | 0.000 | 0.197 | 0.383 |
| log | 98 | 0.000 | 0.000 | 0.208 | 0.110 |
| log | 99 | 0.000 | 0.113 | 0.276 | 0.113 |
| log | 100 | 0.000 | 0.113 | 0.198 | 0.368 |
| stationary | 91 | 0.207 | 0.000 | 0.842 | 0.968 |
| stationary | 92 | 0.207 | 0.000 | 0.426 | 0.210 |
| stationary | 93 | 0.207 | 0.000 | 0.549 | 0.162 |
| stationary | 94 | 0.207 | 0.000 | 0.910 | 0.818 |
| stationary | 95 | 0.207 | 0.000 | 0.947 | 0.965 |
| stationary | 96 | 0.207 | 0.000 | 0.352 | 0.171 |
| stationary | 97 | 0.207 | 0.000 | 0.357 | 0.227 |
| stationary | 98 | 0.207 | 0.000 | 0.296 | 0.210 |
| stationary | 99 | 0.207 | 0.000 | 0.608 | 0.727 |
| stationary | 100 | 0.207 | 0.000 | 0.537 | 0.418 |
| death | 91 | 0.274 | 0.073 | 0.787 | 0.986 |
| death | 92 | 0.274 | 0.064 | 0.701 | 0.470 |
| death | 93 | 0.274 | 0.064 | 0.625 | 0.786 |
| death | 94 | 0.274 | 0.064 | 0.945 | 0.899 |
| death | 95 | 1.000 | 0.064 | 0.942 | 0.986 |
| death | 96 | 0.274 | 0.064 | 0.416 | 0.331 |
| death | 97 | 0.563 | 0.064 | 0.375 | 0.356 |
| death | 98 | 0.274 | 0.064 | 0.416 | 0.480 |
| death | 99 | 0.274 | 0.045 | 0.600 | 0.885 |
| death | 100 | 0.274 | 0.064 | 0.485 | 0.679 |

## Table R3. Soft-sensor error per fermentation phase

> **Regenerate.** As of the SoftwareX revision, Experiment 2 uses a
> structurally diverse four-model panel served by the STAMM model
> registry --- **RF** and **CART** (Acosta-Pavas et al., 2024) and
> **SVM** and **LSTM** (STAMM, 2026) --- loaded as-is (no retraining).
> The per-batch MAE/RMSE for this panel are stored in the STAMM model
> registry database and are also reproduced locally by
> `python -m use_cases.IndPenSim.experiments.run_experiment_2`
> (writes `expB_per_phase.json`).

## Table R4. Multivariate drift detectors per fermentation phase

MMD uses the median-distance bandwidth heuristic. PCA-CD reports a
KL-divergence-style score and is sensitive to scale (see the practical observations in Section 3 of
the paper); a clean separation between fault and in-control batches
requires per-variable standardisation that the current evaluation does
not apply. KDQ-Tree is reported on the same partition.

| Phase | Batch | MMD (median) | PCA-CD | KDQ-Tree |
|---|---|---|---|---|
| lag | 91 | 0.164 | 8.593e+04 | 1.000 |
| lag | 92 | 0.089 | 3.352e+06 | 0.987 |
| lag | 93 | 0.030 | 6.515e+05 | 0.999 |
| lag | 94 | 0.025 | 5.095e+05 | 0.999 |
| lag | 95 | 0.093 | 1.777e+06 | 0.989 |
| lag | 96 | 0.030 | 6.265e+05 | 0.997 |
| lag | 97 | 0.096 | 7.563e+05 | 1.000 |
| lag | 98 | 0.016 | 1.390e+05 | 0.990 |
| lag | 99 | 0.408 | 2.272e+07 | 1.000 |
| lag | 100 | 0.023 | 2.998e+05 | 0.993 |
| log | 91 | 0.039 | 7.370e+07 | 1.000 |
| log | 92 | 0.004 | 1.349e+07 | 0.968 |
| log | 93 | 0.009 | 4.254e+06 | 1.000 |
| log | 94 | 0.001 | 4.197e+06 | 1.000 |
| log | 95 | 0.049 | 8.459e+07 | 1.000 |
| log | 96 | 0.023 | 3.923e+07 | 1.000 |
| log | 97 | 0.001 | 6.477e+05 | 1.000 |
| log | 98 | 0.007 | 1.329e+07 | 0.984 |
| log | 99 | 0.050 | 1.054e+08 | 1.000 |
| log | 100 | 0.013 | 1.299e+07 | 1.000 |
| stationary | 91 | 0.460 | 4.342e+08 | 1.000 |
| stationary | 92 | 0.018 | 6.538e+06 | 1.000 |
| stationary | 93 | 0.162 | 9.984e+07 | 1.000 |
| stationary | 94 | 0.098 | 6.633e+07 | 1.000 |
| stationary | 95 | 0.498 | 4.870e+08 | 1.000 |
| stationary | 96 | 0.200 | 1.234e+08 | 0.999 |
| stationary | 97 | 0.024 | 1.064e+07 | 0.994 |
| stationary | 98 | 0.067 | 3.097e+07 | 0.992 |
| stationary | 99 | 0.474 | 4.583e+08 | 1.000 |
| stationary | 100 | 0.012 | 2.479e+06 | 1.000 |
| death | 91 | 0.864 | 9.341e+08 | 1.000 |
| death | 92 | 0.139 | 1.801e+07 | 1.000 |
| death | 93 | 0.847 | 5.924e+08 | 1.000 |
| death | 94 | 0.295 | 1.539e+08 | 1.000 |
| death | 95 | 0.802 | 5.271e+08 | 1.000 |
| death | 96 | 0.228 | 1.018e+08 | 1.000 |
| death | 97 | 0.158 | 6.770e+07 | 1.000 |
| death | 98 | 0.097 | 4.388e+06 | 1.000 |
| death | 99 | 0.840 | 7.586e+08 | 1.000 |
| death | 100 | 0.136 | 3.832e+07 | 1.000 |

---

## Per-soft-sensor coefficient of variation (CV) per fermentation phase

> **Regenerate.** Companion table to the MDM table of the paper, for the
> RF / CART / SVM / LSTM panel. `CV = RMSE(y, y_hat) / mean(y)` requires
> the ground-truth penicillin trace and is a research-time diagnostic,
> not a deployment signal. Stored in the STAMM model registry database and
> reproduced locally by
> `python -m use_cases.IndPenSim.experiments.run_experiment_2`
> (`expB_per_phase.json`, fields `perf.{RF,CART,SVM,LSTM}.CV`).
