# Disagreement metrics (used by MDM)

This folder is **not a detector**. It holds the six pair-wise metrics that the
Model Disagreement Mechanism (`model_disagreement/`, the MDM detector) uses to
compare the predictions of two co-deployed models:

| Metric | File | Kind | Value |
|---|---|---|---|
| `MSEDisagreement` | `mse.py` | error | scale-normalised RMSE, capped at 1 |
| `PearsonDisagreement` | `pearson.py` | correlation | (1 - Pearson r) / 2 |
| `SpearmanDisagreement` | `spearman.py` | correlation | (1 - Spearman rho) / 2 |
| `DTWDisagreement` | `dtw.py` | temporal | scale-normalised dynamic time warping |
| `LaggedCorrelationDisagreement` | `lagged_corr.py` | temporal | 1 - best absolute cross-correlation over lags |
| `ACFDivergence` | `acf.py` | temporal | distance between autocorrelation functions |

Every metric subclasses `DisagreementMetric` (`base.py`) and returns a value in
[0, 1] from `pair(y_i, y_j, scale)`. Because they are small plug-ins of MDM,
and not detectors, they share **one** `metadata.yaml` (the catalogue of the
metrics) and there is no `detector.py` in this folder, so the STAMM model
registry does not list them as detectors. To add a metric, subclass
`DisagreementMetric`, add it to `__init__.py` and describe it in
`metadata.yaml`; see `model_disagreement/usage.md` for how to pass metrics to
MDM.
