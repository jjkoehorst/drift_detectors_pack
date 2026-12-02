# Synthetic drift example

This example shows that `drift_detectors_pack` is **process-agnostic**. It runs
the thirty detectors of the catalogue, with their **default settings**, on seven
synthetic scenarios in which the true type of drift is known by construction.
It is a demonstration of how each family of detectors behaves, **not a
benchmark**: the default thresholds were not tuned for these data.

## Data

Each scenario has a reference window and a test window of 1000 samples of five
input variables `x0..x4` (standard normal), a target `y = x . beta + noise`, and
four co-deployed models whose coefficients differ slightly from `beta`, as four
soft sensors trained on the same data would. The change happens in the test
window only.

| Scenario | What changes | Expected to be seen by |
|---|---|---|
| `no_drift` | nothing (control) | nobody: measures the false-alarm rate |
| `sudden_mean` | mean of `x0` jumps by +0.5 sd | input detectors |
| `gradual_mean` | mean of `x0` grows from 0 to +1.0 sd | input detectors |
| `variance` | sd of `x0` goes from 1.0 to 1.5, same mean | input detectors sensitive to shape |
| `correlation` | correlation of `x0` and `x1` goes from 0 to 0.8; each variable alone is unchanged | multivariate detectors only |
| `concept` | `P(y given x)` changes; the inputs do not change | error-based detectors only |
| `model_divergence` | one of the four models starts to give biased predictions | MDM |

Each detector receives the kind of data declared by `input_kind` in its
`metadata.yaml`: the signal `x0` (univariate detectors) or `x0..x4`
(multivariate detectors), the binary error stream of the model ensemble
(DDM, EDDM, RDDM, STEPD), or the four model predictions (MDM). Streaming
detectors are first fed the reference window and then the test window, so the
alarm rate and the detection delay refer to the test window only.

## Data

The data of the first random seed of every scenario are in `data/`, one CSV
per scenario (`<scenario>_seed000.csv`, 2000 rows: 1000 reference and 1000
test samples). Columns: `window` (reference or test), `t` (sample index),
`x0`..`x4` (inputs), `y` (target), `pred_1`..`pred_4` (the four co-deployed
models) and `error` (1 when the absolute error of the mean prediction is
larger than 1). All the data used for the results (100 seeds) are
reproducible from the seeds and can be written with:

```bash
python -m examples.synthetic_drift.synthetic_drift --seeds 100 --export-data data_all/
```

(about 150 MB, so they are not stored in the repository).

## Run

From the repository root (only NumPy and PyYAML are needed):

```bash
pip install -e .
python -m examples.synthetic_drift.synthetic_drift --seeds 100   # about 11 min
pip install matplotlib
python -m examples.synthetic_drift.make_figures
```

`--seeds 10` gives a quick preview in about one minute.

## Outputs

| File | Content |
|---|---|
| `results/detection_rates.csv` | alarm rate on the test window over all seeds, for every (scenario, detector) pair, and median detection delay (samples after the change) for the streaming detectors |
| `figures/fig_synthetic_heatmap.png` | alarm rate, 30 detectors x 7 scenarios |
| `figures/table_synthetic.tex`, `.md` | the same numbers as a table |

The precomputed results (100 seeds) are included, so the figures can be drawn
without running the experiment.

![Alarm rate per detector and scenario](figures/fig_synthetic_heatmap.png)

## What the alarm rate means

For every scenario the experiment is repeated with 100 different random seeds,
so each repetition draws new reference and test windows. For one detector and
one scenario, the **alarm rate** is the fraction of these repetitions in which
the detector raised at least one drift alarm on the test window:

    alarm rate = (number of seeds with an alarm on the test window) / 100

* In the `no_drift` scenario nothing changes, so every alarm is false: the
  alarm rate is the **false-alarm rate**. A value close to 0 is good (the
  statistical tests are designed for about 0.05).
* In the other scenarios the alarm rate is the **detection rate** for that type
  of drift. A value close to 1 means that the detector sees this type of change
  almost every time; a value close to the false-alarm rate means that it does
  not see it.

With 100 seeds an alarm rate is known within about +/- 0.10 (95 % interval),
so only differences larger than that should be read as real. For the
streaming detectors, the table also gives the median number of samples
between the change and the first alarm.

## How to read the results

* **Each family sees a different kind of drift.** Input detectors react to
  changes in `P(x)`, only the multivariate ones see a change of correlation
  that leaves every variable unchanged, only the error-based detectors see a
  pure concept drift, and only MDM sees one model diverging from the others.
  This is why the paper recommends combining families rather than relying on
  a single detector.
* **Default settings matter.** A few detectors stay conservative or raise
  false alarms with their default settings (for example KSWIN and HDDDM
  rarely fire, while Page-Hinkley, CUSUM and EDDM raise false alarms in the
  control scenario). Thresholds should be calibrated on in-control data of the
  process being monitored.

## Use it as a template

To test the package on your own process, replace `make_case()` in
`synthetic_drift.py` with a loader that returns your reference and test
windows (and, if available, the error stream and the predictions of your
co-deployed models). Everything else stays the same.
