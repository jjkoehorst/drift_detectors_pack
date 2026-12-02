"""Synthetic drift example for drift_detectors_pack.

This example shows that the package is process-agnostic: it runs the thirty
detectors of the catalogue, with their DEFAULT settings, on seven synthetic
scenarios where the true type of drift is known by construction.

The data are generated with NumPy only. Each scenario has a reference window
and a test window of 1000 samples of five input variables x0..x4, a target
y = x . beta + noise, and four co-deployed models whose coefficients differ
slightly from beta (as four soft sensors trained on the same data would).

Scenarios (the change happens in the test window only)
------------------------------------------------------
no_drift          nothing changes (measures the false-alarm rate)
sudden_mean       mean of x0 jumps by +0.5 standard deviations
gradual_mean      mean of x0 grows linearly from 0 to +1.0 standard deviations
variance          standard deviation of x0 grows from 1.0 to 1.5 (same mean)
correlation       correlation between x0 and x1 goes from 0 to 0.8; each
                  variable alone keeps the same N(0, 1) distribution
concept           P(y | x) changes (beta_0 goes from 1.0 to 1.5); the inputs
                  do NOT change
model_divergence  one of the four co-deployed models starts to give biased
                  predictions; inputs and target do not change

Each detector receives the kind of data declared by ``input_kind`` in its
metadata.yaml (read at run time by ``input_kind_of``):
  * signal      -> x0 (univariate detectors) or x0..x4 (multivariate detectors);
                   streaming detectors receive the stream reference + test.
  * error       -> binary error stream of the ensemble, 1 when |y - y_hat| > 1.
  * predictions -> the four model predictions on the test window (MDM).

The data of seed 0 of every scenario are stored in ``data/`` (one CSV per
scenario). All the data are reproducible from the seeds; to write them:
    python -m examples.synthetic_drift.synthetic_drift --seeds 100 --export-data data_all/

Outputs (in ``results/``)
-------------------------
detection_rates.csv  one row per (scenario, detector): alarm rate on the test
                     window over all seeds, and median detection delay for
                     the streaming detectors.

Run from the repository root (only NumPy and PyYAML are needed):
    python -m examples.synthetic_drift.synthetic_drift --seeds 100
then draw the figures (needs matplotlib):
    python -m examples.synthetic_drift.make_figures
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

import drift_detectors as dd

N_REF = 1000
N_TEST = 1000
DIM = 5
BETA = np.array([1.0, 0.8, 0.6, 0.4, 0.2])
NOISE_SD = 0.5
ERROR_TOL = 1.0  # |y - y_hat| > ERROR_TOL counts as an error (about 5 % in control)
N_MODELS = 4
MODEL_SPREAD = 0.05  # sd of the coefficient differences between the four models
CHUNK = 25  # streaming detectors are fed the test window in chunks of this size

SCENARIOS = ["no_drift", "sudden_mean", "gradual_mean", "variance",
             "correlation", "concept", "model_divergence"]

# (label, class, family) -- the thirty detectors of the catalogue; the kind of
# input each one receives is read from its metadata.yaml (see input_kind_of)
_DETECTORS = [
    ("PSI", dd.PSI, "univariate / distributional"),
    ("KS", dd.KS, "univariate / distributional"),
    ("Jensen-Shannon", dd.JensenShannon, "univariate / distributional"),
    ("Hellinger", dd.HellingerDistance, "univariate / distributional"),
    ("Total variation", dd.TotalVariation, "univariate / distributional"),
    ("Chi-square", dd.ChiSquare, "univariate / distributional"),
    ("Bhattacharyya", dd.Bhattacharyya, "univariate / distributional"),
    ("Wasserstein-1", dd.Wasserstein, "univariate / distributional"),
    ("Cramer-von Mises", dd.CramerVonMises, "univariate / distributional"),
    ("ADWIN", dd.ADWIN, "univariate / sequential"),
    ("Page-Hinkley", dd.PageHinkley, "univariate / sequential"),
    ("HDDM-A", dd.HDDM_A, "univariate / sequential"),
    ("CUSUM", dd.CUSUM, "univariate / sequential"),
    ("ECDD", dd.ECDD, "univariate / sequential"),
    ("KSWIN", dd.KSWIN, "univariate / sequential"),
    ("DDM", dd.DDM, "univariate / sequential"),
    ("EDDM", dd.EDDM, "univariate / sequential"),
    ("RDDM", dd.RDDM, "univariate / sequential"),
    ("STEPD", dd.STEPD, "univariate / sequential"),
    ("MMD", dd.MMD, "multivariate"),
    ("MMD (linear-time)", dd.MMDLinear, "multivariate"),
    ("PCA-CD", dd.PCA_CD, "multivariate"),
    ("PCA reconstruction", dd.PCAReconstruction, "multivariate"),
    ("KDQ-Tree", dd.KDQTree, "multivariate"),
    ("Energy distance", dd.EnergyDistance, "multivariate"),
    ("C2ST", dd.C2ST, "multivariate"),
    ("HDDDM", dd.HDDDM, "multivariate"),
    ("Multivariate KS", dd.MultivariateKS, "multivariate"),
    ("NN two-sample", dd.NNTwoSample, "multivariate"),
    ("MDM", dd.ModelDisagreementMetric, "model-based"),
]


def input_kind_of(cls) -> str:
    """Decide what to feed a detector from its machine-readable metadata."""
    meta = cls().metadata
    kind, mode, family = meta.get("input_kind"), meta.get("mode"), meta.get("type")
    if kind == "predictions":
        return "predictions"
    if kind == "error":
        return "error_stream"
    if family == "multivariate":
        return "signal_mv"
    return "signal_stream" if mode == "streaming" else "signal"


DETECTORS = [(label, cls, family, input_kind_of(cls)) for label, cls, family in _DETECTORS]


# --------------------------------------------------------------------- data
def make_case(scenario: str, seed: int) -> dict:
    """Generate one reference/test pair for ``scenario``."""
    rng = np.random.default_rng(seed)
    x_ref = rng.standard_normal((N_REF, DIM))
    x_test = rng.standard_normal((N_TEST, DIM))
    beta_test = BETA.copy()

    if scenario == "sudden_mean":
        x_test[:, 0] += 0.5
    elif scenario == "gradual_mean":
        x_test[:, 0] += np.linspace(0.0, 1.0, N_TEST)
    elif scenario == "variance":
        x_test[:, 0] *= 1.5
    elif scenario == "correlation":
        rho = 0.8
        x_test[:, 1] = rho * x_test[:, 0] + np.sqrt(1 - rho ** 2) * x_test[:, 1]
    elif scenario == "concept":
        beta_test[0] = 1.5

    y_ref = x_ref @ BETA + NOISE_SD * rng.standard_normal(N_REF)
    y_test = x_test @ beta_test + NOISE_SD * rng.standard_normal(N_TEST)

    # four co-deployed models: same structure, slightly different coefficients
    betas = BETA + MODEL_SPREAD * rng.standard_normal((N_MODELS, DIM))
    pred_ref = x_ref @ betas.T
    pred_test = x_test @ betas.T
    if scenario == "model_divergence":
        pred_test[:, -1] += 0.5 * y_ref.std()

    ens_ref = pred_ref.mean(axis=1)
    ens_test = pred_test.mean(axis=1)
    err_ref = (np.abs(y_ref - ens_ref) > ERROR_TOL).astype(float)
    err_test = (np.abs(y_test - ens_test) > ERROR_TOL).astype(float)

    return {"x_ref": x_ref, "x_test": x_test,
            "y_ref": y_ref, "y_test": y_test,
            "err_ref": err_ref, "err_test": err_test,
            "pred_ref": pred_ref, "pred_full_test": pred_test,
            "pred_test": [pred_test[:, k] for k in range(N_MODELS)]}


def export_data(out_dir: Path, seeds) -> None:
    """Write the generated data, one CSV per (scenario, seed).

    Columns: window (reference/test), t (sample index), x0..x4, y, pred_1..pred_4
    (the four co-deployed models) and error (1 when |y - mean prediction| > 1).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    header = (["window", "t"] + [f"x{j}" for j in range(DIM)] + ["y"]
              + [f"pred_{k + 1}" for k in range(N_MODELS)] + ["error"])
    for scenario in SCENARIOS:
        for seed in seeds:
            c = make_case(scenario, seed)
            with open(out_dir / f"{scenario}_seed{seed:03d}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(header)
                for win, x, y, pr, er in (("reference", c["x_ref"], c["y_ref"], c["pred_ref"], c["err_ref"]),
                                          ("test", c["x_test"], c["y_test"], c["pred_full_test"], c["err_test"])):
                    for i in range(len(y)):
                        w.writerow([win, i] + [f"{v:.6f}" for v in x[i]] + [f"{y[i]:.6f}"]
                                   + [f"{v:.6f}" for v in pr[i]] + [int(er[i])])


# ----------------------------------------------------------------- running
def run_stream(cls, ref_stream: np.ndarray, test_stream: np.ndarray):
    """Feed the reference part, then the test part in chunks.

    Returns (alarm_in_test, delay) where delay is the number of test samples
    seen before the first alarm (None when there is no alarm).
    """
    det = cls(online=True)
    det.calculate(ref_stream)  # warm-up on the in-control part
    for start in range(0, test_stream.size, CHUNK):
        res = det.calculate(test_stream[start:start + CHUNK])
        if res.drift:
            return True, start + int(res.last_index)
    return False, None


def run_detector(label, cls, kind, case):
    if kind == "signal":
        res = cls().calculate(case["x_test"][:, 0], case["x_ref"][:, 0])
        return bool(res.drift), None
    if kind == "signal_mv":
        res = cls().calculate(case["x_test"], case["x_ref"])
        return bool(res.drift), None
    if kind == "signal_stream":
        return run_stream(cls, case["x_ref"][:, 0], case["x_test"][:, 0])
    if kind == "error_stream":
        return run_stream(cls, case["err_ref"], case["err_test"])
    if kind == "predictions":
        res = cls().calculate(predictions=case["pred_test"])
        return bool(res.drift), None
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    ap.add_argument("--export-data", type=Path, default=None,
                    help="write the generated data (one CSV per scenario and seed) "
                         "to this folder, for --seeds seeds, and exit")
    args = ap.parse_args()
    if args.export_data is not None:
        export_data(args.export_data, range(args.seeds))
        return
    args.out.mkdir(parents=True, exist_ok=True)

    # ---- detection rates per scenario and detector
    rows = []
    t0 = time.time()
    for scenario in SCENARIOS:
        hits = {d[0]: 0 for d in DETECTORS}
        delays = {d[0]: [] for d in DETECTORS}
        for seed in range(args.seeds):
            case = make_case(scenario, seed)
            for label, cls, _family, kind in DETECTORS:
                alarm, delay = run_detector(label, cls, kind, case)
                hits[label] += alarm
                if delay is not None:
                    delays[label].append(delay)
        for label, _cls, family, kind in DETECTORS:
            rows.append({
                "scenario": scenario, "detector": label, "family": family,
                "input": kind, "alarm_rate": hits[label] / args.seeds,
                "median_delay": (float(np.median(delays[label]))
                                 if delays[label] else ""),
                "n_seeds": args.seeds,
            })
        print(f"{scenario:17s} done ({time.time() - t0:6.1f} s)", flush=True)

    with open(args.out / "detection_rates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
