"""Ablation study of the Model Disagreement Mechanism (MDM): Table S2 of the paper.

Runs the same four-model panel and per-phase segmentation as
``run_experiment_2.py`` (no retraining) and recomputes MDM under controlled
variations, so that the effect of each design choice is measured:

    (i)   panel composition: full panel vs one model family only
    (ii)  number of models: full panel vs leave-one-out (3 models)
    (iii) metric kind: error vs correlation vs temporal
    (iv)  scale normalisation: with vs without the std scaling
    (v)   aggregation over pairs: mean vs max
    (vi)  phase-specific vs whole-batch computation

For every configuration it reports, per growth phase, the ROC AUC separating
the six fault batches (91, 94, 95, 97, 99, 100) from the four near-in-control
batches (92, 93, 96, 98), and, in the log phase, the Pearson correlation
between the MDM score and the real ensemble error (mean RMSE against the
offline ground truth).

OUTPUTS (in ../results/):
    ablation_results.json    all configurations with their AUC and correlation
    predictions_dump.json    per-batch, per-phase predictions and ground truth

RUN (from the repository root):
    # from the stored predictions (no model and no TensorFlow needed)
    python -m use_cases.IndPenSim.experiments.run_ablation --from-dump

    # or regenerate the predictions from the four models first
    pip install "scikit-learn>=1.5" "tensorflow>=2.18" pyyaml pandas
    python -m use_cases.IndPenSim.experiments.run_ablation

To dry-run the model path on the three scikit-learn models only (no
TensorFlow), set ABLATION_PANEL=RF,CART,SVM.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASE = HERE.parent
REPO = CASE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from drift_detectors import ModelDisagreementMetric  # noqa: E402
from drift_detectors.model_based.disagreement_metrics import (  # noqa: E402
    ACFDivergence,
    DTWDisagreement,
    LaggedCorrelationDisagreement,
    MSEDisagreement,
    PearsonDisagreement,
    SpearmanDisagreement,
)

TEST_DIR = CASE / "data" / "test"
RESULTS = CASE / "results"
TIME_COL = "time"
TARGET_COL = "penicillin_concentration"

PHASES = {"lag": (0, 30), "log": (30, 120), "stationary": (120, 200), "death": (200, 300)}
TEST_BATCHES = [91, 92, 93, 94, 95, 96, 97, 98, 99, 100]
FAULT = {91, 94, 95, 97, 99, 100}        # label 1 = fault
FULL_PANEL = ["RF", "CART", "SVM", "LSTM"]


# --------------------------------------------------------------------------- io
def generate_predictions(active: list[str]) -> dict:
    """Predict every test batch with the panel (needs pandas and the models)."""
    import pandas as pd

    from use_cases.IndPenSim.experiments.registry_models import FEATURES, load_model

    def load_batch(batch: int):
        df = pd.read_csv(TEST_DIR / f"batch_{batch}.csv")
        keep = [TIME_COL, TARGET_COL, *FEATURES]
        return df[keep].apply(pd.to_numeric, errors="coerce")

    def slice_window(df, t0: float, t1: float):
        sub = df[(df[TIME_COL] >= t0) & (df[TIME_COL] < t1)].dropna(how="any")
        if len(sub) < 30:
            return None, None
        return sub[FEATURES].to_numpy(float), sub[TARGET_COL].to_numpy(float)

    models = {lab: load_model(lab) for lab in active}
    data: dict = {}
    for b in TEST_BATCHES:
        df = load_batch(b)
        node: dict = {}
        windows = dict(PHASES, whole=(0, 300))
        for ph, (t0, t1) in windows.items():
            X, y = slice_window(df, t0, t1)
            if X is None:
                continue
            node[ph] = {"y": y.tolist(),
                        "preds": {lab: np.ravel(models[lab].predict(X)).tolist() for lab in active}}
        data[str(b)] = node
        print(f"  predicted batch {b}")
    return data


# --------------------------------------------------------- disagreement helpers
def err_disagreement(preds: list[np.ndarray], normalize: bool = True, agg: str = "mean") -> float:
    """Error-kind (RMSE) pairwise disagreement with explicit control of the
    scale normalisation (axis iv) and the pair aggregation (axis v)."""
    P = np.vstack(preds)
    s = float(np.std(P)) if normalize else 1.0
    if not np.isfinite(s) or s <= 1e-12:
        s = 1.0
    vals = []
    for i, j in combinations(range(len(preds)), 2):
        rmse = float(np.sqrt(np.mean((P[i] - P[j]) ** 2)))
        vals.append(min(rmse / s, 1.0) if normalize else rmse)
    return float(np.mean(vals) if agg == "mean" else np.max(vals))


def mdm_by_kind(preds: list[np.ndarray]) -> dict:
    """Run MDM once with all six metrics and return the per-kind aggregate."""
    metrics = [MSEDisagreement(), PearsonDisagreement(), SpearmanDisagreement(),
               DTWDisagreement(), LaggedCorrelationDisagreement(), ACFDivergence()]
    try:
        res = ModelDisagreementMetric(metrics=metrics).calculate(predictions=preds)
        return dict(res.details["score_by_kind"])
    except Exception as e:  # temporal metrics can fail on degenerate windows
        return {"error": err_disagreement(preds), "_warn": str(e)}


def auc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, lab in zip(scores, labels, strict=True) if lab == 1]
    neg = [s for s, lab in zip(scores, labels, strict=True) if lab == 0]
    if not pos or not neg:
        return float("nan")
    c = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return c / (len(pos) * len(neg))


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return cov / (sx * sy) if sx > 0 and sy > 0 else float("nan")


def rmse(y, yh):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yh)) ** 2)))


# --------------------------------------------------------------------- pipeline
def main():
    ap = argparse.ArgumentParser(description="MDM ablation study (Table S2).")
    ap.add_argument("--from-dump", action="store_true",
                    help="use results/predictions_dump.json instead of running the models")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    dump = RESULTS / "predictions_dump.json"
    if args.from_dump:
        data = json.loads(dump.read_text(encoding="utf-8"))
        active = list(next(iter(data["91"].values()))["preds"].keys())
    else:
        active = [m.strip() for m in
                  os.environ.get("ABLATION_PANEL", ",".join(FULL_PANEL)).split(",")]
        data = generate_predictions(active)
        dump.write_text(json.dumps(data), encoding="utf-8")
    print(f"active panel: {active}")

    def preds_at(b, ph, panel):
        node = data[str(b)].get(ph)
        if node is None:
            return None
        return [np.asarray(node["preds"][lab], float) for lab in panel]

    def auc_over_phase(ph, score_fn, panel):
        scores, labels = [], []
        for b in TEST_BATCHES:
            pr = preds_at(b, ph, panel)
            if pr is None or len(pr) < 2:
                continue
            scores.append(score_fn(pr))
            labels.append(1 if b in FAULT else 0)
        return auc(scores, labels)

    def corr_log_error(score_fn, panel):
        s_list, e_list = [], []
        for b in TEST_BATCHES:
            node = data[str(b)].get("log")
            pr = preds_at(b, "log", panel)
            if node is None or pr is None or len(pr) < 2:
                continue
            y = node["y"]
            s_list.append(score_fn(pr))
            e_list.append(float(np.mean([rmse(y, node["preds"][lab]) for lab in panel])))
        return pearson(s_list, e_list)

    results: dict = {"active_panel": active, "configs": []}

    def record(axis, name, desc, score_fn, panel, phases=("lag", "log", "stationary", "death")):
        entry = {"axis": axis, "name": name, "description": desc, "panel": panel,
                 "auc_by_phase": {}, "corr_log_MDM_vs_RMSE": corr_log_error(score_fn, panel)}
        for ph in phases:
            a = auc_over_phase(ph, score_fn, panel)
            entry["auc_by_phase"][ph] = round(a, 3) if a == a else None
        results["configs"].append(entry)
        r = entry["corr_log_MDM_vs_RMSE"]
        print(f"  [{axis}] {name:22s} AUC={entry['auc_by_phase']}  r(log)={r:+.3f}")

    def err(pr):
        return err_disagreement(pr, normalize=True, agg="mean")

    print("\n== panel composition and size (error kind, normalised, mean) ==")
    panels = {"full": list(active)}
    if {"RF", "CART"}.issubset(active):
        panels["interpretable_only"] = ["RF", "CART"]
    if {"SVM", "LSTM"}.issubset(active):
        panels["blackbox_only"] = ["SVM", "LSTM"]
    for lab in active:                      # leave-one-out (n-1 models)
        sub = [m for m in active if m != lab]
        if len(sub) >= 2:
            panels[f"drop_{lab}"] = sub
    for name, panel in panels.items():
        record("panel", name, f"panel={panel}", err, panel)

    print("\n== metric kind (full panel) ==")
    for kind in ("error", "correlation", "temporal"):
        record("metric_kind", f"kind_{kind}", f"headline = {kind}-kind aggregate",
               lambda pr, k=kind: mdm_by_kind(pr).get(k, float("nan")), list(active))

    print("\n== scale normalisation (error kind, full panel) ==")
    record("scale", "scale_normalised", "RMSE/std, capped at 1 (default)",
           lambda pr: err_disagreement(pr, normalize=True, agg="mean"), list(active))
    record("scale", "scale_raw", "raw RMSE, no normalisation",
           lambda pr: err_disagreement(pr, normalize=False, agg="mean"), list(active))

    print("\n== pair aggregation (error kind, normalised, full panel) ==")
    record("aggregation", "agg_mean", "mean over pairs (default)",
           lambda pr: err_disagreement(pr, normalize=True, agg="mean"), list(active))
    record("aggregation", "agg_max", "max over pairs",
           lambda pr: err_disagreement(pr, normalize=True, agg="max"), list(active))

    print("\n== phase-specific vs whole batch (error kind, full panel) ==")
    whole_scores, whole_labels = [], []
    for b in TEST_BATCHES:
        node = data[str(b)].get("whole")
        if node is None:
            continue
        pr = [np.asarray(node["preds"][lab], float) for lab in active]
        whole_scores.append(err(pr))
        whole_labels.append(1 if b in FAULT else 0)
    results["whole_batch_auc"] = round(auc(whole_scores, whole_labels), 3)
    results["log_phase_auc_full"] = next(
        (c["auc_by_phase"]["log"] for c in results["configs"]
         if c["axis"] == "panel" and c["name"] == "full"), None)
    print(f"  whole-batch AUC = {results['whole_batch_auc']}  "
          f"vs per-phase (log) AUC = {results['log_phase_auc_full']}")

    out = RESULTS / "ablation_results.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
