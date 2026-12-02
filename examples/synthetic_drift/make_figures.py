"""Draw the figures and tables of the synthetic drift example.

Reads results/detection_rates.csv (written by synthetic_drift.py) and
writes, in figures/:
    fig_synthetic_heatmap.png      alarm rate, 30 detectors x 7 scenarios
    table_synthetic.tex            LaTeX table (alarm rate and median delay)
    table_synthetic.md             the same table in Markdown

Needs matplotlib (not a runtime dependency of the package):
    python -m examples.synthetic_drift.make_figures
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from examples.synthetic_drift.synthetic_drift import DETECTORS, SCENARIOS

HERE = Path(__file__).parent
RES = HERE / "results"
FIG = HERE / "figures"

SCENARIO_LABELS = {
    "no_drift": "No drift\n(control)",
    "sudden_mean": "Sudden\nmean shift",
    "gradual_mean": "Gradual\nmean shift",
    "variance": "Variance\nchange",
    "correlation": "Correlation\nchange",
    "concept": "Concept drift\nP(y|x)",
    "model_divergence": "Model\ndivergence",
}
# sequential blue ramp (light -> dark), reference palette steps 100..700
BLUES = ["#f7fbff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
         "#2370cd", "#1757ac", "#0e3d7e"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"


def load_rates():
    with open(RES / "detection_rates.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rate = {(r["scenario"], r["detector"]): float(r["alarm_rate"]) for r in rows}
    delay = {(r["scenario"], r["detector"]): r["median_delay"] for r in rows}
    n = int(rows[0]["n_seeds"])
    return rate, delay, n


def heatmap(rate, n):
    labels = [d[0] for d in DETECTORS]
    families = [d[2] for d in DETECTORS]
    M = np.array([[rate[(s, d)] for s in SCENARIOS] for d in labels])

    fig, ax = plt.subplots(figsize=(8.2, 10.2), dpi=300)
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    # 2px-like surface gaps between cells
    ax.set_xticks(np.arange(-.5, len(SCENARIOS)), minor=True)
    ax.set_yticks(np.arange(-.5, len(labels)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="minor", length=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.2f}".rstrip("0").rstrip(".") if v not in (0, 1) else f"{v:.0f}",
                    ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.55 else TEXT)
    ax.set_xticks(range(len(SCENARIOS)))
    ax.set_xticklabels([SCENARIO_LABELS[s] for s in SCENARIOS], fontsize=8, color=TEXT)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([lab.replace("Cramer", "Cram\u00e9r") for lab in labels], fontsize=8, color=TEXT)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    # family separators and labels
    bounds = [i for i in range(1, len(families)) if families[i] != families[i - 1]]
    for b in bounds:
        ax.axhline(b - 0.5, color=TEXT, linewidth=1.0)
    starts = [0] + bounds
    ends = bounds + [len(families)]
    for s0, e0 in zip(starts, ends, strict=True):
        ax.text(len(SCENARIOS) - 0.35, (s0 + e0 - 1) / 2, families[s0].replace(" / ", "\n"),
                ha="left", va="center", fontsize=7.5, color=TEXT_2)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.025, pad=0.02, aspect=40)
    cb.set_label(f"Alarm rate on the test window ({n} random seeds, default settings)",
                 fontsize=8, color=TEXT)
    cb.ax.tick_params(labelsize=7, colors=TEXT_2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_synthetic_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def tables(rate, delay, n):
    short = ["No drift", "Sudden", "Gradual", "Variance", "Correl.", "Concept", "Diverg."]
    md = ["| Detector | " + " | ".join(short) + " | Median delay |",
          "|---|" + "---|" * len(short) + "---|"]
    tex = [r"\begin{tabular}{@{}l" + "c" * len(short) + "c@{}}", r"\toprule",
           "Detector & " + " & ".join(short) + r" & Delay \\", r"\midrule"]
    prev_family = None
    for label, _cls, family, kind in DETECTORS:
        vals = [f"{rate[(s, label)]:.2f}" for s in SCENARIOS]
        # delay: sudden mean shift for signal streams, concept drift for error streams;
        # reported only when the detector fires in at least half of the seeds
        ref_sc = {"signal_stream": "sudden_mean", "error_stream": "concept"}.get(kind)
        d = delay[(ref_sc, label)] if ref_sc else ""
        ok = ref_sc is not None and d != "" and rate[(ref_sc, label)] >= 0.5
        dtxt = f"{float(d):.0f}" if ok else "--"
        md.append(f"| {label} | " + " | ".join(vals) + f" | {dtxt} |")
        if prev_family is not None and family != prev_family:
            tex.append(r"\midrule")
        prev_family = family
        name = {"Cramer-von Mises": r"Cram\'er--von Mises", "Jensen-Shannon": "Jensen--Shannon",
                "Page-Hinkley": "Page--Hinkley"}.get(label, label)
        tex.append(f"{name} & " + " & ".join(vals) + f" & {dtxt}" + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (FIG / "table_synthetic.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (FIG / "table_synthetic.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def main():
    FIG.mkdir(exist_ok=True)
    rate, delay, n = load_rates()
    heatmap(rate, n)
    tables(rate, delay, n)


if __name__ == "__main__":
    main()
