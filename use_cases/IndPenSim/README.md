# Use case: IndPenSim — industrial penicillin fermentation

This use case applies `drift_detectors_pack` to the
[IndPenSim](https://data.mendeley.com/datasets/pdnjz7zz5x/1) dataset, an
industrial-scale fed-batch fermentation simulator and dataset published by
Goldrick *et al.* (2015, 2019). It is the case study reported in the companion SoftwareX paper, an
Original Software Publication describing `drift_detectors_pack`.

The paper analyses the ten test batches (91–100: six fault batches 91, 94,
95, 97, 99, 100 and four near-in-control batches 92, 93, 96, 98) of the LSTM soft
sensor of Metcalfe *et al.* (2025) against the same training set
(batches 1–60), with one twist: every detector is run *independently* in
each of the four canonical microbial growth phases (lag, log/exponential,
stationary, death) because fed-batch fermentation is non-stationary.

## Layout

```
use_cases/IndPenSim/
├── README.md                       (this file)
├── data/
│   ├── download_indpensim.py       fetcher for the full Goldrick CSV (~21 MB)
│   ├── test/                       ten test batches 91–100 shipped in-tree
│   │   ├── batch_91.csv  ...  batch_100.csv
│   │   └── README.md               fault windows and in-control labels per batch
│   └── reference/                  destination of the reference set (batches 1–60)
├── experiments/
│   ├── run_experiment_1.py         drift detectors over inputs, per phase
│   ├── run_experiment_2.py         MDM across RF / CART / SVM / LSTM, per phase
│   ├── run_ablation.py             ablation of the MDM design choices (Table S2)
│   ├── registry_models.py          metadata-driven loader for the 4 registry models
│   ├── soft_sensors.py             legacy pure-NumPy learners (unused; kept for reference)
│   └── README.md
├── models/                        vendored STAMM registry soft sensors (Exp. 2)
│   ├── 0001_[python]_penicillin_RF.pkl
│   ├── 0005_[python]_penicillin_CART.pkl
│   ├── 0007_[python]_penicillin_SVM.pkl   (+ feature/target scalers)
│   ├── 0009_[Python]_penicillin_LSTM.keras (+ feature/target scalers)
│   └── configs/                    each model's registry metadata.yaml
├── figures/
│   ├── fig_class_diagram.png       overview of the class hierarchy (Fig. 1 of the paper)
│   ├── fig_fault_timelines.png     input trajectories and fault windows (Fig. 2)
│   ├── fig_stamm_integration.png   integration in STAMM (Fig. 3)
│   ├── make_class_diagram.py
│   └── make_fault_timelines.py
└── results/
    ├── expA_per_phase.json         per-variable PSI / KS per phase
    ├── expA_multivar_per_phase.json   MMD / PCA-CD / KDQ-Tree per phase
    ├── expB_per_phase.json         RF / CART / SVM / LSTM perf + MDM per phase
    ├── ablation_results.json       ablation of the MDM design choices (Table S2)
    ├── predictions_dump.json       per-batch, per-phase predictions of the four models
    └── README.md                   per-batch tables R1–R4 (Markdown)
```

## Reproducing the paper

1. **Fetch the dataset.** The test batches are in `data/test/`. The 60-batch
   reference set is too large to ship in-tree (~12 MB compressed); fetch it
   with:

   ```bash
   python use_cases/IndPenSim/data/download_indpensim.py
   ```

2. **Install dependencies.**

   ```bash
   pip install -e ".[benchmark]"
   ```

3. **Run the experiments.**

   ```bash
   python -m use_cases.IndPenSim.experiments.run_experiment_1
   python -m use_cases.IndPenSim.experiments.run_experiment_2
   python -m use_cases.IndPenSim.experiments.run_ablation --from-dump
   ```

   Results land in `use_cases/IndPenSim/results/`. The expected per-phase
   tables are reproduced in `results/README.md`.

4. **(Optional) regenerate the paper figures.**

   ```bash
   python use_cases/IndPenSim/figures/make_class_diagram.py
   python use_cases/IndPenSim/figures/make_fault_timelines.py
   ```

## Headline findings

* In the lag and log phases, per-variable PSI cleanly fingerprints the
  documented faults: PSI on the aerator reaches ≈2.39 on aeration-fault
  batches (94, 99, 100) and stays below 0.1 elsewhere; PSI on the sugar
  feed Fs reaches ≈3.44 on substrate-feed-fault batches (91, 95, 97) and
  stays below 0.01 elsewhere.
* The near-in-control batches 92, 93, 96 and 98 stay close to zero on both signals
  through lag and log, confirming the protocol does not generate false
  alarms.
* In the stationary and death phases the actuator signals no longer
  separate the fault batches (the substrate-feed PSI is high for every
  batch, a change of the feed profile common to all batches), while the
  downstream variables (DO2, off-gas CO2) show much larger shifts — PSI on
  off-gas CO2 reaches 24.2 on batch 91 in the stationary phase.
* Model Disagreement (MDM) across the structurally diverse panel RF, CART
  (interpretable) and SVM, LSTM (black-box) separates near-in-control from
  faulty batches in the log phase. Run `run_experiment_2.py` to regenerate
  the per-batch MDM values for this panel.

See `results/README.md` for the full per-batch tables.

## Citing

If you use this use case, please cite the companion SoftwareX paper:

```
Galindez, E., Aristizabal Morales, S., Suarez, C., Crowther, M.,
Metcalfe, B., Koehorst, J. J., Daboussi, F., Corrales, D. C.:
Drift_detectors_pack: an extensible and dependency-frugal toolkit for
drift monitoring of industrial soft sensors. SoftwareX (under review).
```

and the upstream IndPenSim dataset:

```
Goldrick, S., Stefan, A., Lovett, D., Montague, G., Lennox, B. (2015).
The development of an industrial-scale fed-batch fermentation simulation.
Journal of Biotechnology 193, 70-82.

Goldrick, S., Duran-Villalobos, C. A., Jankauskas, K., Lovett, D.,
Farid, S. S., Lennox, B. (2019). Modern day monitoring and control
challenges outlined on an industrial-scale benchmark fermentation
process. Computers & Chemical Engineering 130, 106471.
```
