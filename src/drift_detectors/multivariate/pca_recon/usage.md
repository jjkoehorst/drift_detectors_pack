# PCA Reconstruction-Error Drift
The **PCA Reconstruction-Error Drift** detector (Jackson & Mudholkar, 1979) is a *multivariate*, batch drift detector. It fits PCA on one half of the reference and compares the reconstruction-error distribution of the *held-out* reference half against the test set with a KS test. Inputs are 2-D arrays shaped `(n_samples, n_features)`: a *reference* set and a *test* set.

Using a held-out reference half removes the in-sample bias that would otherwise inflate false positives. The detector is especially sensitive to drift that falls **outside** the reference's principal subspace.

Like all detectors in the package, it supports three usage patterns:

* **Stateless** — pass both reference and test data to `calculate()` each time.
* **Stateful (offline)** — store the reference once, then pass each test batch.
* **Stateful (online)** — store the reference and accumulate test rows incrementally across calls.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `n_components` | `2` | number of principal components retained |
| `alpha` | `0.05` | KS significance level on the reconstruction errors |
| `seed` | `0` | RNG seed for the reference split |
| `online` | `False` | accumulate test rows across calls |

> **Note.** If the reference is too small to split (`len(ref) // 2 <= n_components`) or the test set has fewer than two rows, the detector returns `score=None`, `drift=False` and `details={"status": "not_ready"}`.

## Stateless Usage
```python
import numpy as np
from drift_detectors import PCAReconstruction

rng = np.random.default_rng(42)
reference = rng.normal(0.0, 1.0, size=(500, 4))
test = rng.normal(0.6, 1.0, size=(400, 4))

detector = PCAReconstruction()
result = detector.calculate(test_data=test, reference_data=reference)

print("Score          :", result.score)
print("Drift Detected :", result.drift)
print("Details        :", result.details)
```

## Stateful (Offline) Usage
```python
import numpy as np
from drift_detectors import PCAReconstruction

rng = np.random.default_rng(42)
reference = rng.normal(0.0, 1.0, size=(500, 4))
test = rng.normal(0.6, 1.0, size=(400, 4))

detector = PCAReconstruction(reference_data=reference)   # or detector.set_reference_data(reference)
result = detector.calculate(test_data=test)

print("Score          :", result.score)
print("Drift Detected :", result.drift)
```

## Stateful (Online) Usage
```python
import numpy as np
from drift_detectors import PCAReconstruction

rng = np.random.default_rng(42)
reference = rng.normal(0.0, 1.0, size=(500, 4))
stream = rng.normal(0.6, 1.0, size=(600, 4))

detector = PCAReconstruction(reference_data=reference, online=True)

# Test rows accumulate in the internal buffer across calls
for i in range(0, len(stream), 100):
    result = detector.calculate(test_data=stream[i:i + 100])
    print(f"Batch {i // 100 + 1}  score={result.score}  drift={result.drift}")
```

## Result

`calculate()` returns a `ScoreDriftResult` whose `details` include the KS statistic and `p_value`, plus `n_components`, `mode` and sizes. Use `result.score` for the raw statistic and `result.drift` for the boolean decision.
