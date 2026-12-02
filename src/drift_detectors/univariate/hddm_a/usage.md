# HDDM-A — usage

```python
import numpy as np
from drift_detectors import HDDM_A

# HDDM-A uses Hoeffding's bound, which assumes values in [0, 1]:
# feed it an error stream (1 = error, 0 = correct) or values rescaled to [0, 1].
rng = np.random.default_rng(0)
stream = np.concatenate([
    (rng.random(800) < 0.05).astype(float),   # 5 % error rate
    (rng.random(800) < 0.30).astype(float),   # error rate jumps to 30 %
])

detector = HDDM_A(drift_confidence=0.001, warning_confidence=0.005)
result = detector.calculate(stream)
print(result.drift, result.last_index, result.details)
```

In streaming mode, set `online=True` and call once per observation:

```python
det = HDDM_A(online=True)
for x in stream:
    res = det.calculate([x])
    if res.drift:
        print("drift!", res.last_index)
        break
```
