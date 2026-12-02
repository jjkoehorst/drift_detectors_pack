import numpy as np

from drift_detectors.drift_detector import DriftDetector
from drift_detectors.utility._stats import rbf_kernel
from drift_detectors.utility.drift_detection_output import ScoreDriftResult


class MMD(DriftDetector):
    """Maximum Mean Discrepancy (MMD) Drift Detector.

    Compares distributions using kernel embedding of samples.

    By default the bandwidth follows the median-distance heuristic and the
    decision is a permutation test (Gretton et al., 2012): drift is flagged
    when the permutation p-value is below ``alpha``. Passing a numeric
    ``threshold`` restores the previous fixed rule ``score >= threshold``.
    """

    def __init__(self,
                 reference_data: np.ndarray | None = None,
                 gamma="median",
                 threshold: float | None = None,
                 online: bool = False,
                 alpha: float = 0.05,
                 n_permutations: int = 100,
                 seed: int = 0):
        """gamma may be a float or the string ``"median"`` for the
        median-distance heuristic (Gretton et al., 2012). The latter is
        strongly recommended for real-world data with mixed-scale features.
        """
        super().__init__(reference_data=reference_data, online=online)
        self.gamma = gamma
        self.threshold = threshold
        self.alpha = float(alpha)
        self.n_permutations = int(n_permutations)
        self.seed = int(seed)
        self._test_buffer: list = []

    @staticmethod
    def _median_heuristic_gamma(X: np.ndarray, Y: np.ndarray, max_samples: int = 500,
                                seed: int = 0) -> float:
        rng = np.random.default_rng(seed)
        XY = np.vstack([np.atleast_2d(X), np.atleast_2d(Y)])
        if len(XY) > max_samples:
            idx = rng.choice(len(XY), size=max_samples, replace=False)
            XY = XY[idx]
        diff = XY[:, None, :] - XY[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        iu = np.triu_indices_from(d2, k=1)
        med = float(np.median(d2[iu])) if iu[0].size else 1.0
        return 1.0 / (2.0 * max(med, 1e-12))

    def calculate(self,
                  test_data: np.ndarray,
                  reference_data: np.ndarray | None = None,
                  gamma=None,
                  threshold: float | None = None) -> ScoreDriftResult:
        ref = reference_data if reference_data is not None else self._reference_data
        if ref is None:
            raise ValueError("Reference data must be provided or set before calculation.")

        test_data = np.atleast_2d(test_data)
        if self.is_online():
            self._test_buffer.extend(test_data)
            test = np.array(self._test_buffer)
        else:
            test = test_data

        if len(ref) == 0 or len(test) == 0:
            return ScoreDriftResult(score=None, drift=False, details={"status": "not_ready"})

        gamma = gamma if gamma is not None else self.gamma
        threshold = threshold if threshold is not None else self.threshold

        if isinstance(gamma, str) and gamma == "median":
            gamma = self._median_heuristic_gamma(np.atleast_2d(ref), np.atleast_2d(test),
                                                 seed=self.seed)

        ref = np.atleast_2d(np.asarray(ref, dtype=float))
        test = np.atleast_2d(np.asarray(test, dtype=float))
        n, m = len(ref), len(test)
        Z = np.vstack([ref, test])
        K = rbf_kernel(Z, Z, gamma=gamma)
        w = np.concatenate([np.full(n, 1.0 / n), np.full(m, -1.0 / m)])
        # biased MMD^2 = mean(K_xx) + mean(K_yy) - 2 mean(K_xy) = w' K w
        score = float(w @ K @ w)

        p_value = None
        if threshold is None:
            rng = np.random.default_rng(self.seed)
            W = np.stack([rng.permutation(w) for _ in range(self.n_permutations)], axis=1)
            perm = np.einsum("ij,ij->j", W, K @ W)
            p_value = float((1 + np.sum(perm >= score)) / (self.n_permutations + 1))
            drift = p_value < self.alpha
        else:
            drift = score >= threshold

        return ScoreDriftResult(
            score=score,
            drift=bool(drift),
            details={
                "gamma": float(gamma),
                "threshold": threshold,
                "p_value": p_value,
                "alpha": self.alpha if threshold is None else None,
                "n_permutations": self.n_permutations if threshold is None else None,
                "reference_size": len(ref),
                "test_size": len(test),
                "mode": "online" if self.is_online() else "offline",
            },
        )


# Backward-compatible alias (pre-0.5 name)
MMDDetector = MMD
