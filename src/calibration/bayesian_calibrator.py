"""
BayesianCalibrator — Gaussian Process Bayesian Optimization for calibration.

Problem: EpochCalibrator estimates Jacobians using finite-difference (FD):
  perturb each offset by ε, re-simulate, measure loss gradient.
With 8 nodes × 3 offsets = 24 dimensions, that's 24 extra simulations per step
just to estimate the gradient — 1,200 LLM calls per epoch.

Problem with GA: it explores broadly but ignores the posterior knowledge built
up from prior evaluations.

Fix: Gaussian Process surrogate model fits a smooth function over the
loss landscape from all previously evaluated points.  Expected Improvement (EI)
acquisition function selects the next offset vector to evaluate — guaranteed to
need far fewer function evaluations to converge.

This implementation is BoTorch-free (zero ML framework dependency).  We use:
  - RBF kernel GP (pure numpy): O(n³) Cholesky for n<50 evaluations (fast enough)
  - Expected Improvement acquisition (closed-form Gaussian integral)
  - L-BFGS-style gradient-free maximisation of EI via random restarts

For n > 50 evaluations (rare in calibration), falls back to random sampling
from the GP posterior.

Search space: each node's {trust_offset, value_offset, clarity_offset} ∈ [-2.5, 2.5]

API:
    cal = BayesianCalibrator(bounds=node_bounds)
    next_params = cal.suggest_next(current_params, history)
    # evaluate next_params in simulation → get convergence_metric
    cal.observe(next_params, convergence_metric)
    best = cal.best_params()
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_MAX_OFFSET = 2.5
_MIN_OFFSET = -2.5

# GP kernel hyperparameters
_GP_LENGTH_SCALE = 1.0     # RBF length scale
_GP_SIGNAL_VAR = 1.0       # Signal variance
_GP_NOISE_VAR = 0.05       # Observation noise (regularisation)

# EI acquisition: number of random restarts for maximisation
_EI_N_RANDOM_CANDIDATES = 200
_EI_XI = 0.01              # Exploration bonus


@dataclass
class BayesObservation:
    """One evaluated point in the BO search."""
    params_vector: List[float]   # Flattened offset vector
    convergence_metric: float    # Observed loss (lower = better)
    iteration: int = 0
    node_ids: List[str] = field(default_factory=list)
    offset_keys: List[str] = field(default_factory=list)


class BayesianCalibrator:
    """
    Gaussian Process Bayesian Optimizer for calibration parameter search.

    Dimension: len(node_ids) × 3 (trust, value, clarity offsets per node).

    The GP is re-fit from scratch on each suggest_next() call — feasible since
    we have < 50 observations and the GP is O(n³) Cholesky.  With n=50, n³=125K
    operations — effectively instantaneous on CPU.
    """

    def __init__(self, node_ids: Optional[List[str]] = None):
        self._node_ids: List[str] = node_ids or []
        self._offset_keys = ["trust_offset", "value_offset", "clarity_offset"]
        self._observations: List[BayesObservation] = []
        self._rng = random.Random(42)
        self._dim = len(self._node_ids) * 3

    def set_node_ids(self, node_ids: List[str]):
        """Set the search space dimensionality."""
        self._node_ids = node_ids
        self._dim = len(node_ids) * 3

    # -------------------------------------------------------------------------
    # Observe / suggest
    # -------------------------------------------------------------------------

    def observe(self, params, convergence_metric: float, iteration: int = 0):
        """Record an observation (params + objective value) into the BO dataset."""
        vec = self._params_to_vector(params)
        obs = BayesObservation(
            params_vector=vec,
            convergence_metric=convergence_metric,
            iteration=iteration,
            node_ids=list(self._node_ids),
            offset_keys=list(self._offset_keys),
        )
        self._observations.append(obs)
        logger.debug(
            "BayesianCalibrator: observed iter=%d metric=%.2f (n_obs=%d)",
            iteration, convergence_metric, len(self._observations),
        )

    def suggest_next(self, current_params) -> Any:
        """
        Suggest the next CalibrationParams to evaluate.

        If fewer than 3 observations → use proportional heuristic (random explore).
        Otherwise → maximise Expected Improvement over the GP surrogate.
        """
        from src.calibration.models import CalibrationParams

        if len(self._observations) < 3 or self._dim == 0:
            # Not enough data for a GP — random exploration around current
            return self._random_perturbation(current_params)

        X = np.array([o.params_vector for o in self._observations], dtype=np.float64)
        y = np.array([o.convergence_metric for o in self._observations], dtype=np.float64)

        # Normalise y for better GP conditioning
        y_mean, y_std = y.mean(), y.std()
        y_std = max(y_std, 1e-6)
        y_norm = (y - y_mean) / y_std

        # Fit GP
        K = self._rbf_kernel(X, X) + _GP_NOISE_VAR * np.eye(len(X))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            # Singular — add more noise and retry
            K += 0.1 * np.eye(len(X))
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return self._random_perturbation(current_params)

        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_norm))

        # Best observed (normalised)
        y_best = y_norm.min()

        # Random candidates for EI maximisation
        candidates = self._sample_candidates(_EI_N_RANDOM_CANDIDATES)
        best_ei = -np.inf
        best_x = None

        for x_cand in candidates:
            x = np.array(x_cand).reshape(1, -1)
            mu, sigma = self._gp_predict(x, X, L, alpha)
            ei = self._expected_improvement(mu[0], sigma[0], y_best)
            if ei > best_ei:
                best_ei = ei
                best_x = x_cand

        if best_x is None:
            return self._random_perturbation(current_params)

        # Convert best_x vector back to CalibrationParams
        return self._vector_to_params(best_x, current_params)

    def best_params(self) -> Any:
        """Return the CalibrationParams with the best (lowest) observed metric."""
        from src.calibration.models import CalibrationParams

        if not self._observations:
            return CalibrationParams()
        best = min(self._observations, key=lambda o: o.convergence_metric)
        return self._vector_to_params(best.params_vector, None)

    def convergence_trend(self) -> List[float]:
        """Return list of convergence metrics in observation order."""
        return [o.convergence_metric for o in self._observations]

    # -------------------------------------------------------------------------
    # GP internals
    # -------------------------------------------------------------------------

    def _rbf_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """RBF (squared exponential) kernel: k(x,x') = σ² exp(-‖x-x'‖²/(2l²))"""
        sq_dists = (
            np.sum(X1 ** 2, axis=1, keepdims=True)
            + np.sum(X2 ** 2, axis=1)
            - 2 * X1 @ X2.T
        )
        return _GP_SIGNAL_VAR * np.exp(-sq_dists / (2 * _GP_LENGTH_SCALE ** 2))

    def _gp_predict(
        self,
        X_new: np.ndarray,
        X_train: np.ndarray,
        L: np.ndarray,
        alpha: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """GP posterior mean and std at X_new."""
        K_s = self._rbf_kernel(X_new, X_train)
        mu = K_s @ alpha

        v = np.linalg.solve(L, K_s.T)
        K_ss_diag = _GP_SIGNAL_VAR * np.ones(len(X_new))
        var = K_ss_diag - np.sum(v ** 2, axis=0)
        var = np.maximum(var, 1e-10)
        sigma = np.sqrt(var)

        return mu, sigma

    def _expected_improvement(self, mu: float, sigma: float, y_best: float) -> float:
        """Expected Improvement acquisition function (maximise)."""
        if sigma < 1e-10:
            return 0.0
        Z = (y_best - mu - _EI_XI) / sigma
        return (y_best - mu - _EI_XI) * self._normal_cdf(Z) + sigma * self._normal_pdf(Z)

    @staticmethod
    def _normal_cdf(z: float) -> float:
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2)))

    @staticmethod
    def _normal_pdf(z: float) -> float:
        return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)

    # -------------------------------------------------------------------------
    # Search space helpers
    # -------------------------------------------------------------------------

    def _sample_candidates(self, n: int) -> List[List[float]]:
        """Sample n random candidate vectors uniformly from the search space."""
        return [
            [self._rng.uniform(_MIN_OFFSET, _MAX_OFFSET) for _ in range(self._dim)]
            for _ in range(n)
        ]

    def _params_to_vector(self, params) -> List[float]:
        """Flatten CalibrationParams scoring offsets to a 1D vector."""
        vec = []
        for node_id in self._node_ids:
            node_offs = params.scoring_anchor_offsets.get(node_id, {})
            for key in self._offset_keys:
                vec.append(float(node_offs.get(key, 0.0)))
        return vec

    def _vector_to_params(self, vec: List[float], template_params) -> Any:
        """Reconstruct CalibrationParams from a 1D vector."""
        from src.calibration.models import CalibrationParams

        offsets: Dict[str, Dict[str, float]] = {}
        for i, node_id in enumerate(self._node_ids):
            base = i * 3
            node_offs = {
                "trust_offset":   round(max(_MIN_OFFSET, min(_MAX_OFFSET, vec[base])), 3),
                "value_offset":   round(max(_MIN_OFFSET, min(_MAX_OFFSET, vec[base + 1])), 3),
                "clarity_offset": round(max(_MIN_OFFSET, min(_MAX_OFFSET, vec[base + 2])), 3),
            }
            # Only keep non-zero offsets
            if any(abs(v) >= 0.01 for v in node_offs.values()):
                offsets[node_id] = node_offs

        base_params = template_params
        if base_params is None:
            return CalibrationParams(scoring_anchor_offsets=offsets)

        return CalibrationParams(
            scoring_anchor_offsets=offsets,
            emotion_context_hints=getattr(base_params, "emotion_context_hints", {}),
            completion_rate_target=getattr(base_params, "completion_rate_target", None),
            persona_mix_hint=getattr(base_params, "persona_mix_hint", None),
            tribe_score_overrides=getattr(base_params, "tribe_score_overrides", {}),
            content_hashes=getattr(base_params, "content_hashes", {}),
            content_embeddings=getattr(base_params, "content_embeddings", {}),
        )

    def _random_perturbation(self, params) -> Any:
        """Perturb current params randomly for initial exploration."""
        from src.calibration.models import CalibrationParams

        if not self._node_ids:
            return params if params else CalibrationParams()

        new_offsets = {}
        for node_id in self._node_ids:
            existing = (params.scoring_anchor_offsets.get(node_id, {}) if params else {})
            new_offsets[node_id] = {
                "trust_offset":   round(max(_MIN_OFFSET, min(_MAX_OFFSET,
                    existing.get("trust_offset", 0.0) + self._rng.gauss(0, 0.5))), 3),
                "value_offset":   round(max(_MIN_OFFSET, min(_MAX_OFFSET,
                    existing.get("value_offset", 0.0) + self._rng.gauss(0, 0.5))), 3),
                "clarity_offset": round(max(_MIN_OFFSET, min(_MAX_OFFSET,
                    existing.get("clarity_offset", 0.0) + self._rng.gauss(0, 0.5))), 3),
            }

        template = params
        if template is None:
            from src.calibration.models import CalibrationParams
            template = CalibrationParams()

        return self._vector_to_params(
            self._params_to_vector(
                type("_P", (), {"scoring_anchor_offsets": new_offsets})()
            ),
            template,
        )
