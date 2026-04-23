"""
ParetoCalibrator — multi-objective NSGA-II style calibration.

Problem: single-scalar loss = mean absolute drop_off_delta hides tradeoffs.
A persona mix that nails drop-off rates may have terrible choice-distribution
alignment (right rate, wrong reasons).  Collapsing these into one metric hides
which objective is actually satisfied.

Solution: treat calibration as a Pareto optimization with 3 objectives:
  1. drop_off_mse       — structural accuracy (minimize mean squared drop-off delta)
  2. choice_tvd         — decision-level fidelity (minimize mean TVD across nodes)
  3. time_mae           — engagement realism (minimize mean time-on-screen error)

Maintains a Pareto frontier of CalibrationParams.  Each iteration evaluates
one new candidate; non-dominated solutions are retained.  At the end, returns
the candidate on the frontier that minimises the Euclidean distance to the
ideal point (0, 0, 0) — the "knee point" that balances all objectives.

NSGA-II rank-and-crowding is implemented without any external library
(pure Python) to keep dependencies minimal.

API:
    cal = ParetoCalibrator()
    new_params, pareto_report = cal.step(
        report=delta_report,
        current_params=current_params,
        iteration=iteration,
        dag_node_order=node_order,
    )

    # After final iteration:
    best = cal.best_params()
    frontier = cal.frontier_summary()
"""

from __future__ import annotations

import logging
import math
import random
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Maximum number of Pareto-front solutions to retain
_MAX_FRONTIER_SIZE = 10

# Mutation strength: fraction of MAX_OFFSET to perturb each gene
_MUTATION_STRENGTH = 0.3
_MAX_OFFSET = 2.5


@dataclass
class ParetoPoint:
    """One candidate on the Pareto frontier."""
    params_id: str
    # Objective values (lower = better for all three)
    drop_off_mse: float
    choice_tvd: float
    time_mae: float
    # The actual params
    scoring_offsets: Dict[str, Dict[str, float]] = field(default_factory=dict)
    persona_mix_hint: Optional[str] = None
    completion_rate_target: Optional[float] = None
    # Pareto metadata
    domination_count: int = 0          # how many solutions dominate this one
    dominated_by: List[str] = field(default_factory=list)
    crowding_distance: float = 0.0

    @property
    def objectives(self) -> Tuple[float, float, float]:
        return (self.drop_off_mse, self.choice_tvd, self.time_mae)

    def dominates(self, other: "ParetoPoint") -> bool:
        """Return True if self dominates other in all objectives (Pareto dominance)."""
        a, b = self.objectives, other.objectives
        return all(ai <= bi for ai, bi in zip(a, b)) and any(ai < bi for ai, bi in zip(a, b))

    def distance_to_ideal(self) -> float:
        """Euclidean distance to ideal point (0, 0, 0)."""
        return math.sqrt(sum(o ** 2 for o in self.objectives))


@dataclass
class ParetoReport:
    iteration: int
    frontier_size: int
    best_drop_off_mse: float
    best_choice_tvd: float
    best_time_mae: float
    knee_point: Optional[ParetoPoint] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iteration": self.iteration,
            "frontier_size": self.frontier_size,
            "best_drop_off_mse": round(self.best_drop_off_mse, 3),
            "best_choice_tvd": round(self.best_choice_tvd, 3),
            "best_time_mae": round(self.best_time_mae, 3),
            "knee_point_id": self.knee_point.params_id if self.knee_point else None,
        }


class ParetoCalibrator:
    """
    NSGA-II inspired multi-objective Pareto calibrator.

    Maintains a Pareto frontier of CalibrationParams across iterations.
    Each iteration:
      1. Evaluates current delta_report to extract objective values.
      2. Creates new candidate(s) by mutating frontier members.
      3. Updates the frontier (non-dominated sort + crowding distance pruning).
      4. Returns the knee point (minimum distance to ideal) as active params.
    """

    def __init__(self):
        self._frontier: List[ParetoPoint] = []
        self._all_evaluated: List[ParetoPoint] = []
        self._rng = random.Random(42)

    # -------------------------------------------------------------------------
    # Main API
    # -------------------------------------------------------------------------

    def step(
        self,
        report,          # DeltaReport
        current_params,  # CalibrationParams
        iteration: int = 1,
        dag_node_order: Optional[List[str]] = None,
    ):
        """
        One Pareto calibration step.

        Returns (new_params: CalibrationParams, pareto_report: ParetoReport).
        """
        from src.calibration.models import CalibrationParams

        # Evaluate current params against all 3 objectives
        drop_mse = self._compute_drop_off_mse(report)
        tvd = self._compute_mean_tvd(report)
        time_mae = self._compute_time_mae(report)

        current_point = ParetoPoint(
            params_id=f"iter{iteration}_current",
            drop_off_mse=drop_mse,
            choice_tvd=tvd,
            time_mae=time_mae,
            scoring_offsets=dict(current_params.scoring_anchor_offsets),
            persona_mix_hint=current_params.persona_mix_hint,
            completion_rate_target=current_params.completion_rate_target,
        )
        self._all_evaluated.append(current_point)

        # Generate mutant candidates from the current frontier
        candidates = [current_point]
        if self._frontier:
            for _ in range(2):
                parent = self._rng.choice(self._frontier)
                mutant = self._mutate(parent, iteration)
                candidates.append(mutant)

        # Non-dominated sort of frontier ∪ new candidates
        combined = self._frontier + candidates
        new_frontier = self._non_dominated_sort(combined)

        # Prune to max size using crowding distance
        if len(new_frontier) > _MAX_FRONTIER_SIZE:
            self._compute_crowding_distances(new_frontier)
            new_frontier.sort(key=lambda p: p.crowding_distance, reverse=True)
            new_frontier = new_frontier[:_MAX_FRONTIER_SIZE]

        self._frontier = new_frontier

        # Knee point: minimum distance to ideal (0, 0, 0)
        knee = min(self._frontier, key=lambda p: p.distance_to_ideal())

        # Convert knee point back to CalibrationParams
        new_params = CalibrationParams(
            scoring_anchor_offsets=knee.scoring_offsets,
            persona_mix_hint=knee.persona_mix_hint,
            completion_rate_target=knee.completion_rate_target,
            emotion_context_hints=current_params.emotion_context_hints,
            content_hashes=current_params.content_hashes,
            content_embeddings=current_params.content_embeddings,
        )

        pareto_report = ParetoReport(
            iteration=iteration,
            frontier_size=len(self._frontier),
            best_drop_off_mse=min(p.drop_off_mse for p in self._frontier),
            best_choice_tvd=min(p.choice_tvd for p in self._frontier),
            best_time_mae=min(p.time_mae for p in self._frontier),
            knee_point=knee,
        )

        logger.info(
            "ParetoCalibrator iter=%d: frontier_size=%d knee=(mse=%.2f tvd=%.3f time=%.1f)",
            iteration, len(self._frontier), knee.drop_off_mse, knee.choice_tvd, knee.time_mae,
        )

        return new_params, pareto_report

    def best_params(self):
        """Return the current knee-point params as CalibrationParams."""
        from src.calibration.models import CalibrationParams
        if not self._frontier:
            return CalibrationParams()
        knee = min(self._frontier, key=lambda p: p.distance_to_ideal())
        return CalibrationParams(scoring_anchor_offsets=knee.scoring_offsets)

    def frontier_summary(self) -> List[Dict[str, Any]]:
        """Return the current Pareto frontier as a list of dicts."""
        return [
            {
                "params_id": p.params_id,
                "drop_off_mse": round(p.drop_off_mse, 3),
                "choice_tvd": round(p.choice_tvd, 3),
                "time_mae": round(p.time_mae, 3),
                "distance_to_ideal": round(p.distance_to_ideal(), 3),
                "crowding_distance": round(p.crowding_distance, 3),
            }
            for p in sorted(self._frontier, key=lambda p: p.distance_to_ideal())
        ]

    # -------------------------------------------------------------------------
    # Objective extractors
    # -------------------------------------------------------------------------

    def _compute_drop_off_mse(self, report) -> float:
        valid = [d.drop_off_delta_pct for d in report.node_deltas.values() if not d.skipped]
        if not valid:
            return 0.0
        return sum(v ** 2 for v in valid) / len(valid)

    def _compute_mean_tvd(self, report) -> float:
        fidelity_values = [
            d.probability_fidelity
            for d in report.node_deltas.values()
            if not d.skipped and d.probability_fidelity is not None
        ]
        if not fidelity_values:
            return 0.5  # Unknown — neutral
        return 1.0 - (sum(fidelity_values) / len(fidelity_values))  # TVD = 1 - fidelity

    def _compute_time_mae(self, report) -> float:
        time_deltas = [
            abs(d.time_delta_seconds)
            for d in report.node_deltas.values()
            if not d.skipped and d.time_delta_seconds is not None
        ]
        if not time_deltas:
            return 0.0
        return sum(time_deltas) / len(time_deltas)

    # -------------------------------------------------------------------------
    # Genetic operators
    # -------------------------------------------------------------------------

    def _mutate(self, parent: ParetoPoint, iteration: int) -> ParetoPoint:
        """Create a mutant by perturbing a parent's scoring offsets."""
        strength = _MUTATION_STRENGTH * (0.85 ** (iteration - 1))  # decay with iteration
        new_offsets: Dict[str, Dict[str, float]] = {}

        for node_id, offs in parent.scoring_offsets.items():
            new_offsets[node_id] = {
                k: max(-_MAX_OFFSET, min(_MAX_OFFSET, v + self._rng.gauss(0, strength)))
                for k, v in offs.items()
            }

        # Randomly add a new node offset (exploration)
        if self._rng.random() < 0.3 and not new_offsets:
            pass  # No parent offsets — skip exploration

        return ParetoPoint(
            params_id=f"mutant_{uuid.uuid4().hex[:6]}",
            drop_off_mse=999.0,   # Will be updated on next evaluation
            choice_tvd=1.0,
            time_mae=999.0,
            scoring_offsets=new_offsets,
            persona_mix_hint=parent.persona_mix_hint,
            completion_rate_target=parent.completion_rate_target,
        )

    # -------------------------------------------------------------------------
    # NSGA-II non-dominated sort
    # -------------------------------------------------------------------------

    def _non_dominated_sort(self, population: List[ParetoPoint]) -> List[ParetoPoint]:
        """Return the non-dominated front (rank 0) from population."""
        front: List[ParetoPoint] = []
        for p in population:
            dominated = False
            for q in population:
                if q.params_id != p.params_id and q.dominates(p):
                    dominated = True
                    break
            if not dominated:
                front.append(p)
        return front

    def _compute_crowding_distances(self, front: List[ParetoPoint]):
        """Compute crowding distances for diversity preservation in the frontier."""
        n = len(front)
        if n <= 2:
            for p in front:
                p.crowding_distance = float("inf")
            return

        for p in front:
            p.crowding_distance = 0.0

        for obj_idx in range(3):
            front.sort(key=lambda p: p.objectives[obj_idx])
            front[0].crowding_distance = front[-1].crowding_distance = float("inf")
            obj_range = front[-1].objectives[obj_idx] - front[0].objectives[obj_idx]
            if obj_range == 0:
                continue
            for i in range(1, n - 1):
                front[i].crowding_distance += (
                    front[i + 1].objectives[obj_idx] - front[i - 1].objectives[obj_idx]
                ) / obj_range


# Singleton
pareto_calibrator = ParetoCalibrator()
