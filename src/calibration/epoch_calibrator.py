"""
EpochCalibrator — treats calibration as an iterative optimization problem,
maintaining a running Jacobian estimate and applying gradient-style updates.

=== Motivation ===

The proportional controller reacts to each delta independently. The epoch
calibrator maintains *memory* across iterations:

  1. It tracks how much the loss changed when offsets changed (Jacobian estimate)
  2. It applies a learning-rate-scheduled update: bigger steps early,
     smaller steps as we approach convergence (cosine decay)
  3. It detects plateaus (consecutive iterations with < 0.5% loss change)
     and signals the calibration engine to switch to the genetic algorithm

=== Loss Function ===

  Loss L = (1/N) × Σ_nodes (drop_off_delta_i)^2
  Ideal: L = 0 (perfect match between real and simulated drop-off rates)

=== Jacobian Estimation ===

  We can't compute gradients analytically (the simulation is a black box).
  Instead we use a finite-difference approximation from history:

    For node i across consecutive iterations t and t-1:
      Δoffset_i = offset_i(t) - offset_i(t-1)
      ΔL = L(t) - L(t-1)
      sensitivity_i ≈ ΔL / Δoffset_i  (if |Δoffset_i| > ε)

  With this sensitivity estimate, the next update is:
    new_offset_i = old_offset_i - lr × sensitivity_i × residual_delta_i

=== Learning Rate Schedule ===

  Phase 1 (epochs 1-2):  warm-up — lr starts at BASE_LR × 0.5, ramps to BASE_LR
  Phase 2 (epochs 3+):   cosine decay — lr falls from BASE_LR toward MIN_LR
  Plateau:               if |ΔL| < PLATEAU_THRESHOLD for 2 consecutive epochs,
                         set plateau_detected=True (engine should switch to GA)

=== Cross-Node Cascade ===

  The DAGFlowSimulator chains emotional_state and accumulated_friction across
  nodes. This means that adjusting node A's trust offset will affect node B's
  decisions (if B comes after A in the flow). The epoch calibrator models this:

    effective_sensitivity_B = sensitivity_B + Σ_{A→B} cascade_weight × sensitivity_A

  where cascade_weight = CASCADE_DECAY ^ (topological distance A→B).
  This prevents the calibrator from over-correcting later nodes when the
  root cause is an upstream emotional state mismatch.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

from src.calibration.models import (
    CalibrationParams,
    DeltaReport,
    EpochRecord,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

BASE_LR = 0.08              # learning rate at full speed
MIN_LR  = 0.01              # floor for cosine decay
WARMUP_EPOCHS = 2           # ramp up from BASE_LR/2 → BASE_LR
PLATEAU_THRESHOLD = 0.005   # |ΔL| < 0.5% = plateau
PLATEAU_CONSECUTIVE = 2     # need this many consecutive plateau epochs to signal
JACOBIAN_MIN_DELTA = 0.05   # min offset change to use for Jacobian update (avoid division by ε)
CASCADE_DECAY = 0.80        # emotional cascade discount per DAG step
MAX_OFFSET = 3.0


def _clamp(v: float) -> float:
    return max(-MAX_OFFSET, min(MAX_OFFSET, v))


def _cosine_lr(epoch: int, base_lr: float, min_lr: float, total_epochs: int) -> float:
    """Cosine annealing: smooth decay from base_lr to min_lr over total_epochs."""
    if epoch <= WARMUP_EPOCHS:
        # Warm-up: linear ramp from base_lr/2 to base_lr
        return min_lr + (base_lr - min_lr) * (epoch / WARMUP_EPOCHS) * 0.5 + base_lr * 0.5 * (epoch / WARMUP_EPOCHS)
    progress = (epoch - WARMUP_EPOCHS) / max(1, total_epochs - WARMUP_EPOCHS)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))


class EpochCalibrator:
    """
    Gradient-style parameter updater with Jacobian estimation and LR schedule.

    Maintains history across calibration iterations so it can estimate
    how sensitive each node's drop-off delta is to its scoring offsets.
    """

    def __init__(self):
        # History: list of (CalibrationParams, DeltaReport) tuples
        self._history: List[Tuple[CalibrationParams, DeltaReport]] = []
        self._plateau_count: int = 0

    def reset(self):
        """Clear history. Called when starting a new calibration run."""
        self._history.clear()
        self._plateau_count = 0

    def step(
        self,
        report: DeltaReport,
        current_params: CalibrationParams,
        epoch: int,
        total_epochs: int = 5,
        dag_node_order: Optional[List[str]] = None,
    ) -> Tuple[CalibrationParams, EpochRecord]:
        """
        Compute one epoch update step.

        Returns:
          - new CalibrationParams (ready to use for next simulation)
          - EpochRecord documenting this step

        Args:
          report: delta report from the just-completed simulation
          current_params: params that were active during this simulation
          epoch: current epoch number (1-indexed)
          total_epochs: total planned epochs (for LR schedule)
          dag_node_order: topological order of DAG nodes (for cascade modelling)
        """
        # Record this iteration
        self._history.append((current_params, report))

        # Compute loss
        loss = self._compute_loss(report)
        prev_loss = None
        delta_loss = None
        if len(self._history) >= 2:
            _, prev_report = self._history[-2]
            prev_loss = self._compute_loss(prev_report)
            delta_loss = loss - prev_loss

        # Jacobian estimates (per node)
        sensitivities = self._estimate_jacobian()

        # Cascade adjustment
        if dag_node_order and len(sensitivities) > 1:
            sensitivities = self._apply_cascade(sensitivities, dag_node_order)

        # Plateau detection
        plateau = False
        if delta_loss is not None and abs(delta_loss) < PLATEAU_THRESHOLD:
            self._plateau_count += 1
        else:
            self._plateau_count = 0
        if self._plateau_count >= PLATEAU_CONSECUTIVE:
            plateau = True
            logger.info("Epoch %d: plateau detected (Δloss=%.4f for %d epochs)", epoch, delta_loss or 0, self._plateau_count)

        # Learning rate
        lr = _cosine_lr(epoch, BASE_LR, MIN_LR, total_epochs)

        # Compute new offsets
        new_offsets = self._compute_new_offsets(
            report, current_params, sensitivities, lr
        )

        # Build new params
        new_params = CalibrationParams(
            scoring_anchor_offsets=new_offsets,
            completion_rate_target=current_params.completion_rate_target,
            persona_mix_hint=current_params.persona_mix_hint,
            tribe_score_overrides=current_params.tribe_score_overrides,
        )

        record = EpochRecord(
            epoch=epoch,
            loss=round(loss, 4),
            prev_loss=round(prev_loss, 4) if prev_loss is not None else None,
            delta_loss=round(delta_loss, 4) if delta_loss is not None else None,
            node_sensitivities={k: round(v, 4) for k, v in sensitivities.items()},
            learning_rate=round(lr, 4),
            params_applied=current_params.model_dump(),
            plateau_detected=plateau,
        )

        logger.info(
            "Epoch %d: loss=%.4f prev=%.4f Δ=%.4f lr=%.4f plateau=%s",
            epoch, loss, prev_loss or 0, delta_loss or 0, lr, plateau
        )

        return new_params, record

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    def _compute_loss(self, report: DeltaReport) -> float:
        """MSE over all non-skipped node deltas."""
        deltas = [
            nd.drop_off_delta_pct
            for nd in report.node_deltas.values()
            if not nd.skipped
        ]
        if not deltas:
            return 0.0
        return sum(d ** 2 for d in deltas) / len(deltas)

    def _estimate_jacobian(self) -> Dict[str, float]:
        """
        Estimate per-node sensitivity: how much does changing trust_offset
        affect this node's drop_off_delta?

        Uses the last two history entries:
          Δdelta_i = delta_i(t) - delta_i(t-1)
          Δoffset_i = trust_offset_i(t-1) - trust_offset_i(t-2)
          sensitivity_i = Δdelta_i / Δoffset_i  (if |Δoffset_i| > threshold)

        If only one history point exists, fall back to a neutral sensitivity of 1.0.
        """
        sensitivities: Dict[str, float] = {}

        if len(self._history) < 2:
            # Not enough history — return neutral sensitivities
            _, report = self._history[-1]
            for node_id in report.node_deltas:
                sensitivities[node_id] = 1.0
            return sensitivities

        prev_params, prev_report = self._history[-2]
        curr_params, curr_report = self._history[-1]

        for node_id in curr_report.node_deltas:
            curr_delta = curr_report.node_deltas[node_id].drop_off_delta_pct
            prev_delta_entry = prev_report.node_deltas.get(node_id)
            prev_delta = prev_delta_entry.drop_off_delta_pct if prev_delta_entry else curr_delta

            curr_offset = curr_params.scoring_anchor_offsets.get(node_id, {}).get("trust_offset", 0.0)
            prev_offset = prev_params.scoring_anchor_offsets.get(node_id, {}).get("trust_offset", 0.0)

            d_offset = curr_offset - prev_offset
            d_delta  = curr_delta  - prev_delta

            if abs(d_offset) > JACOBIAN_MIN_DELTA:
                raw_sensitivity = d_delta / d_offset
                # Clip to reasonable range [-10, 10] and smooth with prior of 1.0
                sensitivities[node_id] = max(-10.0, min(10.0, 0.7 * raw_sensitivity + 0.3))
            else:
                # Offset barely changed — use prior of 1.0 (neutral)
                sensitivities[node_id] = 1.0

        return sensitivities

    def _apply_cascade(
        self,
        sensitivities: Dict[str, float],
        dag_node_order: List[str],
    ) -> Dict[str, float]:
        """
        Model the cascade effect: adjusting node A affects downstream nodes.
        We augment each node's sensitivity with a discounted sum of upstream
        sensitivities, reflecting that emotional state chains forward.
        """
        order_idx = {n: i for i, n in enumerate(dag_node_order)}
        adjusted = dict(sensitivities)

        for node_id, base_sens in sensitivities.items():
            node_pos = order_idx.get(node_id, 0)
            cascade_contribution = 0.0
            for upstream_id, upstream_sens in sensitivities.items():
                if upstream_id == node_id:
                    continue
                upstream_pos = order_idx.get(upstream_id, 0)
                if upstream_pos < node_pos:
                    distance = node_pos - upstream_pos
                    cascade_contribution += upstream_sens * (CASCADE_DECAY ** distance)

            adjusted[node_id] = base_sens + 0.3 * cascade_contribution  # 30% cascade weight

        return adjusted

    def _compute_new_offsets(
        self,
        report: DeltaReport,
        current_params: CalibrationParams,
        sensitivities: Dict[str, float],
        lr: float,
    ) -> Dict[str, Dict[str, float]]:
        """
        Apply gradient-style update:
          new_offset_i = old_offset_i - lr × sensitivity_i × residual_delta_i
        """
        new_offsets: Dict[str, Dict[str, float]] = {}

        # Carry forward existing offsets
        for node_id, offsets in current_params.scoring_anchor_offsets.items():
            new_offsets[node_id] = dict(offsets)

        for node_id, node_delta in report.node_deltas.items():
            if node_delta.skipped:
                continue

            sensitivity = sensitivities.get(node_id, 1.0)
            residual = node_delta.drop_off_delta_pct  # how much delta remains

            # Gradient step: reduce residual
            # residual > 0 → sim too optimistic → need lower trust → negative step
            trust_step  = lr * sensitivity * residual * 1.0
            value_step  = lr * sensitivity * residual * 0.7
            clarity_step = lr * sensitivity * residual * 0.3

            old = current_params.scoring_anchor_offsets.get(node_id, {})
            new_offsets[node_id] = {
                "trust_offset":   _clamp(old.get("trust_offset",   0.0) - trust_step),
                "value_offset":   _clamp(old.get("value_offset",   0.0) - value_step),
                "clarity_offset": _clamp(old.get("clarity_offset", 0.0) - clarity_step),
            }

        # Prune near-zero offsets
        return {
            nid: offs for nid, offs in new_offsets.items()
            if any(abs(v) >= 0.01 for v in offs.values())
        }


# Module-level singleton
epoch_calibrator = EpochCalibrator()
