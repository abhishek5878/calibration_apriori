"""
DeltaComputer — pure functions that compute the gap between real and simulated metrics.

No I/O. Takes RealNodeMetrics and SimulatedNodeMetrics dicts, returns a DeltaReport.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

from src.calibration.models import (
    DeltaReport,
    NodeDelta,
    RealNodeMetrics,
    SimulatedNodeMetrics,
)

logger = logging.getLogger(__name__)

# Minimum real-data sample size to include a node in delta computation.
# Nodes below this threshold are marked as skipped.
MIN_SAMPLE_SIZE = 50

# Severity thresholds (absolute drop-off delta %)
SEVERITY_MODERATE = 5.0   # |delta| >= this → "moderate"
SEVERITY_CRITICAL = 15.0  # |delta| >= this → "critical"

# Minimum number of choices with real distribution data needed to compute TVD.
# Single-outcome nodes (all users took same path) have TVD = 0 trivially.
_MIN_CHOICES_FOR_TVD = 2


def _compute_probability_fidelity(
    real_dist: Dict[str, float],
    sim_dist: Dict[str, float],
) -> Optional[float]:
    """
    Compute per-node probability fidelity as 1 - TVD(P_real, P_sim).

    TVD (Total Variation Distance) = 0.5 × Σ |P_real(a) - P_sim(a)|
    Ranges [0, 1]. TVD=0 → identical distributions. TVD=1 → disjoint.
    Fidelity = 1 - TVD: 1.0 = perfect, 0.0 = completely wrong.

    Returns None when either distribution is empty or has < 2 choices.

    This directly implements Blok's decision-level alignment:
      P(agent action | state) ≈ P(real user action | state)
    """
    if not real_dist or not sim_dist:
        return None

    all_actions = set(real_dist) | set(sim_dist)
    if len(all_actions) < _MIN_CHOICES_FOR_TVD:
        return None

    # Normalise both distributions (they should already sum to 1.0, but guard against float drift)
    real_total = sum(real_dist.values()) or 1.0
    sim_total = sum(sim_dist.values()) or 1.0

    tvd = 0.5 * sum(
        abs(real_dist.get(a, 0.0) / real_total - sim_dist.get(a, 0.0) / sim_total)
        for a in all_actions
    )
    return round(1.0 - tvd, 4)


def compute_node_deltas(
    real_metrics: Dict[str, RealNodeMetrics],
    simulated_metrics: Dict[str, SimulatedNodeMetrics],
    min_sample_size: int = MIN_SAMPLE_SIZE,
) -> Dict[str, NodeDelta]:
    """
    Compute NodeDelta for every node present in BOTH real and simulated metrics.

    Nodes only in real (not simulated) or vice versa are skipped — the simulation
    may not have visited every node if all personas dropped off early.
    """
    deltas: Dict[str, NodeDelta] = {}
    shared_nodes = set(real_metrics) & set(simulated_metrics)

    for node_id in shared_nodes:
        real = real_metrics[node_id]
        sim = simulated_metrics[node_id]

        # Skip nodes with insufficient real data
        if real.sample_size < min_sample_size:
            deltas[node_id] = NodeDelta(
                node_id=node_id,
                real=real,
                simulated=sim,
                skipped=True,
            )
            continue

        # Real drop_off_rate_pct may be None (node observed but no continuations trackable)
        real_drop = real.drop_off_rate_pct if real.drop_off_rate_pct is not None else 0.0
        sim_drop = sim.drop_off_rate_pct

        drop_delta = real_drop - sim_drop  # positive = sim too optimistic

        # Time delta (optional)
        time_delta = None
        if real.avg_time_on_screen_seconds is not None:
            time_delta = real.avg_time_on_screen_seconds - sim.avg_time_on_screen_seconds

        # Choice distribution delta (element-wise)
        choice_delta: Dict[str, float] = {}
        all_choices = set(real.choice_distribution) | set(sim.choice_distribution)
        for choice in all_choices:
            choice_delta[choice] = (
                real.choice_distribution.get(choice, 0.0)
                - sim.choice_distribution.get(choice, 0.0)
            )

        # Severity
        abs_delta = abs(drop_delta)
        if abs_delta >= SEVERITY_CRITICAL:
            severity = "critical"
        elif abs_delta >= SEVERITY_MODERATE:
            severity = "moderate"
        else:
            severity = "ok"

        prob_fidelity = _compute_probability_fidelity(
            real.choice_distribution, sim.choice_distribution
        )

        deltas[node_id] = NodeDelta(
            node_id=node_id,
            real=real,
            simulated=sim,
            drop_off_delta_pct=round(drop_delta, 2),
            time_delta_seconds=round(time_delta, 1) if time_delta is not None else None,
            choice_distribution_delta={k: round(v, 4) for k, v in choice_delta.items()},
            severity=severity,
            skipped=False,
            probability_fidelity=prob_fidelity,
        )

    logger.info(
        "compute_node_deltas: %d shared nodes, %d skipped (low sample)",
        len(shared_nodes),
        sum(1 for d in deltas.values() if d.skipped),
    )
    return deltas


def compute_overall_convergence(node_deltas: Dict[str, NodeDelta]) -> float:
    """
    Mean absolute drop_off_delta_pct across all non-skipped nodes.
    Returns 0.0 if no valid nodes.
    """
    valid = [d.drop_off_delta_pct for d in node_deltas.values() if not d.skipped]
    if not valid:
        return 0.0
    return round(sum(abs(v) for v in valid) / len(valid), 2)


def build_delta_report(node_deltas: Dict[str, NodeDelta]) -> DeltaReport:
    """Summarise node deltas into a DeltaReport with severity buckets and bias direction."""
    critical, moderate, ok, skipped = [], [], [], []
    for nid, d in node_deltas.items():
        if d.skipped:
            skipped.append(nid)
        elif d.severity == "critical":
            critical.append(nid)
        elif d.severity == "moderate":
            moderate.append(nid)
        else:
            ok.append(nid)

    convergence = compute_overall_convergence(node_deltas)

    # Overall bias
    valid_deltas = [d.drop_off_delta_pct for d in node_deltas.values() if not d.skipped]
    if not valid_deltas:
        bias = "mixed"
    elif convergence < 5.0:
        bias = "converged"
    else:
        pos = sum(1 for v in valid_deltas if v > 0)
        neg = sum(1 for v in valid_deltas if v < 0)
        if pos > neg * 2:
            bias = "optimistic"   # sim mostly under-estimates drop-off
        elif neg > pos * 2:
            bias = "pessimistic"  # sim mostly over-estimates drop-off
        else:
            bias = "mixed"

    # Mean probability fidelity across nodes that had choice distribution data
    fidelity_values = [
        d.probability_fidelity
        for d in node_deltas.values()
        if not d.skipped and d.probability_fidelity is not None
    ]
    mean_prob_fidelity = round(sum(fidelity_values) / len(fidelity_values), 4) if fidelity_values else None

    return DeltaReport(
        node_deltas=node_deltas,
        overall_convergence_metric=convergence,
        critical_nodes=critical,
        moderate_nodes=moderate,
        ok_nodes=ok,
        skipped_nodes=skipped,
        overall_bias=bias,
        mean_probability_fidelity=mean_prob_fidelity,
    )
