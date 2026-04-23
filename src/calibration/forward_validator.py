"""
ForwardValidator — validates calibration predictions against real post-launch data.

Blok's 'forward testing' component: validate simulation predictions against actual
post-launch outcomes. This is the most commercially powerful validation — it answers:
  "Did the calibrated simulation actually predict what happened in real life?"

Usage:
  After a product launches, feed in the real post-launch analytics events.
  The validator compares the calibrated simulation's predicted drop-off rates
  against what actually happened, producing a 'prediction accuracy %'.

API:
  POST /api/v1/calibration/forward-validate
    - takes post-launch analytics events (same format as calibration analytics)
    - loads the calibration prediction from the most recent calibration run
    - computes per-node prediction accuracy and overall forward fidelity

Prediction accuracy per node:
  accuracy(node) = 1 - |predicted_drop_off - actual_drop_off| / 100

Overall forward fidelity:
  mean accuracy across all nodes with real post-launch data

This number is the most credible benchmark Apriori can offer:
  "Our simulation predicted 38% completion rate. Actual launch result: 41%.
   Forward prediction accuracy: 92.7%."
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.calibration.delta_computer import compute_node_deltas, build_delta_report
from src.calibration.event_mapper import EventMapper
from src.calibration.metrics_extractor import RealMetricsExtractor
from src.calibration.models import RawAnalyticsEvent
from src.core.dag_flow import DAGFlow

logger = logging.getLogger(__name__)

# Thresholds for labelling per-node prediction accuracy
_EXCELLENT_ACCURACY = 0.90   # ≤ 10pp error
_GOOD_ACCURACY = 0.80        # ≤ 20pp error
_POOR_ACCURACY = 0.65        # > 35pp error


@dataclass
class NodePredictionResult:
    node_id: str
    predicted_drop_off_pct: float    # from calibrated simulation
    actual_drop_off_pct: float       # from post-launch analytics
    error_pp: float                  # |predicted - actual|
    accuracy: float                  # 1 - error_pp / 100
    accuracy_label: str              # "excellent" / "good" / "moderate" / "poor"
    prediction_bias: str             # "over_predicted" | "under_predicted" | "accurate"
    sample_size: int = 0


@dataclass
class ForwardValidationReport:
    """Full forward validation result."""
    flow_id: str
    predicted_completion_pct: float      # sim predicted
    actual_completion_pct: Optional[float]  # real post-launch
    completion_prediction_error_pp: Optional[float]

    node_results: List[NodePredictionResult] = field(default_factory=list)

    # Aggregate accuracy
    overall_forward_fidelity: float = 0.0   # mean per-node accuracy [0, 1]
    nodes_excellent: List[str] = field(default_factory=list)
    nodes_good: List[str] = field(default_factory=list)
    nodes_poor: List[str] = field(default_factory=list)
    nodes_skipped: List[str] = field(default_factory=list)   # insufficient post-launch data

    # Validation metadata
    n_post_launch_sessions: int = 0
    validated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    calibration_run_id: Optional[str] = None

    # Narrative
    narrative: str = ""
    headline: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "flow_id": self.flow_id,
            "predicted_completion_pct": round(self.predicted_completion_pct, 1),
            "actual_completion_pct": round(self.actual_completion_pct, 1) if self.actual_completion_pct is not None else None,
            "completion_prediction_error_pp": round(self.completion_prediction_error_pp, 1) if self.completion_prediction_error_pp is not None else None,
            "overall_forward_fidelity": round(self.overall_forward_fidelity, 4),
            "forward_fidelity_pct": round(self.overall_forward_fidelity * 100, 1),
            "nodes_excellent": self.nodes_excellent,
            "nodes_good": self.nodes_good,
            "nodes_poor": self.nodes_poor,
            "nodes_skipped": self.nodes_skipped,
            "node_results": [
                {
                    "node_id": r.node_id,
                    "predicted_drop_off_pct": round(r.predicted_drop_off_pct, 1),
                    "actual_drop_off_pct": round(r.actual_drop_off_pct, 1),
                    "error_pp": round(r.error_pp, 1),
                    "accuracy": round(r.accuracy, 4),
                    "accuracy_label": r.accuracy_label,
                    "prediction_bias": r.prediction_bias,
                    "sample_size": r.sample_size,
                }
                for r in self.node_results
            ],
            "n_post_launch_sessions": self.n_post_launch_sessions,
            "validated_at": self.validated_at,
            "calibration_run_id": self.calibration_run_id,
            "narrative": self.narrative,
            "headline": self.headline,
        }


class ForwardValidator:
    """
    Validates a prior calibration's predictions against real post-launch data.

    Usage:
        validator = ForwardValidator()
        report = validator.validate(
            dag_flow=dag_flow,
            flow_id="loop_health",
            post_launch_events=events,          # List[RawAnalyticsEvent]
            event_node_mapping=mapping,         # {"plan_viewed": "plan_selection", ...}
            predicted_sim_metrics=sim_metrics,  # from last calibration run
            predicted_completion_pct=41.7,
            min_sample_size=30,
            calibration_run_id="abc123",
        )
    """

    def __init__(self):
        self._extractor = RealMetricsExtractor()
        self._event_mapper = EventMapper()

    def validate(
        self,
        dag_flow: DAGFlow,
        flow_id: str,
        post_launch_events: List[RawAnalyticsEvent],
        event_node_mapping: Dict[str, str],
        predicted_sim_metrics: Dict[str, Any],   # node_id → SimulatedNodeMetrics dict
        predicted_completion_pct: float,
        min_sample_size: int = 30,
        calibration_run_id: Optional[str] = None,
    ) -> ForwardValidationReport:
        """
        Compare calibrated simulation predictions against post-launch reality.

        predicted_sim_metrics should be the simulated_metrics dict from the last
        calibration run (available in RunObservation or the delta_computed event).
        """
        if not post_launch_events:
            return ForwardValidationReport(
                flow_id=flow_id,
                predicted_completion_pct=predicted_completion_pct,
                actual_completion_pct=None,
                completion_prediction_error_pp=None,
                narrative="No post-launch events provided.",
                headline="Forward validation not run — no post-launch data.",
            )

        # Map events to node funnels
        node_events = self._event_mapper.map_events(post_launch_events, event_node_mapping)
        session_funnels = self._event_mapper.build_session_funnels(post_launch_events, event_node_mapping)

        n_sessions = len(session_funnels)

        # Extract real post-launch metrics
        real_metrics = self._extractor.extract_node_metrics(
            session_funnels=session_funnels,
            node_events=node_events,
            dag_flow=dag_flow,
        )

        # Actual completion rate from post-launch funnels
        total_node_ids = list(dag_flow.nodes.keys())
        terminal_nodes = [
            nid for nid, node in dag_flow.nodes.items()
            if node.node_type == "TERMINAL"
        ]
        actual_completion_pct: Optional[float] = None
        if terminal_nodes:
            terminal_id = terminal_nodes[-1]
            if terminal_id in real_metrics and real_metrics[terminal_id].conversion_rate_pct is not None:
                actual_completion_pct = real_metrics[terminal_id].conversion_rate_pct
            else:
                # Fallback: fraction of sessions that reached the terminal node
                terminal_sessions = sum(
                    1 for funnel in session_funnels if terminal_id in funnel
                )
                actual_completion_pct = terminal_sessions / n_sessions * 100.0 if n_sessions else None

        completion_error = None
        if actual_completion_pct is not None:
            completion_error = abs(predicted_completion_pct - actual_completion_pct)

        # Per-node prediction accuracy
        node_results: List[NodePredictionResult] = []
        excellent_nodes, good_nodes, poor_nodes, skipped_nodes = [], [], [], []

        for node_id, real in real_metrics.items():
            if real.sample_size < min_sample_size or real.drop_off_rate_pct is None:
                skipped_nodes.append(node_id)
                continue

            if node_id not in predicted_sim_metrics:
                skipped_nodes.append(node_id)
                continue

            pred_metrics = predicted_sim_metrics[node_id]
            # predicted_sim_metrics may be a dict or a SimulatedNodeMetrics object
            if hasattr(pred_metrics, "drop_off_rate_pct"):
                predicted_drop = pred_metrics.drop_off_rate_pct
            else:
                predicted_drop = pred_metrics.get("drop_off_rate_pct", 0.0)

            actual_drop = real.drop_off_rate_pct
            error_pp = abs(predicted_drop - actual_drop)
            accuracy = max(0.0, 1.0 - error_pp / 100.0)

            if accuracy >= _EXCELLENT_ACCURACY:
                label = "excellent"
                excellent_nodes.append(node_id)
            elif accuracy >= _GOOD_ACCURACY:
                label = "good"
                good_nodes.append(node_id)
            elif accuracy >= _POOR_ACCURACY:
                label = "moderate"
            else:
                label = "poor"
                poor_nodes.append(node_id)

            if predicted_drop > actual_drop + 5:
                bias = "over_predicted"   # sim predicted more drop-off than reality
            elif predicted_drop < actual_drop - 5:
                bias = "under_predicted"
            else:
                bias = "accurate"

            node_results.append(NodePredictionResult(
                node_id=node_id,
                predicted_drop_off_pct=round(predicted_drop, 1),
                actual_drop_off_pct=round(actual_drop, 1),
                error_pp=round(error_pp, 1),
                accuracy=round(accuracy, 4),
                accuracy_label=label,
                prediction_bias=bias,
                sample_size=real.sample_size,
            ))

        # Overall forward fidelity
        if node_results:
            overall_fidelity = sum(r.accuracy for r in node_results) / len(node_results)
        else:
            overall_fidelity = 0.0

        narrative = self._build_narrative(
            overall_fidelity, node_results, predicted_completion_pct,
            actual_completion_pct, completion_error, n_sessions, len(skipped_nodes),
        )
        headline = self._build_headline(
            overall_fidelity, predicted_completion_pct, actual_completion_pct,
        )

        return ForwardValidationReport(
            flow_id=flow_id,
            predicted_completion_pct=round(predicted_completion_pct, 1),
            actual_completion_pct=round(actual_completion_pct, 1) if actual_completion_pct is not None else None,
            completion_prediction_error_pp=round(completion_error, 1) if completion_error is not None else None,
            node_results=sorted(node_results, key=lambda r: r.accuracy),
            overall_forward_fidelity=round(overall_fidelity, 4),
            nodes_excellent=excellent_nodes,
            nodes_good=good_nodes,
            nodes_poor=poor_nodes,
            nodes_skipped=skipped_nodes,
            n_post_launch_sessions=n_sessions,
            validated_at=datetime.utcnow().isoformat(),
            calibration_run_id=calibration_run_id,
            narrative=narrative,
            headline=headline,
        )

    def _build_narrative(
        self,
        fidelity: float,
        node_results: List[NodePredictionResult],
        predicted_pct: float,
        actual_pct: Optional[float],
        completion_error: Optional[float],
        n_sessions: int,
        n_skipped: int,
    ) -> str:
        parts = [f"Forward validation across {n_sessions} post-launch sessions."]

        if actual_pct is not None and completion_error is not None:
            parts.append(
                f"Calibrated simulation predicted {predicted_pct:.1f}% completion; "
                f"actual post-launch result: {actual_pct:.1f}%. "
                f"Completion prediction error: {completion_error:.1f}pp."
            )

        if node_results:
            parts.append(
                f"Per-node forward fidelity: {fidelity:.0%} across {len(node_results)} nodes "
                f"({n_skipped} skipped — insufficient post-launch data)."
            )

        over = [r.node_id for r in node_results if r.prediction_bias == "over_predicted"]
        under = [r.node_id for r in node_results if r.prediction_bias == "under_predicted"]
        if over:
            parts.append(f"Over-predicted drop-off at: {', '.join(over[:3])} (sim was too pessimistic).")
        if under:
            parts.append(f"Under-predicted drop-off at: {', '.join(under[:3])} (sim was too optimistic).")

        return " ".join(parts)

    def _build_headline(
        self,
        fidelity: float,
        predicted_pct: float,
        actual_pct: Optional[float],
    ) -> str:
        fidelity_pct = fidelity * 100
        if actual_pct is not None:
            return (
                f"Apriori predicted {predicted_pct:.0f}% completion; actual: {actual_pct:.0f}%. "
                f"Forward prediction accuracy: {fidelity_pct:.1f}%."
            )
        return f"Forward prediction accuracy: {fidelity_pct:.1f}% across calibrated nodes."


# Singleton
forward_validator = ForwardValidator()
