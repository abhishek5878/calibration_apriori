"""
LaunchReadinessReporter — produces a traffic-light go/no-go signal.

Combines:
  - CalibrationConfidenceReport  (how much to trust the numbers)
  - CounterfactualReport         (what's blocking launch and what fixing it unlocks)
  - Simulation insights          (current predicted completion vs target)

Output:
  {
    "status": "NOT_READY" | "READY_WITH_CAVEATS" | "READY",
    "predicted_completion_pct": 40.0,
    "target_completion_pct": 52.0,
    "gap_pp": -12.0,
    "confidence": { ... CalibrationConfidenceReport ... },
    "blocking_issues": [
      {
        "node_id": "registration_intro",
        "drop_off_pct": 29.0,
        "root_cause": "pricing transparency",
        "fix": "Show indicative premium before collecting personal details.",
        "predicted_lift_pp": 11.0,
        "confidence": "high"
      }
    ],
    "if_all_fixed": {
      "predicted_completion_pct": 56.0,
      "above_target": true
    },
    "narrative": "..."
  }
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class LaunchReadinessReporter:

    def report(
        self,
        *,
        predicted_completion_pct: float,
        target_completion_pct: Optional[float],
        confidence_report,          # CalibrationConfidenceReport
        counterfactual_report,      # CounterfactualReport
        calibration_params,         # CalibrationParams
        structural_gap_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Produce a LaunchReadiness dict.

        Status logic:
          READY            — predicted >= target AND confidence >= B (78)
          READY_WITH_CAVEATS — predicted >= target but confidence < B,
                               OR predicted within 5pp of target
          NOT_READY        — predicted meaningfully below target OR confidence D
        """
        gap = None
        if target_completion_pct is not None:
            gap = round(predicted_completion_pct - target_completion_pct, 1)

        status = self._compute_status(
            predicted_completion_pct, target_completion_pct,
            confidence_report.score, gap
        )

        # Blocking issues — only high-confidence, non-gap nodes
        blocking = [
            {
                "node_id": r["node_id"],
                "drop_off_pct": r["current_drop_off_pct"],
                "root_cause": self._root_cause(r["node_id"], calibration_params),
                "fix": r["recommendation"],
                "predicted_lift_pp": r["completion_lift_pp"],
                "confidence": r["confidence"],
                "is_structural_gap": r.get("is_structural_gap", False),
            }
            for r in counterfactual_report.node_counterfactuals
            if r.get("completion_lift_pp", 0) >= 2.0
        ]

        if_fixed = {
            "predicted_completion_pct": counterfactual_report.max_achievable_completion_pct,
            "above_target": (
                target_completion_pct is None or
                counterfactual_report.max_achievable_completion_pct >= target_completion_pct
            ),
            "lift_pp": counterfactual_report.max_lift_pp,
        }

        narrative = self._build_narrative(
            status, predicted_completion_pct, target_completion_pct,
            gap, confidence_report, blocking, if_fixed,
        )

        return {
            "status": status,
            "predicted_completion_pct": round(predicted_completion_pct, 1),
            "target_completion_pct": target_completion_pct,
            "gap_pp": gap,
            "confidence": confidence_report.to_dict(),
            "blocking_issues": blocking,
            "if_all_fixed": if_fixed,
            "narrative": narrative,
            "structural_gaps": structural_gap_ids or [],
        }

    def _compute_status(
        self,
        predicted: float,
        target: Optional[float],
        confidence_score: int,
        gap: Optional[float],
    ) -> str:
        if confidence_score < 42:
            return "NOT_READY"
        if target is None:
            return "READY_WITH_CAVEATS" if confidence_score < 78 else "READY"
        if gap is None:
            return "READY_WITH_CAVEATS"
        if gap >= 0 and confidence_score >= 78:
            return "READY"
        if gap >= -5 or (gap < 0 and confidence_score >= 68):
            return "READY_WITH_CAVEATS"
        return "NOT_READY"

    def _root_cause(self, node_id: str, calibration_params) -> str:
        """Extract root cause from emotion context hint for a node."""
        hint = calibration_params.emotion_context_hints.get(node_id, "")
        offsets = calibration_params.scoring_anchor_offsets.get(node_id, {})

        trust = offsets.get("trust_offset", 0.0)
        value = offsets.get("value_offset", 0.0)
        clarity = offsets.get("clarity_offset", 0.0)

        # Look for specific friction patterns in the hint
        hint_lower = hint.lower()
        if "pricing" in hint_lower or "price" in hint_lower or "cost" in hint_lower:
            return "pricing transparency"
        if "trust" in hint_lower or "privacy" in hint_lower or "scam" in hint_lower:
            return "trust deficit"
        if "confus" in hint_lower or "unclear" in hint_lower or "jargon" in hint_lower:
            return "UX clarity"
        if "value" in hint_lower or "benefit" in hint_lower or "worth" in hint_lower:
            return "value perception"

        # Fall back to dominant anchor
        dominant = max(
            [("trust gap", abs(trust)), ("value perception", abs(value)), ("clarity", abs(clarity))],
            key=lambda x: x[1]
        )[0]
        return dominant

    def _build_narrative(
        self,
        status: str,
        predicted: float,
        target: Optional[float],
        gap: Optional[float],
        confidence_report,
        blocking: List[Dict],
        if_fixed: Dict,
    ) -> str:
        lines = []

        # Status headline
        if status == "READY":
            lines.append(
                f"Predicted completion {predicted}% meets your target"
                + (f" of {target}%." if target else ".")
                + f" Confidence {confidence_report.grade} ({confidence_report.score}/100)."
                + " Safe to launch."
            )
        elif status == "READY_WITH_CAVEATS":
            if gap is not None and gap < 0:
                lines.append(
                    f"Predicted completion {predicted}% is {abs(gap)}pp below your target of {target}%."
                    f" Confidence {confidence_report.grade} ({confidence_report.score}/100)."
                    " Directionally safe to launch but address blocking issues before scaling."
                )
            else:
                lines.append(
                    f"Predicted completion {predicted}% meets target but confidence is"
                    f" {confidence_report.grade} ({confidence_report.score}/100) — collect"
                    " more real session data to increase prediction reliability."
                )
        else:
            lines.append(
                f"NOT READY. Predicted completion {predicted}%"
                + (f" is {abs(gap):.0f}pp below your target of {target}%." if gap and gap < 0 else ".")
                + f" Confidence {confidence_report.grade} ({confidence_report.score}/100)."
            )

        # Blocking issues
        high_conf_blocks = [b for b in blocking if b["confidence"] == "high" and not b["is_structural_gap"]]
        if high_conf_blocks:
            lines.append(
                f"Blocking issues ({len(high_conf_blocks)} high-confidence):"
            )
            for b in high_conf_blocks[:3]:
                lines.append(
                    f"  • {b['node_id']} — {b['drop_off_pct']}% drop-off"
                    f" ({b['root_cause']}). Fix: {b['fix']}"
                    f" Predicted lift: +{b['predicted_lift_pp']}pp."
                )

        # If-fixed projection
        if if_fixed["lift_pp"] > 0:
            above = "above" if if_fixed["above_target"] else "still below"
            lines.append(
                f"If all issues resolved: completion reaches"
                f" {if_fixed['predicted_completion_pct']}%"
                + (f" — {above} target." if target else ".")
            )

        return " ".join(lines)


# Module-level singleton
launch_readiness_reporter = LaunchReadinessReporter()
