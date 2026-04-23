"""
ReliabilityDiagramScorer — validates that LLM score dimensions are predictively valid.

Problem: We report avg_trust_score=7.8, avg_clarity_score=4.2 as if these numbers
mean something.  But do they?  If personas scoring 8-10 on clarity drop off at 30%,
while personas scoring 2-4 drop off at 35%, then clarity scores have almost no
predictive power for drop-off behaviour.  The scores are decorative.

Fix: Reliability diagrams (also called calibration curves in probability forecasting).

For each score dimension (trust, clarity, value):
  1. Bin all node-persona decisions by score range: [0-2), [2-4), [4-6), [6-8), [8-10]
  2. Compute the empirical drop-off rate within each bin.
  3. Fit a monotonic trend: does drop-off rate decrease as score increases?
     (Higher trust → lower drop-off is the expected causal direction.)
  4. Score = Spearman rank correlation between score bins and drop-off rates,
     mapped to [0, 1] via: predictive_validity = max(0, -spearman_rho)
     (We negate because: higher score → lower drop-off → negative correlation is GOOD)

Output: ReliabilityReport with per-dimension predictive_validity [0, 1] and
a reliability_score [0, 1] (mean across all 3 dimensions).

Where the data comes from:
  journey_results: List[Dict] from the simulation pipeline.
  Each decision dict has: trust_score, clarity_score, value_perception_score,
  decision_outcome (DROP_OFF or other).

Integration with fidelity scorer:
  reliability_score feeds back into fidelity as an auxiliary signal — if scores
  are not predictively valid, the simulation's explanatory power is undermined.
  Displayed in the calibration report but NOT included in the headline fidelity %
  (it's a diagnostic, not a performance metric).

API:
    scorer = ReliabilityDiagramScorer()
    report = scorer.score(journey_results)
    print(report.reliability_score)  # 0.83 → scores are predictively valid
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Score bins: 5 equal-width bins across [0, 10]
_N_BINS = 5
_BIN_EDGES = [0, 2, 4, 6, 8, 10.1]  # 10.1 to include score=10

# Minimum decisions in a bin to include it in correlation calculation
_MIN_BIN_SIZE = 3


@dataclass
class ScoreDimensionReport:
    """Reliability analysis for one score dimension."""
    dimension: str                     # "trust", "clarity", "value"
    bin_centers: List[float]           # [1, 3, 5, 7, 9]
    bin_drop_off_rates: List[float]    # empirical drop-off rate per bin
    bin_sample_sizes: List[int]        # personas per bin
    spearman_rho: float                # correlation: negative = good (higher score → lower drop)
    predictive_validity: float         # max(0, -spearman_rho) ∈ [0, 1]
    is_monotone: bool                  # True if drop-off rate is monotonically decreasing with score
    n_decisions: int = 0


@dataclass
class ReliabilityReport:
    """Full reliability diagram report across all score dimensions."""
    trust_report: ScoreDimensionReport
    clarity_report: ScoreDimensionReport
    value_report: ScoreDimensionReport
    reliability_score: float           # mean predictive_validity across 3 dimensions
    n_total_decisions: int = 0
    narrative: str = ""

    def to_dict(self) -> Dict[str, Any]:
        def dim_dict(r: ScoreDimensionReport) -> Dict[str, Any]:
            return {
                "dimension": r.dimension,
                "bin_centers": r.bin_centers,
                "bin_drop_off_rates": [round(v, 3) for v in r.bin_drop_off_rates],
                "bin_sample_sizes": r.bin_sample_sizes,
                "spearman_rho": round(r.spearman_rho, 3),
                "predictive_validity": round(r.predictive_validity, 3),
                "is_monotone": r.is_monotone,
                "n_decisions": r.n_decisions,
            }
        return {
            "reliability_score": round(self.reliability_score, 3),
            "n_total_decisions": self.n_total_decisions,
            "narrative": self.narrative,
            "trust": dim_dict(self.trust_report),
            "clarity": dim_dict(self.clarity_report),
            "value": dim_dict(self.value_report),
        }


class ReliabilityDiagramScorer:
    """
    Computes predictive validity of LLM-generated scores from journey_results.

    A score is "predictively valid" if higher score → lower drop-off probability.
    Measured by Spearman rank correlation between score bins and empirical drop-off rates.
    """

    def score(self, journey_results: List[Dict[str, Any]]) -> ReliabilityReport:
        """
        Compute reliability diagrams from journey_results.

        journey_results: list of journey dicts, each with a "decisions" list.
        Each decision: {"node_id": ..., "trust_score": 7, "clarity_score": 5,
                         "value_perception_score": 6, "decision_outcome": "CONTINUE|DROP_OFF|..."}
        """
        # Collect all decisions
        all_decisions: List[Dict[str, Any]] = []
        for jr in journey_results:
            for dec in jr.get("decisions", []):
                all_decisions.append(dec)

        n_total = len(all_decisions)

        trust_report = self._analyze_dimension(all_decisions, "trust_score", "trust")
        clarity_report = self._analyze_dimension(all_decisions, "clarity_score", "clarity")
        value_report = self._analyze_dimension(all_decisions, "value_perception_score", "value")

        # Reliability score = mean predictive validity across all 3 dimensions
        validity_scores = [
            trust_report.predictive_validity,
            clarity_report.predictive_validity,
            value_report.predictive_validity,
        ]
        # Only include dimensions that had enough data
        valid_vals = [v for v, r in zip(validity_scores, [trust_report, clarity_report, value_report])
                      if r.n_decisions >= _MIN_BIN_SIZE * 2]
        reliability_score = sum(valid_vals) / len(valid_vals) if valid_vals else 0.0

        narrative = self._build_narrative(
            trust_report, clarity_report, value_report, reliability_score, n_total
        )

        logger.info(
            "ReliabilityDiagrams: trust_validity=%.2f clarity_validity=%.2f "
            "value_validity=%.2f overall=%.2f (n=%d decisions)",
            trust_report.predictive_validity, clarity_report.predictive_validity,
            value_report.predictive_validity, reliability_score, n_total,
        )

        return ReliabilityReport(
            trust_report=trust_report,
            clarity_report=clarity_report,
            value_report=value_report,
            reliability_score=round(reliability_score, 4),
            n_total_decisions=n_total,
            narrative=narrative,
        )

    # -------------------------------------------------------------------------
    # Per-dimension analysis
    # -------------------------------------------------------------------------

    def _analyze_dimension(
        self,
        decisions: List[Dict[str, Any]],
        score_key: str,
        label: str,
    ) -> ScoreDimensionReport:
        """Analyse predictive validity of one score dimension."""
        # Bin decisions by score range
        bins: List[List[bool]] = [[] for _ in range(_N_BINS)]  # True = DROP_OFF

        for dec in decisions:
            score = dec.get(score_key)
            if score is None:
                continue
            try:
                score_f = float(score)
            except (TypeError, ValueError):
                continue

            is_drop = "DROP_OFF" in str(dec.get("decision_outcome", ""))

            for i in range(_N_BINS):
                if _BIN_EDGES[i] <= score_f < _BIN_EDGES[i + 1]:
                    bins[i].append(is_drop)
                    break

        bin_centers = [(_BIN_EDGES[i] + _BIN_EDGES[i + 1]) / 2 for i in range(_N_BINS)]
        bin_drop_rates = []
        bin_sizes = []
        valid_centers = []
        valid_rates = []

        for i, bin_data in enumerate(bins):
            n = len(bin_data)
            bin_sizes.append(n)
            if n >= _MIN_BIN_SIZE:
                rate = sum(bin_data) / n
                bin_drop_rates.append(round(rate, 4))
                valid_centers.append(bin_centers[i])
                valid_rates.append(rate)
            else:
                bin_drop_rates.append(None)

        n_decisions = sum(len(b) for b in bins)

        # Compute Spearman rank correlation between bin centers and drop-off rates
        if len(valid_rates) < 3:
            return ScoreDimensionReport(
                dimension=label,
                bin_centers=[round(c, 1) for c in bin_centers],
                bin_drop_off_rates=[r if r is not None else 0.0 for r in bin_drop_rates],
                bin_sample_sizes=bin_sizes,
                spearman_rho=0.0,
                predictive_validity=0.0,
                is_monotone=False,
                n_decisions=n_decisions,
            )

        rho = self._spearman_rho(valid_centers, valid_rates)

        # Predictive validity: we WANT negative correlation (higher score → lower drop)
        # rho = -1: perfect predictive validity
        # rho = 0:  score has no predictive power
        # rho = +1: score is anti-predictive (higher score → MORE drop — very bad)
        predictive_validity = max(0.0, -rho)

        # Monotonicity: is drop-off rate monotonically non-increasing with score?
        is_monotone = all(
            valid_rates[i] >= valid_rates[i + 1]
            for i in range(len(valid_rates) - 1)
        )

        return ScoreDimensionReport(
            dimension=label,
            bin_centers=[round(c, 1) for c in bin_centers],
            bin_drop_off_rates=[r if r is not None else 0.0 for r in bin_drop_rates],
            bin_sample_sizes=bin_sizes,
            spearman_rho=round(rho, 4),
            predictive_validity=round(predictive_validity, 4),
            is_monotone=is_monotone,
            n_decisions=n_decisions,
        )

    # -------------------------------------------------------------------------
    # Spearman rank correlation (pure Python, no scipy dependency)
    # -------------------------------------------------------------------------

    @staticmethod
    def _spearman_rho(x: List[float], y: List[float]) -> float:
        """Compute Spearman rank correlation coefficient."""
        n = len(x)
        if n < 2:
            return 0.0

        def rank(values: List[float]) -> List[float]:
            sorted_vals = sorted(enumerate(values), key=lambda kv: kv[1])
            ranks = [0.0] * n
            for rank_val, (orig_idx, _) in enumerate(sorted_vals, 1):
                ranks[orig_idx] = float(rank_val)
            return ranks

        rx, ry = rank(x), rank(y)
        x_mean = sum(rx) / n
        y_mean = sum(ry) / n
        num = sum((rx[i] - x_mean) * (ry[i] - y_mean) for i in range(n))
        sx = sum((rx[i] - x_mean) ** 2 for i in range(n)) ** 0.5
        sy = sum((ry[i] - y_mean) ** 2 for i in range(n)) ** 0.5
        if sx == 0 or sy == 0:
            return 0.0
        return num / (sx * sy)

    # -------------------------------------------------------------------------
    # Narrative
    # -------------------------------------------------------------------------

    def _build_narrative(
        self,
        trust_r: ScoreDimensionReport,
        clarity_r: ScoreDimensionReport,
        value_r: ScoreDimensionReport,
        reliability_score: float,
        n_decisions: int,
    ) -> str:
        parts = [f"Score reliability analysis across {n_decisions} persona decisions."]
        pct = reliability_score * 100

        if pct >= 70:
            parts.append(f"Overall reliability: {pct:.0f}% — LLM scores are predictively valid.")
        elif pct >= 40:
            parts.append(f"Overall reliability: {pct:.0f}% — moderate predictive validity; some scores decorative.")
        else:
            parts.append(
                f"Overall reliability: {pct:.0f}% — scores have weak predictive power. "
                "Trust and interpret persona scores cautiously."
            )

        for r in [trust_r, clarity_r, value_r]:
            if r.predictive_validity < 0.30 and r.n_decisions >= 20:
                parts.append(
                    f"  WARNING: {r.dimension} score has low predictive validity "
                    f"(rho={r.spearman_rho:.2f}). Higher {r.dimension} scores are not "
                    f"reliably associated with lower drop-off."
                )

        return " ".join(parts)


# Singleton
reliability_scorer = ReliabilityDiagramScorer()
