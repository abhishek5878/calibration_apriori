"""
IntraTrajectoryCoherenceScorer — measures whether simulated persona journeys are
internally self-consistent.

Blok's 'intra-trajectory coherence' component:
  "Evaluates whether sequences of actions remain consistent, plausible, and
  aligned with authentic user patterns throughout interactions."

Four hypotheses tested per journey batch:

  H1. Trust monotonicity before drop-off (weight 0.35)
      Drop-off journeys should show a net-declining trust TREND over their
      final N screens — measured as a non-positive linear slope across the
      last min(4, N) trust scores. A persona who drops off while feeling
      "10, 9, 10, drop" passes (slope ≈ 0); one who drops off at "3, 5, 8,
      drop" fails (strongly positive slope).
      Bug fixed: the old check (last <= first) misclassified flat-then-rising
      tails and ignored the full trend.

  H2. Friction accumulation → drop-off correlation (weight 0.30)
      Drop-offs should accumulate more friction *per screen visited* than
      completers. Raw friction counts are misleading because completers
      visit more screens and trivially accumulate more total friction.
      Bug fixed: now normalized by screens_visited per journey.

  H3. Emotional state direction consistency (weight 0.20)
      Drop-off journeys should end in a negative/neutral emotional state.
      Completer journeys should end positive/neutral.

  H4. Archetype differentiation (weight 0.15) — NEW
      Different behavioral archetypes should make meaningfully different
      decisions at friction-heavy nodes. If every archetype drops off at the
      same rate regardless of their profile, the simulation is treating all
      personas as identical — a fidelity failure.
      Measured as: coefficient of variation of per-archetype drop-off rates
      across the top-3 highest-friction nodes.

Returns a CoherenceReport with:
  - overall_coherence_score [0, 1]
  - per_hypothesis_pass_rate: {h1, h2, h3, h4} → [0, 1]
  - incoherent_journey_ids: journeys that failed 2+ hypotheses
  - narrative: plain-English summary
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import mean, stdev
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Emotional states considered negative/exit-leaning
_NEGATIVE_STATES = frozenset({
    "anxious", "confused", "frustrated", "overwhelmed", "skeptical",
    "worried", "suspicious", "uncertain", "stressed", "doubtful",
    "hesitant", "apprehensive", "distressed", "irritated",
})

# Emotional states considered positive/completion-leaning
_POSITIVE_STATES = frozenset({
    "calm", "satisfied", "confident", "excited", "optimistic",
    "comfortable", "reassured", "enthusiastic", "motivated", "happy",
    "pleased", "content", "trusting",
})

# How many tail trust scores to examine for H1 trend
_TRUST_TAIL_LEN = 4

# Minimum personas per archetype to include in H4
_H4_MIN_PER_ARCHETYPE = 2

# Top-N friction nodes to use for H4 differentiation check
_H4_FRICTION_NODES = 3

# Weights for each hypothesis — must sum to 1.0
_H1_WEIGHT = 0.35
_H2_WEIGHT = 0.30
_H3_WEIGHT = 0.20
_H4_WEIGHT = 0.15


@dataclass
class CoherenceReport:
    """Result of intra-trajectory coherence analysis."""
    overall_coherence_score: float          # [0, 1] — Blok's coherence component
    per_hypothesis_pass_rate: Dict[str, float] = field(default_factory=dict)
    incoherent_journey_ids: List[str] = field(default_factory=list)
    num_journeys_analyzed: int = 0
    num_drop_offs: int = 0
    num_completions: int = 0
    # H2 aggregate stats
    mean_friction_per_screen_drop_offs: float = 0.0
    mean_friction_per_screen_completers: float = 0.0
    # H4 aggregate stats
    archetype_differentiation_score: float = 0.0
    narrative: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_coherence_score": round(self.overall_coherence_score, 4),
            "per_hypothesis_pass_rate": {k: round(v, 4) for k, v in self.per_hypothesis_pass_rate.items()},
            "incoherent_journey_ids": self.incoherent_journey_ids,
            "num_journeys_analyzed": self.num_journeys_analyzed,
            "num_drop_offs": self.num_drop_offs,
            "num_completions": self.num_completions,
            "mean_friction_per_screen_drop_offs": round(self.mean_friction_per_screen_drop_offs, 3),
            "mean_friction_per_screen_completers": round(self.mean_friction_per_screen_completers, 3),
            "archetype_differentiation_score": round(self.archetype_differentiation_score, 4),
            "narrative": self.narrative,
        }


class IntraTrajectoryCoherenceScorer:
    """
    Scores the behavioral self-consistency of a set of simulated journeys.

    Usage:
        scorer = IntraTrajectoryCoherenceScorer()
        report = scorer.score(journey_results)
    """

    def score(self, journey_results: List[Dict[str, Any]]) -> CoherenceReport:
        if not journey_results:
            return CoherenceReport(
                overall_coherence_score=0.0,
                narrative="No journeys to analyze.",
            )

        drop_offs = [jr for jr in journey_results if not jr.get("completed_flow")]
        completers = [jr for jr in journey_results if jr.get("completed_flow")]

        h1_passes: List[float] = []
        h3_passes: List[float] = []
        incoherent_ids: List[str] = []

        # H1 + H3: per-journey checks
        for jr in journey_results:
            pid = jr.get("persona_uuid", "unknown")
            decisions = jr.get("decisions", [])
            completed = jr.get("completed_flow", False)

            h1 = self._check_trust_monotonicity(decisions, completed)
            h3 = self._check_emotional_direction(decisions, completed)

            h1_passes.append(h1)
            h3_passes.append(h3)

            if h1 < 0.5 and h3 < 0.5:
                incoherent_ids.append(pid)

        # H2: aggregate friction-per-screen check
        h2_rate, mean_friction_drop, mean_friction_complete = self._check_friction_accumulation(
            drop_offs, completers
        )

        # H4: archetype differentiation
        h4_score, arch_diff_score = self._check_archetype_differentiation(journey_results)

        h1_rate = sum(h1_passes) / len(h1_passes) if h1_passes else 0.5
        h3_rate = sum(h3_passes) / len(h3_passes) if h3_passes else 0.5

        overall = (
            _H1_WEIGHT * h1_rate
            + _H2_WEIGHT * h2_rate
            + _H3_WEIGHT * h3_rate
            + _H4_WEIGHT * h4_score
        )

        narrative = self._build_narrative(
            overall, h1_rate, h2_rate, h3_rate, h4_score,
            mean_friction_drop, mean_friction_complete,
            arch_diff_score, len(incoherent_ids), len(journey_results),
        )

        return CoherenceReport(
            overall_coherence_score=round(overall, 4),
            per_hypothesis_pass_rate={
                "h1_trust_monotonicity":      round(h1_rate, 4),
                "h2_friction_per_screen":     round(h2_rate, 4),
                "h3_emotional_direction":     round(h3_rate, 4),
                "h4_archetype_differentiation": round(h4_score, 4),
            },
            incoherent_journey_ids=incoherent_ids,
            num_journeys_analyzed=len(journey_results),
            num_drop_offs=len(drop_offs),
            num_completions=len(completers),
            mean_friction_per_screen_drop_offs=round(mean_friction_drop, 3),
            mean_friction_per_screen_completers=round(mean_friction_complete, 3),
            archetype_differentiation_score=round(arch_diff_score, 4),
            narrative=narrative,
        )

    # ------------------------------------------------------------------
    # H1: Trust trend slope before drop-off
    # ------------------------------------------------------------------

    def _check_trust_monotonicity(
        self,
        decisions: List[Dict[str, Any]],
        completed: bool,
    ) -> float:
        """
        Returns a [0, 1] coherence score for trust trend.

        Completers always pass (1.0) — trust can fluctuate across screens.
        For drop-offs: examine the linear slope of the last min(TAIL_LEN, N)
        trust scores. Non-positive slope = coherent (trust declining or flat
        before exit). Positive slope = incoherent (trust rising before exit).

        Returns a soft score rather than binary:
          slope < 0:   1.0 (clearly declining — highly coherent)
          slope == 0:  0.8 (flat — borderline coherent)
          slope < 0.5: 0.6 (mildly rising — partial credit)
          slope >= 0.5: 0.0 (strongly rising — incoherent exit)
        """
        if completed:
            return 1.0  # completers always pass H1

        trust_scores = [
            float(d["trust_score"])
            for d in decisions
            if d.get("trust_score") is not None
        ]
        if len(trust_scores) < 2:
            return 1.0  # insufficient data — benefit of the doubt

        tail = trust_scores[-min(_TRUST_TAIL_LEN, len(trust_scores)):]
        if len(tail) < 2:
            return 1.0

        # Linear slope using least-squares
        n = len(tail)
        x_mean = (n - 1) / 2.0
        y_mean = mean(tail)
        slope_num = sum((i - x_mean) * (tail[i] - y_mean) for i in range(n))
        slope_den = sum((i - x_mean) ** 2 for i in range(n))
        slope = slope_num / slope_den if slope_den > 1e-9 else 0.0

        # Map slope to coherence score
        if slope <= 0.0:
            return 1.0
        if slope < 0.5:
            return max(0.0, 0.8 - slope * 1.6)   # 0.8 → 0 as slope 0→0.5
        return 0.0

    # ------------------------------------------------------------------
    # H2: Friction accumulation per screen visited
    # ------------------------------------------------------------------

    def _check_friction_accumulation(
        self,
        drop_offs: List[Dict[str, Any]],
        completers: List[Dict[str, Any]],
    ) -> Tuple[float, float, float]:
        """
        Drop-offs should accumulate more friction per screen than completers.
        Returns (h2_score [0,1], mean_drop_friction_per_screen, mean_complete_friction_per_screen).

        Normalization: total friction / screens_visited prevents completers
        (who visit more screens) from trivially accumulating more total friction.

        h2_score is a soft ratio rather than binary:
          drop_rate >= complete_rate     → 1.0 (fully coherent)
          drop_rate >= 0.8×complete_rate → 0.7 (minor coherence gap)
          drop_rate >= 0.6×complete_rate → 0.4
          drop_rate < 0.6×complete_rate  → 0.0 (incoherent)
        """
        def _per_screen_friction(journeys: List[Dict[str, Any]]) -> float:
            if not journeys:
                return 0.0
            rates = []
            for jr in journeys:
                decisions = jr.get("decisions", [])
                screens = len(decisions)
                if screens == 0:
                    continue
                total = sum(len(d.get("friction_points", [])) for d in decisions)
                rates.append(total / screens)
            return mean(rates) if rates else 0.0

        mean_drop = _per_screen_friction(drop_offs)
        mean_complete = _per_screen_friction(completers)

        if not completers:
            return 1.0, mean_drop, mean_complete

        if mean_complete < 1e-9:
            # Completers had zero friction → any drop-off friction is coherent
            return 1.0, mean_drop, mean_complete

        ratio = mean_drop / mean_complete
        if ratio >= 1.0:
            score = 1.0
        elif ratio >= 0.8:
            score = 0.7
        elif ratio >= 0.6:
            score = 0.4
        else:
            score = 0.0

        return score, mean_drop, mean_complete

    # ------------------------------------------------------------------
    # H3: Emotional state direction consistency
    # ------------------------------------------------------------------

    def _check_emotional_direction(
        self,
        decisions: List[Dict[str, Any]],
        completed: bool,
    ) -> float:
        """
        Drop-offs should end in a negative/neutral emotional state.
        Completers should end in a positive/neutral state.
        Returns 1.0 (coherent), 0.5 (neutral/unknown), 0.0 (incoherent).
        """
        if not decisions:
            return 1.0

        final_state = decisions[-1].get("emotional_state", "").lower().strip()
        # Normalise multi-word states (e.g., "cautiously optimistic" → "optimistic")
        final_word = final_state.split()[-1] if final_state else ""

        if completed:
            if final_word in _NEGATIVE_STATES:
                return 0.0   # incoherent: positive completion, negative exit state
            if final_word in _POSITIVE_STATES:
                return 1.0
            return 0.8       # neutral/unknown — soft pass for completers
        else:
            if final_word in _POSITIVE_STATES:
                return 0.0   # incoherent: dropped off feeling great
            if final_word in _NEGATIVE_STATES:
                return 1.0
            return 0.8       # neutral/unknown — soft pass for drop-offs too

    # ------------------------------------------------------------------
    # H4: Archetype differentiation — NEW
    # ------------------------------------------------------------------

    def _check_archetype_differentiation(
        self,
        journey_results: List[Dict[str, Any]],
    ) -> Tuple[float, float]:
        """
        Coherent simulation: different behavioral archetypes should make
        DIFFERENT decisions at friction-heavy nodes. If every archetype
        drops off at the same rate regardless of their profile, the simulation
        is treating all personas identically — a fidelity failure.

        Signal: coefficient of variation (CoV = std / mean) of per-archetype
        drop-off rates across the top-3 highest-friction nodes (nodes with
        the highest overall drop-off rate in this simulation batch).

        Returns (h4_score [0,1], raw_differentiation_score [0,1]).

        h4_score:
          CoV >= 0.5  → 1.0 (strong differentiation)
          CoV >= 0.3  → 0.7
          CoV >= 0.1  → 0.4
          CoV < 0.1   → 0.1 (near-identical behavior across archetypes)

        Falls back to 0.5 when fewer than 2 archetypes have enough personas.
        """
        # Group by archetype
        by_arch: Dict[str, List[Dict]] = defaultdict(list)
        for jr in journey_results:
            arch = (
                jr.get("persona", {}).get("behavioral_archetype", "")
                or jr.get("behavioral_archetype", "")
                or "Unknown"
            )
            by_arch[arch].append(jr)

        eligible = {a: jrs for a, jrs in by_arch.items() if len(jrs) >= _H4_MIN_PER_ARCHETYPE}

        if len(eligible) < 2:
            # Can't measure differentiation with < 2 archetypes
            return 0.5, 0.5

        # Find per-node overall drop-off rate to identify top friction nodes
        node_drops: Dict[str, List[float]] = defaultdict(list)
        for jr in journey_results:
            for dec in jr.get("decisions", []):
                nid = dec.get("node_id", "")
                if nid:
                    dropped = "DROP_OFF" in dec.get("decision_outcome", "")
                    node_drops[nid].append(1.0 if dropped else 0.0)

        node_mean_drop = {
            nid: mean(vals)
            for nid, vals in node_drops.items()
            if len(vals) >= 3
        }

        if not node_mean_drop:
            return 0.5, 0.5

        # Top-N highest-friction nodes
        top_nodes = sorted(
            node_mean_drop, key=lambda n: node_mean_drop[n], reverse=True
        )[:_H4_FRICTION_NODES]

        # Per-archetype drop rate at each top node
        cov_values: List[float] = []
        for node_id in top_nodes:
            arch_rates: List[float] = []
            for arch, jrs in eligible.items():
                outcomes = []
                for jr in jrs:
                    for dec in jr.get("decisions", []):
                        if dec.get("node_id") == node_id:
                            outcomes.append(1.0 if "DROP_OFF" in dec.get("decision_outcome", "") else 0.0)
                if outcomes:
                    arch_rates.append(mean(outcomes))

            if len(arch_rates) >= 2:
                node_mean = mean(arch_rates)
                if node_mean > 1e-6:
                    cov = (stdev(arch_rates) / node_mean) if len(arch_rates) > 1 else 0.0
                    cov_values.append(cov)

        if not cov_values:
            return 0.5, 0.5

        mean_cov = mean(cov_values)

        # Map CoV to h4_score
        if mean_cov >= 0.5:
            h4_score = 1.0
        elif mean_cov >= 0.3:
            h4_score = 0.7
        elif mean_cov >= 0.1:
            h4_score = 0.4
        else:
            h4_score = 0.1

        diff_score = min(1.0, mean_cov * 2.0)  # normalised to [0,1] with CoV=0.5 → 1.0
        return h4_score, diff_score

    # ------------------------------------------------------------------
    # Narrative
    # ------------------------------------------------------------------

    def _build_narrative(
        self,
        overall: float,
        h1_rate: float,
        h2_rate: float,
        h3_rate: float,
        h4_score: float,
        mean_friction_drop: float,
        mean_friction_complete: float,
        arch_diff_score: float,
        num_incoherent: int,
        total: int,
    ) -> str:
        grade = (
            "excellent" if overall >= 0.85 else
            "good"      if overall >= 0.70 else
            "moderate"  if overall >= 0.55 else
            "poor"
        )
        parts = [f"Intra-trajectory coherence: {overall:.0%} ({grade})."]

        if h1_rate < 0.70:
            parts.append(
                f"H1 (trust trend): {h1_rate:.0%} — "
                f"{1 - h1_rate:.0%} of drop-off journeys show rising trust before exit. "
                "LLM may be generating incoherent exit decisions."
            )
        else:
            parts.append(f"H1 (trust trend): {h1_rate:.0%} — trust trends correctly predict exits.")

        if h2_rate < 0.7:
            parts.append(
                f"H2 (friction/screen): {h2_rate:.0%} — completers accumulate "
                f"{mean_friction_complete:.2f} friction pts/screen vs "
                f"{mean_friction_drop:.2f} for drop-offs. "
                "Friction signals are not driving drop-off decisions correctly."
            )
        else:
            parts.append(
                f"H2 (friction/screen): {h2_rate:.0%} — drop-offs show "
                f"{mean_friction_drop:.2f} pts/screen vs {mean_friction_complete:.2f} for completers."
            )

        if h3_rate < 0.70:
            parts.append(
                f"H3 (emotional direction): {h3_rate:.0%} — "
                f"{1 - h3_rate:.0%} of journeys ended with incongruent emotional states."
            )
        else:
            parts.append(
                f"H3 (emotional direction): {h3_rate:.0%} — "
                "emotional exits and completions are directionally consistent."
            )

        if h4_score < 0.4:
            parts.append(
                f"H4 (archetype differentiation): {h4_score:.0%} — "
                f"archetypes behave nearly identically (CoV={arch_diff_score:.2f}). "
                "Simulation may lack segment-level diversity. "
                "Consider running more varied personas or checking persona hydration."
            )
        elif h4_score < 0.7:
            parts.append(f"H4 (archetype differentiation): {h4_score:.0%} — moderate differentiation.")
        else:
            parts.append(
                f"H4 (archetype differentiation): {h4_score:.0%} — "
                "archetypes make meaningfully different decisions at friction nodes."
            )

        if num_incoherent > 0:
            pct = num_incoherent / total * 100
            parts.append(f"{num_incoherent}/{total} journeys ({pct:.0f}%) failed 2+ coherence checks.")

        return " ".join(parts)


# Singleton
coherence_scorer = IntraTrajectoryCoherenceScorer()
