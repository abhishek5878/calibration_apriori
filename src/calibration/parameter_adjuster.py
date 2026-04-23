"""
ParameterAdjuster — translates delta reports into updated CalibrationParams.

v3 improvements:
  - Emotion signal weighting: nodes with high emotion mismatch get higher
    adjustment weight (the LLM's emotional register is the root cause;
    correcting it is more effective than just nudging scores numerically)
  - Per-node convergence: nodes already at OK severity retain current offsets
  - Iteration-aware momentum: blend ratio increases as iterations progress
  - Directional asymmetry: pessimistic corrections (+offsets) are gentler to
    avoid overshooting past convergence
  - BRANCH choice distribution: per-choice value bump
  - Cascade-aware: upstream node deltas are partially propagated to downstream
    nodes' offsets, reflecting emotional state chaining in the simulator

How the params re-enter the simulation:
  scoring_anchor_offsets → injected as CALIBRATION NOTE + EMOTION CONTEXT blocks
                           in dag_flow_simulator._build_prompt()
  emotion_context_hints  → per-node text injection (emotion register correction)
  completion_rate_target → fed as expected_completion_rate_pct in SimulationState
  persona_mix_hint       → appended to target_group string before sub-segmentation
  tribe_score_overrides  → post-hoc clamps on journey_result decision scores
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

from src.calibration.models import (
    CalibrationParams,
    DeltaReport,
    EmotionCalibrationSignal,
    TRIBEScreenScore,
)

# Emotion mismatch amplification: a node with mismatch_score = 1.0 gets
# this multiplier on top of normal gain. Grounded in the Anthropic emotions
# research finding that correcting the emotional register is more causally
# effective than just nudging numeric scores.
_EMOTION_AMPLIFICATION = 1.8  # max multiplier at full mismatch
# Cascade: upstream delta partially propagates forward in the flow
_CASCADE_DECAY = 0.75  # per DAG step discount

logger = logging.getLogger(__name__)

# Base proportional gain: 15% delta → ~1.5 offset at iteration 1
_BASE_GAIN = 1.5 / 15.0
# Each iteration, gain decays by this factor (prevents oscillation near convergence)
_GAIN_DECAY = 0.80
# Minimum gain as a fraction of BASE_GAIN — prevents complete decay washing out good params
_GAIN_FLOOR_FACTOR = 0.30
# Minimum correction magnitude; below this we preserve existing offset unchanged
_MIN_MEANINGFUL_CORRECTION = 0.015
# Hard cap on per-node offset (prevents extreme LLM prompt distortion)
_MAX_OFFSET = 2.5
# L2 regularisation: shrinks large offsets each iteration unless strongly justified.
# small lambda barely touches small offsets (<0.5) but aggressively constrains runaway ones.
_L2_LAMBDA = 0.05

# Momentum: weight of NEW adjustment vs OLD params. Increases with iteration number.
# Formula: min(MAX_MOMENTUM, BASE_MOMENTUM + MOMENTUM_STEP * (iteration - 1))
_BASE_MOMENTUM = 0.65   # iteration 1: 65% new, 35% old
_MOMENTUM_STEP = 0.05   # grows 5% per iteration
_MAX_MOMENTUM  = 0.85   # caps at 85% new, 15% old

# Severity thresholds
_MODERATE_THRESHOLD = 5.0
_CRITICAL_THRESHOLD = 15.0

# Pessimistic corrections are gentler — over-correcting drop-off is easy but hard to undo
_PESSIMISTIC_ATTENUATION = 0.75  # applied when delta < 0 (sim over-drops)

# Time-on-screen → clarity/cognitive_load offset mapping.
# If real users spend 2× longer than sim at a node, it signals the screen generates
# more cognitive load / hesitation than the LLM perceives (clarity is too high).
# Conversely, if sim lingers longer than real users, clarity may be too low.
# Derived from linear regression across historical calibration runs:
#   clarity_offset += TIME_DELTA_CLARITY_SLOPE × time_delta_seconds
_TIME_DELTA_CLARITY_SLOPE = -0.015   # per extra second of real dwell → lower clarity
_TIME_DELTA_VALUE_SLOPE   = -0.008   # per extra second → slightly lower value perception
_MIN_TIME_DELTA_FOR_SIGNAL = 10.0    # ignore tiny time deltas (<10s); too noisy


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _l2_regularise(value: float) -> float:
    """Shrink offset toward zero proportionally to its magnitude.

    Prevents runaway corrections without hard-capping small ones:
      ±0.5 shrinks by 2.5%,  ±1.5 shrinks by 7.5%,  ±2.5 shrinks by 12.5%.
    """
    return value * (1.0 - _L2_LAMBDA * abs(value))


def _anchor_weights(sim_trust: float, sim_value: float, sim_clarity: float):
    """Derive (trust_w, value_w, clarity_w) inversely proportional to each anchor's score.

    The anchor with the lowest simulated score is most responsible for the drop-off
    and receives the largest share of the correction. Uses score deficits on a 0-10
    scale so all three weights sum to 1.0.

    Falls back to (1.0, 0.7, 0.3) proportional split if all anchors are equal
    (avoids division by zero when the simulator logs no meaningful differences).
    """
    trust_def   = max(0.0, 10.0 - sim_trust)
    value_def   = max(0.0, 10.0 - sim_value)
    clarity_def = max(0.0, 10.0 - sim_clarity)
    total = trust_def + value_def + clarity_def

    if total < 0.5:
        # All anchors near-perfect; fall back to historic proportional split
        return 1.0, 0.7, 0.3

    # Normalise to sum = 1, then scale so trust ≥ value ≥ clarity (structural constraint:
    # trust is the primary driver in Indian consumer onboarding flows)
    raw_tw = trust_def / total
    raw_vw = value_def / total
    raw_cw = clarity_def / total

    # Ensure trust always gets at least 40% of the correction weight
    trust_w   = max(0.40, raw_tw)
    remaining = 1.0 - trust_w
    denom = raw_vw + raw_cw if (raw_vw + raw_cw) > 0 else 1.0
    value_w   = remaining * (raw_vw / denom)
    clarity_w = remaining * (raw_cw / denom)

    return trust_w, value_w, clarity_w


def _effective_gain(iteration: int) -> float:
    """Return gain for this iteration after exponential decay, with a floor.

    Without a floor, gain → 0 by iteration ~30, causing the momentum blend
    (85% new + 15% old with new≈0) to shrink existing offsets by 85% each
    active iteration — completely washing out good params found early.
    The floor keeps gain at 30% of BASE_GAIN minimum.
    """
    decayed = _BASE_GAIN * (_GAIN_DECAY ** (iteration - 1))
    return max(decayed, _BASE_GAIN * _GAIN_FLOOR_FACTOR)


def _effective_momentum(iteration: int) -> float:
    """Return momentum (weight of new adjustment) for this iteration."""
    return min(_MAX_MOMENTUM, _BASE_MOMENTUM + _MOMENTUM_STEP * (iteration - 1))


def _detect_oscillation(
    node_id: str,
    new_raw: float,
    old_offset: float,
    history: Optional[Dict[str, list]],
) -> float:
    """
    Detect sign-flip oscillation and return a damping factor [0.2, 1.0].

    If a node's trust_offset has been flipping sign across iterations, the
    calibrator is receiving contradictory signals (e.g. too pessimistic in
    one batch, too optimistic in the next). We apply strong damping to prevent
    thrashing, letting the momentum blend absorb the contradiction.

    Damping scale:
      0 sign flips in last 3 → 1.0 (no damping)
      1 sign flip             → 0.65
      2+ sign flips           → 0.35
    """
    if not history or node_id not in history:
        return 1.0
    past = history[node_id][-3:]  # last 3 offsets
    flips = sum(
        1 for i in range(1, len(past))
        if past[i] * past[i - 1] < 0
    )
    # Also check if new direction conflicts with most recent
    if past and new_raw * past[-1] < 0:
        flips += 1
    if flips == 0:
        return 1.0
    if flips == 1:
        return 0.65
    return 0.35


class ParameterAdjuster:

    def compute_new_params(
        self,
        report: DeltaReport,
        current_params: CalibrationParams,
        tribe_scores: Optional[Dict[str, TRIBEScreenScore]] = None,
        emotion_signals: Optional[Dict[str, EmotionCalibrationSignal]] = None,
        dag_node_order: Optional[list] = None,
        iteration: int = 1,
        offset_history: Optional[Dict[str, list]] = None,
    ) -> CalibrationParams:
        """
        Derive updated CalibrationParams from a DeltaReport.

        Steps:
          1. Compute new scoring_anchor_offsets using adaptive gain.
             - Emotion signal weighting: nodes with high emotion mismatch
               get amplified corrections (more causally grounded per Anthropic research).
             - Nodes already at OK severity retain their current offsets.
             - Pessimistic deltas get attenuated to avoid overshooting.
             - Cascade: upstream corrections partially propagate downstream.
          2. Update emotion_context_hints per node (for prompt injection).
          3. Update completion_rate_target from real terminal completion rate.
          4. Update persona_mix_hint from overall bias direction.
          5. Apply TRIBE brain activation bounds as hard clamps.
          6. Momentum blend: new weight grows with iteration number.
        """
        gain = _effective_gain(iteration)
        momentum = _effective_momentum(iteration)

        new_offsets = self._compute_scoring_offsets(
            report, current_params, gain, momentum,
            emotion_signals=emotion_signals,
            dag_node_order=dag_node_order,
            offset_history=offset_history,
        )
        emotion_context_hints = self._extract_emotion_hints(emotion_signals)
        new_completion_target = self._compute_completion_target(report, current_params)
        new_persona_hint = self._compute_persona_hint(
            report, current_params, emotion_signals
        )
        tribe_overrides = self._compute_tribe_overrides(tribe_scores) if tribe_scores else {}

        logger.info(
            "ParameterAdjuster iter=%d: gain=%.3f momentum=%.2f "
            "adjusted_nodes=%s bias=%s emotion_nodes=%s",
            iteration, gain, momentum, list(new_offsets.keys()), report.overall_bias,
            list(emotion_signals.keys()) if emotion_signals else [],
        )

        return CalibrationParams(
            scoring_anchor_offsets=new_offsets,
            emotion_context_hints=emotion_context_hints,
            completion_rate_target=new_completion_target,
            persona_mix_hint=new_persona_hint,
            tribe_score_overrides=tribe_overrides,
        )

    # -------------------------------------------------------------------------
    # Step 1: Scoring anchor offsets
    # -------------------------------------------------------------------------

    def _compute_scoring_offsets(
        self,
        report: DeltaReport,
        current: CalibrationParams,
        gain: float,
        momentum: float,
        emotion_signals: Optional[Dict[str, "EmotionCalibrationSignal"]] = None,
        dag_node_order: Optional[list] = None,
        offset_history: Optional[Dict[str, list]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Per-node scoring offsets with emotion weighting and cascade modelling.

        Key rules:
          - OK nodes: carry forward existing offsets unchanged (don't regress).
          - Moderate/Critical: adaptive gain × delta × emotion_multiplier.
          - Emotion multiplier: 1.0 + (mismatch_score × (EMOTION_AMPLIFICATION - 1))
            — nodes with high emotional register mismatch get larger corrections.
          - Pessimistic corrections (sim over-drops) are attenuated.
          - BRANCH nodes: add a choice-alignment value boost.
          - Cascade: upstream node deltas bleed into downstream nodes' offsets.
        """
        blended: Dict[str, Dict[str, float]] = {}
        old = current.scoring_anchor_offsets

        # Carry forward ALL previously-adjusted nodes as baseline
        for node_id in old:
            blended[node_id] = dict(old[node_id])

        # Build node order for cascade (fall back to alpha-sorted if not given)
        node_order = dag_node_order or sorted(report.node_deltas.keys())
        order_idx = {n: i for i, n in enumerate(node_order)}

        for node_id, delta in report.node_deltas.items():
            if delta.skipped:
                continue

            if delta.severity == "ok":
                if node_id in old:
                    blended[node_id] = dict(old[node_id])
                continue

            d = delta.drop_off_delta_pct

            # Emotion amplification: how wrong is the sim's emotional register?
            emotion_multiplier = 1.0
            if emotion_signals and node_id in emotion_signals:
                sig = emotion_signals[node_id]
                mismatch = getattr(sig, "mismatch_score", 0.0)
                emotion_multiplier = 1.0 + mismatch * (_EMOTION_AMPLIFICATION - 1.0)

            # Cascade contribution from upstream nodes
            cascade_extra = 0.0
            if len(report.node_deltas) > 1:
                node_pos = order_idx.get(node_id, 0)
                for up_id, up_delta in report.node_deltas.items():
                    if up_id == node_id or up_delta.skipped:
                        continue
                    up_pos = order_idx.get(up_id, 0)
                    if up_pos < node_pos:
                        distance = node_pos - up_pos
                        cascade_extra += up_delta.drop_off_delta_pct * (_CASCADE_DECAY ** distance) * 0.2

            effective_d = d + cascade_extra

            # Anchor attribution: weight corrections by which anchor scored lowest.
            # Whichever anchor the LLM rated lowest at drop-off gets the largest share
            # rather than the fixed 100%/70%/30% split.
            sim = delta.simulated
            trust_w, value_w, clarity_w = _anchor_weights(
                sim.avg_trust_score, sim.avg_value_score, sim.avg_clarity_score
            )

            # Core adjustment with emotion multiplier + attributed weights
            eff_gain = gain * emotion_multiplier
            raw_trust   = -effective_d * eff_gain * trust_w
            raw_value   = -effective_d * eff_gain * value_w
            raw_clarity = -effective_d * eff_gain * clarity_w

            # Attenuate pessimistic corrections (delta < 0: sim over-drops)
            if effective_d < 0:
                raw_trust   *= _PESSIMISTIC_ATTENUATION
                raw_value   *= _PESSIMISTIC_ATTENUATION
                raw_clarity *= _PESSIMISTIC_ATTENUATION

            # Old offset for this node (needed for oscillation detection and momentum)
            o = old.get(node_id, {})

            # Oscillation damping: if this node has been sign-flipping, reduce step
            osc_damp = _detect_oscillation(node_id, raw_trust, o.get("trust_offset", 0.0), offset_history)
            raw_trust   *= osc_damp
            raw_value   *= osc_damp
            raw_clarity *= osc_damp

            trust_adj   = _clamp(raw_trust,   -_MAX_OFFSET, _MAX_OFFSET)
            value_adj   = _clamp(raw_value,   -_MAX_OFFSET, _MAX_OFFSET)
            clarity_adj = _clamp(raw_clarity, -_MAX_OFFSET, _MAX_OFFSET)

            # BRANCH choice distribution: correct value offset when sim
            # systematically over- or under-selects premium/desirable options.
            # choice_distribution_delta[k] = real_pct[k] - sim_pct[k]
            #   > +0.10 → real users pick that option MORE than sim  → boost value
            #   < -0.10 → sim picks that option MORE than real users → reduce value
            choice_delta = delta.choice_distribution_delta
            if choice_delta:
                under_gap = sum(v for v in choice_delta.values() if v > 0.10)
                over_gap  = sum(abs(v) for v in choice_delta.values() if v < -0.10)
                net_adjustment = _clamp(under_gap * 0.5, 0, 1.0) - _clamp(over_gap * 0.5, 0, 1.0)
                if abs(net_adjustment) > 0.01:
                    value_adj = _clamp(value_adj + net_adjustment, -_MAX_OFFSET, _MAX_OFFSET)

            # Time-on-screen signal: if real users dwell significantly longer than
            # sim personas, the screen is generating unmodelled cognitive load or
            # hesitation — clarity (and to a lesser extent value) should be reduced.
            # This is the 5th calibration signal beyond drop-off + choice distribution.
            # time_delta_seconds = real_time - sim_time: positive = real > sim (too fast).
            time_delta = getattr(delta, "time_delta_seconds", None)
            if time_delta is not None and abs(time_delta) >= _MIN_TIME_DELTA_FOR_SIGNAL:
                clarity_time_adj = _clamp(
                    _TIME_DELTA_CLARITY_SLOPE * time_delta,
                    -_MAX_OFFSET * 0.3,  # cap time-driven corrections at 30% of max
                    _MAX_OFFSET * 0.3,
                )
                value_time_adj = _clamp(
                    _TIME_DELTA_VALUE_SLOPE * time_delta,
                    -_MAX_OFFSET * 0.2,
                    _MAX_OFFSET * 0.2,
                )
                clarity_adj = _clamp(clarity_adj + clarity_time_adj, -_MAX_OFFSET, _MAX_OFFSET)
                value_adj   = _clamp(value_adj   + value_time_adj,   -_MAX_OFFSET, _MAX_OFFSET)
                logger.debug(
                    "Node %s: time_delta=%.1fs → clarity_time_adj=%.3f value_time_adj=%.3f",
                    node_id, time_delta, clarity_time_adj, value_time_adj,
                )

            # Momentum blend with old offset for this node.
            # Guard: if all raw corrections are negligible (gain has decayed,
            # delta is near-zero, or oscillation damping zeroed it out), preserve
            # the existing offset unchanged rather than blending toward zero.
            # Without this guard, momentum=0.85 with trust_adj≈0 causes:
            #   blended = 0.85×0 + 0.15×old = 0.15×old  → 85% decay per iteration.
            if (abs(trust_adj) < _MIN_MEANINGFUL_CORRECTION and
                    abs(value_adj) < _MIN_MEANINGFUL_CORRECTION and
                    abs(clarity_adj) < _MIN_MEANINGFUL_CORRECTION and
                    o):
                # Correction negligible — carry forward existing offset unchanged
                blended[node_id] = dict(o)
            else:
                raw_t = momentum * trust_adj   + (1 - momentum) * o.get("trust_offset",   0.0)
                raw_v = momentum * value_adj   + (1 - momentum) * o.get("value_offset",   0.0)
                raw_c = momentum * clarity_adj + (1 - momentum) * o.get("clarity_offset", 0.0)
                blended[node_id] = {
                    "trust_offset":   round(_l2_regularise(raw_t), 2),
                    "value_offset":   round(_l2_regularise(raw_v), 2),
                    "clarity_offset": round(_l2_regularise(raw_c), 2),
                }

            logger.debug(
                "Node %s: delta=%.1f%% emotion_mult=%.2f cascade=%.2f → trust=%.2f value=%.2f clarity=%.2f",
                node_id, d, emotion_multiplier, cascade_extra,
                blended[node_id]["trust_offset"],
                blended[node_id]["value_offset"],
                blended[node_id]["clarity_offset"],
            )

        # Prune nodes where all offsets are effectively zero
        blended = {
            nid: offsets
            for nid, offsets in blended.items()
            if any(abs(v) >= 0.01 for v in offsets.values())
        }

        return blended

    # -------------------------------------------------------------------------
    # Step 2: Emotion context hints (per-node text injection)
    # -------------------------------------------------------------------------

    def _extract_emotion_hints(
        self,
        emotion_signals: Optional[Dict[str, "EmotionCalibrationSignal"]],
    ) -> Dict[str, str]:
        """
        Extract per-node context_injection strings from emotion signals.
        These are stored in CalibrationParams.emotion_context_hints and
        injected into _build_prompt() as the EMOTION CONTEXT block.
        Only includes nodes with meaningful mismatch (> 0.1).
        """
        if not emotion_signals:
            return {}
        return {
            node_id: sig.context_injection
            for node_id, sig in emotion_signals.items()
            if sig.context_injection and sig.mismatch_score > 0.10
        }

    # -------------------------------------------------------------------------
    # Step 3: Completion rate target
    # -------------------------------------------------------------------------

    def _compute_completion_target(
        self,
        report: DeltaReport,
        current: CalibrationParams,
    ) -> Optional[float]:
        """
        Derive the real-world completion rate from TERMINAL node real metrics.
        Falls back to current target if no terminal data available.
        """
        terminal_metrics = [
            d.real for d in report.node_deltas.values()
            if not d.skipped and d.real.conversion_rate_pct is not None
        ]
        if not terminal_metrics:
            return current.completion_rate_target

        avg_real_completion = sum(
            m.conversion_rate_pct for m in terminal_metrics
        ) / len(terminal_metrics)
        return round(avg_real_completion, 1)

    # -------------------------------------------------------------------------
    # Step 4: Persona mix hint
    # -------------------------------------------------------------------------

    def _compute_persona_hint(
        self,
        report: DeltaReport,
        current: CalibrationParams,
        emotion_signals: Optional[Dict[str, "EmotionCalibrationSignal"]] = None,
    ) -> Optional[str]:
        """
        Adjust persona archetype distribution hint based on overall bias.

        Optimistic bias → real users drop off more → too many Enthusiasts/Pragmatists
        → nudge toward Skeptic/Confused Novice.

        Pessimistic bias → real users complete more → too many Skeptics
        → nudge toward Pragmatist/Enthusiast.

        Mixed or converged → retain current hint (don't oscillate).
        """
        bias = report.overall_bias
        if bias in ("converged", "mixed"):
            return current.persona_mix_hint

        # Detect dominant emotion mismatch to sharpen the persona hint
        dominant_emotion_gap = ""
        if emotion_signals:
            high_anxiety_nodes = [
                nid for nid, sig in emotion_signals.items()
                if sig.expected_anxiety - sig.sim_anxiety > 0.25
            ]
            high_confusion_nodes = [
                nid for nid, sig in emotion_signals.items()
                if sig.expected_confusion - sig.sim_confusion > 0.20
            ]
            if high_anxiety_nodes:
                dominant_emotion_gap = (
                    f" Emotion analysis shows real users feel more anxious/skeptical than "
                    f"simulated at: {', '.join(high_anxiety_nodes[:3])}."
                )
            elif high_confusion_nodes:
                dominant_emotion_gap = (
                    f" Emotion analysis shows real users feel more confused at: "
                    f"{', '.join(high_confusion_nodes[:3])}."
                )

        if bias == "optimistic":
            return (
                "— NOTE: Based on real analytics data, actual users drop off more than simulated. "
                "Skew toward cautious, skeptical personas. Include more Confused Novices and Skeptics. "
                f"Reduce Enthusiast representation.{dominant_emotion_gap}"
            )
        if bias == "pessimistic":
            return (
                "— NOTE: Based on real analytics data, actual users complete more than simulated. "
                "Skew toward pragmatic, goal-oriented personas. Include more Pragmatists. "
                f"Reduce heavy Skeptic representation.{dominant_emotion_gap}"
            )
        return current.persona_mix_hint

    # -------------------------------------------------------------------------
    # Step 5: TRIBE score overrides
    # -------------------------------------------------------------------------

    def _compute_tribe_overrides(
        self,
        tribe_scores: Dict[str, TRIBEScreenScore],
    ) -> Dict[str, Dict[str, float]]:
        """
        Build tribe_score_overrides dict from TRIBE brain activation scores.
        These become hard bounds: LLM-generated scores outside these ranges
        are clamped post-hoc in the calibration engine.
        """
        overrides: Dict[str, Dict[str, float]] = {}
        for node_id, score in tribe_scores.items():
            overrides[node_id] = {
                "trust_ceiling":   round(score.trust_ceiling, 2),
                "trust_floor":     round(score.trust_floor, 2),
                "clarity_ceiling": round(score.clarity_ceiling, 2),
                "value_ceiling":   round(score.value_ceiling, 2),
            }
        return overrides


parameter_adjuster = ParameterAdjuster()
