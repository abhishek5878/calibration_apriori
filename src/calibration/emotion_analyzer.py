"""
EmotionAnalyzer — extracts functional emotion profiles from journey_results
and generates calibration signals grounded in the Anthropic emotion circuits
research (transformer-circuits.pub/2026/emotions).

=== Research Grounding ===

Anthropic's work found that Claude has *functional* emotion representations
as linear features in its residual stream activations. These are NOT human
emotions — they are internal computational states that:

  1. Have clear dimensional structure: valence (positive/negative hedonic tone)
     and arousal (high/low activation energy)
  2. Are named states: comfort, anxiety, confusion, frustration, satisfaction,
     curiosity, overwhelm, skepticism, excitement
  3. Causally influence model outputs — steering these features changes behavior
     including decision-making, preferences, and how confidently the model acts

For our simulation, the `emotional_state` field in each journey decision IS
the model's self-reported access to these functional emotion features. By
analyzing the distribution of emotional states across personas at each node,
we can detect when the simulation's emotional register is miscalibrated
relative to what real-world analytics imply.

=== Calibration Signal ===

Key insight: Real drop-off rate encodes implied emotional register.
  - 30% drop-off at node X → real users are anxious/confused/uncertain there
  - 5% drop-off at node X → real users are comfortable/confident there

If the simulation reports "comfortable" but real users drop off at 30%, the
emotional register is wrong. We inject an EMOTION CONTEXT block into prompts
to correct this — telling the LLM what emotional state is authentic for this
screen, grounded in the real analytics signal.

This is more causally grounded than just adjusting trust scores by ±1.5:
it corrects the underlying emotional representation, which then produces
authentic trust/clarity/value scores AND authentic drop-off behavior.

=== TRIBE v2 Integration ===

TRIBE v2 (facebook/tribev2) predicts brain activation across the cortical
surface from screen stimuli. We use it to ground the emotion analysis in
neuroscience:

  vmPFC (ventromedial prefrontal cortex) → value_satisfaction ceiling
    High vmPFC activation = strong reward signal = users perceive high value
    Low vmPFC = the screen doesn't register as rewarding → low value perception

  Amygdala → anxiety_score bound
    High amygdala activation = fear/threat signal = low trust, likely drop-off
    Maps to: trust_ceiling = 10 * (1 - amygdala_activation)

  ACC (anterior cingulate cortex) → confusion_score signal
    High ACC = conflict monitoring = cognitive friction = confusion/uncertainty
    Maps to: clarity_ceiling = 10 * (1 - 0.7 * acc_activation)

  dlPFC (dorsolateral prefrontal cortex) → deliberation
    High dlPFC = deliberate, controlled decision-making
    Low dlPFC = impulsive/emotional; screens that skip deliberation
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from src.calibration.models import EmotionCalibrationSignal, EmotionProfile

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Emotion taxonomy and dimensional mappings
# Based on the valence-arousal space described in the Anthropic emotions research
# ---------------------------------------------------------------------------

# Positive valence states (vmPFC-like: reward/comfort/anticipation)
_POSITIVE_STATES = {
    "excited", "satisfied", "comfortable", "confident", "curious",
    "enthusiastic", "optimistic", "hopeful", "relieved", "trusting",
    "engaged", "pleased", "interested",
}

# Negative valence states (amygdala-like: threat/aversion/discomfort)
_NEGATIVE_STATES = {
    "anxious", "skeptical", "frustrated", "worried", "fearful",
    "uncomfortable", "suspicious", "hesitant", "reluctant", "apprehensive",
    "disappointed", "concerned", "cautious", "alarmed", "guarded",
    "wary", "doubtful", "ambiguous",
}

# High-confusion states (ACC-like: conflict/uncertainty processing)
_CONFUSION_STATES = {
    "confused", "uncertain", "overwhelmed", "unsure", "lost",
    "puzzled", "perplexed", "ambivalent", "indecisive",
}

# Anxiety weights within negative states
_ANXIETY_WEIGHTS = {
    "anxious": 1.0, "worried": 0.9, "fearful": 0.9, "suspicious": 0.85,
    "alarmed": 0.85, "apprehensive": 0.8, "skeptical": 0.7, "hesitant": 0.6,
    "guarded": 0.6, "wary": 0.6, "uncomfortable": 0.55, "reluctant": 0.5,
    "cautious": 0.45, "concerned": 0.45, "doubtful": 0.5,
}

# Confusion weights (ACC proxy)
_CONFUSION_WEIGHTS = {
    "confused": 1.0, "overwhelmed": 0.9, "uncertain": 0.85,
    "unsure": 0.8, "lost": 0.8, "puzzled": 0.75, "perplexed": 0.75,
    "indecisive": 0.65, "ambivalent": 0.6,
}

# Value satisfaction weights (vmPFC proxy)
_VALUE_SAT_WEIGHTS = {
    "excited": 1.0, "enthusiastic": 0.95, "optimistic": 0.85,
    "hopeful": 0.8, "satisfied": 0.9, "comfortable": 0.75,
    "trusting": 0.7, "pleased": 0.7, "confident": 0.65,
    "engaged": 0.6, "curious": 0.55,
}

# Real drop-off rate → expected emotional profile
# Derived from: at what drop-off rate does anxiety/confusion dominate?
# 0–10% drop-off: mostly comfortable, some curiosity
# 10–25%: mixed, notable anxiety/uncertainty
# 25–50%: anxiety and confusion dominate
# 50%+: strong aversion/frustration
def _expected_anxiety_from_drop_off(drop_off_pct: float) -> float:
    """Map real drop-off rate → expected anxiety score [0, 1]."""
    if drop_off_pct <= 5:
        return 0.05
    elif drop_off_pct <= 15:
        return 0.15 + (drop_off_pct - 5) * 0.02     # 0.15 → 0.35
    elif drop_off_pct <= 30:
        return 0.35 + (drop_off_pct - 15) * 0.025   # 0.35 → 0.72
    elif drop_off_pct <= 60:
        return 0.72 + (drop_off_pct - 30) * 0.009   # 0.72 → 0.99
    else:
        return 1.0


def _expected_confusion_from_drop_off(drop_off_pct: float) -> float:
    """Map real drop-off rate → expected confusion score [0, 1]."""
    # Confusion builds more slowly than anxiety — peaks around 40-50% drop
    if drop_off_pct <= 5:
        return 0.03
    elif drop_off_pct <= 20:
        return 0.03 + (drop_off_pct - 5) * 0.018   # 0.03 → 0.30
    elif drop_off_pct <= 50:
        return 0.30 + (drop_off_pct - 20) * 0.020  # 0.30 → 0.90
    else:
        return min(1.0, 0.90 + (drop_off_pct - 50) * 0.005)


def _normalise_state_label(state: str) -> str:
    """
    Lowercase, strip punctuation, map multi-word phrases to canonical single-word states.

    LLMs often return multi-word emotional states like:
      "cautiously optimistic" → "optimistic"
      "mildly anxious"       → "anxious"
      "quite confused"       → "confused"
      "somewhat hesitant"    → "hesitant"
      "cautious,"            → "cautious"    (trailing comma artifact)

    Strategy:
      1. Strip all punctuation (including trailing commas)
      2. Check the whole phrase against known multi-word synonyms
      3. Check each word against known emotion taxonomy (right-to-left priority:
         "cautiously optimistic" → "optimistic" wins over "cautiously")
      4. Fall back to first word
    """
    import re
    # Strip punctuation entirely
    s = re.sub(r"[^a-z\s]", "", state.lower()).strip()
    if not s:
        return "neutral"

    # Explicit multi-word synonyms
    phrase_map = {
        "cautiously optimistic": "optimistic",
        "cautiously hopeful": "hopeful",
        "cautiously confident": "confident",
        "mildly anxious": "anxious",
        "slightly anxious": "anxious",
        "somewhat anxious": "anxious",
        "quite anxious": "anxious",
        "very confused": "confused",
        "fairly comfortable": "comfortable",
        "quite comfortable": "comfortable",
        "slightly hesitant": "hesitant",
        "somewhat hesitant": "hesitant",
        "feeling skeptical": "skeptical",
        "slightly skeptical": "skeptical",
        "worried about": "worried",
        "slightly concerned": "concerned",
        "mildly concerned": "concerned",
        "pleasantly surprised": "satisfied",
        "guardedly optimistic": "optimistic",
        "cautiously interested": "curious",
    }
    for phrase, canonical in phrase_map.items():
        if phrase in s:
            return canonical

    # Scan words right-to-left: the last emotion word dominates
    # ("cautiously optimistic" → "optimistic" beats "cautious")
    all_known = (
        set(_POSITIVE_STATES) | set(_NEGATIVE_STATES) | set(_CONFUSION_STATES)
        | set(_ANXIETY_WEIGHTS) | set(_CONFUSION_WEIGHTS) | set(_VALUE_SAT_WEIGHTS)
    )
    words = s.split()
    for word in reversed(words):
        if word in all_known:
            return word

    # Fallback: first word — try prefix/stem matching against known taxonomy
    first = words[0] if words else "neutral"
    # "cautiously" → "cautious", "hesitantly" → "hesitant", etc.
    for known in sorted(all_known, key=len, reverse=True):
        if first.startswith(known) or known.startswith(first):
            return known
    return first


# ---------------------------------------------------------------------------
# Main analyzer
# ---------------------------------------------------------------------------

class EmotionAnalyzer:

    def extract_profiles(
        self, journey_results: List[Dict[str, Any]]
    ) -> Dict[str, EmotionProfile]:
        """
        Extract per-node EmotionProfile from a list of journey_results.

        Mining strategy:
          - For each decision in each journey, pull `emotional_state` and `friction_points`
          - Aggregate per node_id across all personas
          - Compute dimensional scores from the state distribution
        """
        # node_id → list of (emotional_state, friction_points)
        node_data: Dict[str, List[Tuple[str, List[str]]]] = {}

        for jr in journey_results:
            for decision in jr.get("decisions", []):
                node_id = decision.get("node_id", "")
                if not node_id:
                    continue
                raw_state = decision.get("emotional_state", "neutral")
                friction = decision.get("friction_points", [])
                if node_id not in node_data:
                    node_data[node_id] = []
                node_data[node_id].append((raw_state, friction))

        profiles: Dict[str, EmotionProfile] = {}
        for node_id, entries in node_data.items():
            profiles[node_id] = self._compute_profile(node_id, entries)

        return profiles

    def _compute_profile(
        self, node_id: str, entries: List[Tuple[str, List[str]]]
    ) -> EmotionProfile:
        if not entries:
            return EmotionProfile(node_id=node_id)

        # State distribution
        state_counter: Counter = Counter()
        all_friction: List[str] = []

        for raw_state, friction in entries:
            label = _normalise_state_label(str(raw_state))
            state_counter[label] += 1
            all_friction.extend(friction or [])

        total = len(entries)
        dist = {s: round(c / total, 3) for s, c in state_counter.items()}

        # Dimensional scores
        anxiety = sum(
            dist.get(s, 0) * w
            for s, w in _ANXIETY_WEIGHTS.items()
        )
        confusion = sum(
            dist.get(s, 0) * w
            for s, w in _CONFUSION_WEIGHTS.items()
        )
        value_sat = sum(
            dist.get(s, 0) * w
            for s, w in _VALUE_SAT_WEIGHTS.items()
        )

        # Valence: fraction positive − fraction negative
        pos_frac = sum(dist.get(s, 0) for s in _POSITIVE_STATES)
        neg_frac = sum(dist.get(s, 0) for s in _NEGATIVE_STATES)
        valence = round(pos_frac - neg_frac, 3)

        # Arousal: high-energy states dominate
        high_arousal = {"excited", "anxious", "frustrated", "overwhelmed", "enthusiastic"}
        arousal = sum(dist.get(s, 0) for s in high_arousal)

        # Top friction themes (simple freq count of unique phrases)
        friction_counter: Counter = Counter(f.strip() for f in all_friction if f.strip())
        top_friction = [f for f, _ in friction_counter.most_common(5)]

        return EmotionProfile(
            node_id=node_id,
            state_distribution=dist,
            valence=round(valence, 3),
            arousal=round(min(1.0, arousal), 3),
            anxiety_score=round(min(1.0, anxiety), 3),
            confusion_score=round(min(1.0, confusion), 3),
            value_satisfaction=round(min(1.0, value_sat), 3),
            sample_size=total,
            top_friction_themes=top_friction,
        )

    def compute_signals(
        self,
        profiles: Dict[str, EmotionProfile],
        real_drop_off_rates: Dict[str, float],  # node_id → pct (0-100)
        tribe_scores: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, EmotionCalibrationSignal]:
        """
        Compare simulated emotion profile against real-analytics-implied profile.

        For each node with real data:
          1. Derive expected emotional register from real drop-off rate
          2. Compare to sim's measured emotion profile
          3. Compute mismatch score and generate context_injection block

        TRIBE integration: if tribe_scores present, override expected anxiety/
        confusion with neuroscience-derived bounds (amygdala/ACC activations).
        """
        signals: Dict[str, EmotionCalibrationSignal] = {}

        for node_id, real_drop_off in real_drop_off_rates.items():
            profile = profiles.get(node_id)
            if profile is None or profile.sample_size == 0:
                continue

            expected_anxiety = _expected_anxiety_from_drop_off(real_drop_off)
            expected_confusion = _expected_confusion_from_drop_off(real_drop_off)

            # TRIBE override: amygdala → anxiety bound, ACC → confusion bound
            if tribe_scores and node_id in tribe_scores:
                ts = tribe_scores[node_id]
                if hasattr(ts, "amygdala_activation"):
                    # High amygdala activation = real neuroscience threat signal
                    expected_anxiety = max(expected_anxiety, ts.amygdala_activation)
                if hasattr(ts, "acc_activation"):
                    expected_confusion = max(expected_confusion, ts.acc_activation * 0.8)

            # Mismatch: how wrong is the sim's emotional register?
            anxiety_gap = expected_anxiety - profile.anxiety_score   # positive = sim under-anxious
            confusion_gap = expected_confusion - profile.confusion_score
            mismatch = (abs(anxiety_gap) + abs(confusion_gap)) / 2.0

            context_block = self._build_context_injection(
                node_id, profile, expected_anxiety, expected_confusion,
                anxiety_gap, confusion_gap, real_drop_off
            )

            signals[node_id] = EmotionCalibrationSignal(
                node_id=node_id,
                sim_anxiety=profile.anxiety_score,
                sim_confusion=profile.confusion_score,
                sim_valence=profile.valence,
                expected_anxiety=expected_anxiety,
                expected_confusion=expected_confusion,
                mismatch_score=round(min(1.0, mismatch), 3),
                context_injection=context_block,
            )

        return signals

    def _build_context_injection(
        self,
        node_id: str,
        profile: EmotionProfile,
        expected_anxiety: float,
        expected_confusion: float,
        anxiety_gap: float,
        confusion_gap: float,
        real_drop_off: float,
    ) -> str:
        """
        Build an EMOTION CONTEXT block for injection into _build_prompt().

        Grounded in the Anthropic research: naming the authentic emotional state
        activates the corresponding functional emotion feature in the residual
        stream, which then propagates causally into the model's decision outputs.
        """
        lines: List[str] = []

        # Only inject if there's a meaningful mismatch
        if abs(anxiety_gap) < 0.10 and abs(confusion_gap) < 0.10:
            return ""

        lines.append(
            f"EMOTION CONTEXT FOR THIS SCREEN (derived from real user analytics):"
        )

        # Anxiety / trust signal
        if anxiety_gap > 0.15:
            # Sim too comfortable; real users are more anxious
            if expected_anxiety > 0.65:
                lines.append(
                    "  Real users experience significant anxiety here: privacy concerns, pricing shock, "
                    "or trust gaps are common. Let your skepticism or hesitation surface naturally."
                )
            elif expected_anxiety > 0.35:
                lines.append(
                    "  Real users feel noticeably uncertain at this screen — more than your profile "
                    "might initially suggest. There is friction here that causes genuine pause."
                )
            else:
                lines.append(
                    "  Real users are somewhat more cautious here than the screen might suggest. "
                    "A mild hesitation or check-in with yourself is authentic."
                )
        elif anxiety_gap < -0.15:
            # Sim too anxious; real users proceed comfortably
            lines.append(
                "  Real users navigate this screen comfortably — the design and messaging address "
                "most concerns upfront. Your anxieties from prior screens may ease here."
            )

        # Confusion / clarity signal
        if confusion_gap > 0.15:
            # Sim too clear; real users more confused
            if expected_confusion > 0.60:
                lines.append(
                    "  Real users find this screen genuinely confusing — the information density, "
                    "jargon, or decision complexity creates real cognitive friction. "
                    "You may need to re-read; you are not sure what you are committing to."
                )
            else:
                lines.append(
                    "  The screen is slightly less clear than it appears. Real users need a moment "
                    "to understand what action is expected of them."
                )
        elif confusion_gap < -0.15:
            lines.append(
                "  Real users find this screen clearer than similar flows. The design communicates "
                "intent well; your clarity score should reflect that."
            )

        # Friction themes context
        if profile.top_friction_themes:
            top = profile.top_friction_themes[:2]
            lines.append(
                f"  Common real-user friction at this screen: {'; '.join(top)}."
            )

        # Closing instruction
        lines.append(
            "  Calibrate your emotional_state, trust_score, clarity_score, and value_perception_score "
            "to reflect this authentic user experience before scoring."
        )

        return "\n".join(lines)

    def compute_mechanism_overlap(
        self,
        profiles: Dict[str, EmotionProfile],
        emotion_context_hints: Dict[str, str],
    ) -> Dict[str, float]:
        """
        Measure how well sim friction themes overlap with real-user friction themes.

        The emotion_context_hints were derived from real analytics (friction_points
        extracted from real drop-offs). The sim profiles contain top_friction_themes
        extracted from LLM persona decisions. If the sim is capturing the right *reasons*
        for drop-off, these should overlap substantially.

        Returns: {node_id: overlap_score [0.0, 1.0]}
          1.0 = sim surfaced exactly the same friction themes as real users
          0.0 = no overlap at all — mechanisms are different even if rates match
        """
        overlap: Dict[str, float] = {}
        for node_id, profile in profiles.items():
            hint = emotion_context_hints.get(node_id, "")
            if not hint or not profile.top_friction_themes:
                continue

            hint_lower = hint.lower()
            sim_themes = [t.lower() for t in profile.top_friction_themes]

            # Count how many sim friction themes appear as substrings in the real hint
            matches = sum(
                1 for theme in sim_themes
                if any(word in hint_lower for word in theme.split() if len(word) > 4)
            )
            overlap[node_id] = round(matches / len(sim_themes), 3) if sim_themes else 0.0

        return overlap

    def format_profiles_summary(
        self, profiles: Dict[str, EmotionProfile]
    ) -> str:
        """Human-readable summary of all node emotion profiles."""
        lines = ["Emotion Profiles (per node):"]
        for node_id, p in sorted(profiles.items()):
            dominant = max(p.state_distribution, key=p.state_distribution.get, default="—")
            lines.append(
                f"  {node_id:<28} valence={p.valence:+.2f} "
                f"anxiety={p.anxiety_score:.2f} confusion={p.confusion_score:.2f} "
                f"value_sat={p.value_satisfaction:.2f}  dominant='{dominant}'"
            )
        return "\n".join(lines)


# Module-level singleton
emotion_analyzer = EmotionAnalyzer()
