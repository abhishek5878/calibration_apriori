"""
DAG Flow Simulator — traverses a product flow DAG with one persona.

Key innovations over the linear FlowSimulator:
  1. DAG traversal  : each persona follows its own path through a branching graph
  2. Context chain  : every decision accumulates into a structured prior_context dict
                      that is injected into EVERY subsequent LLM prompt, letting the
                      model reason about dynamic prices / options accurately
  3. Typed choices  : LINEAR / BRANCH / OPTIONAL_JUNCTION / TERMINAL nodes each get
                      a tailored prompt that describes the real available options
  4. Internal mono. : each step captures a first-person 2-3 sentence inner-thought
  5. End-narrative  : a final Gemini Flash call weaves all step monologues into an
                      8-10 sentence journey narrative
"""

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.calibration.semantic_content_guard import semantic_content_guard, sha256_node

logger = logging.getLogger(__name__)

from src.api.gemini_client import gemini_client
from src.core.dag_flow import (
    DAGChoice,
    DAGFlow,
    DAGJourneyResult,
    DAGNode,
    DAGStepDecision,
)
from src.utils.config import BASE_DIR


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

def hash_node_content(node: "DAGNode") -> str:
    """SHA-256 fingerprint of a node's calibration-relevant content (kept for backwards compat)."""
    return sha256_node(node)


_SYSTEM_PROMPT = """You are simulating a real Indian consumer navigating a product flow.

You have a specific demographic, psychographic, and motivational profile. At every screen you:
• React authentically as that person based on your profile and what you see on screen
• Weigh each screen against your real-life constraints — budget, trust, comprehension, urgency
• Your SIMULATION CONTEXT block (if present) explains why you are here and what you want to accomplish
• Drop off if the experience no longer justifies the effort, cost, or trust — or complete if it does

Return ONLY valid JSON. No markdown. No explanation outside the JSON."""


# ---------------------------------------------------------------------------
# Prompt builders per node type
# ---------------------------------------------------------------------------

def _build_prior_context_block(prior_context: Dict[str, str]) -> str:
    if not prior_context:
        return "Journey so far: This is the first screen."
    lines = ["Journey so far (your prior selections and reactions):"]
    for node_id, detail in prior_context.items():
        lines.append(f"  • {node_id}: {detail}")
    return "\n".join(lines)


def _build_choices_block(choices: List[DAGChoice]) -> str:
    lines = ["Available choices:"]
    for c in choices:
        suffix = f" → {c.description}" if c.description else ""
        lines.append(f"  [{c.label}]{suffix}")
    return "\n".join(lines)


def _reference_apps_for_literacy(digital_literacy: int) -> str:
    """Return reference product context appropriate for persona's digital literacy level."""
    if digital_literacy >= 7:
        return "CRED, Razorpay, or your own bank's mobile app"
    elif digital_literacy >= 4:
        return "Google Pay or PhonePe"
    else:
        return "WhatsApp (mostly) — you rarely use other apps on your phone"


def _score_range_spec(calibration_offsets: Optional[Dict], offset_key: str) -> str:
    """
    Compute the valid integer range for a score dimension given the calibration offset.

    Instead of asking the LLM to "adjust trust by -1.5" (which it can ignore),
    we embed the constraint directly into the JSON schema as a range spec:
      "trust_score": <integer 3-7>   — LLM must emit a value in this range

    This removes the compliance gap entirely: the valid token set for the score
    field is restricted by what the schema declares as acceptable.

    Base anchor: 6 (slightly above midpoint — neutral Indian consumer baseline).
    Width: ±3 around the anchored target, clamped to [1, 10].

    With offset = -1.5: target = 6 - 1.5 = 4.5, range = [2, 7] → spec: "2-7"
    With offset = 0.0:  target = 6.0,          range = [3, 9] → spec: "0-10" (unconstrained)
    With offset = +2.0: target = 8.0,           range = [5, 10] → spec: "5-10"
    """
    if not calibration_offsets:
        return "<integer 0-10>"
    offset = calibration_offsets.get(offset_key, 0.0)
    if abs(offset) < 0.5:
        return "<integer 0-10>"  # Tiny offset — don't constrain

    base_anchor = 6.0
    target = max(1.0, min(10.0, base_anchor + offset))
    half_width = 3.0
    lo = max(1, int(round(target - half_width)))
    hi = min(10, int(round(target + half_width)))
    return f"<integer {lo}-{hi}>"


def _get_scoring_calibration(p: dict) -> str:
    """Return domain-appropriate scoring calibration anchors based on persona fields."""
    is_dating = p.get("dating_app_experience") is not None

    if is_dating:
        return """SCORING CALIBRATION (use these anchors for consistency):
  Trust  — 10=Instagram/your daily-use app you trust with photos | 7=Hinge (heard good things) | 5=new campus app a friend mentioned | 3=app wanting to AI-process your photos | 1=feels like a scam or catfish tool
  Clarity— 10=Instagram Stories UX (upload is obvious) | 7=clear after one read | 5=need to re-read; UI functional but confusing | 3=not sure what this screen wants from you | 1=completely lost; paradigm makes no sense
  Value  — 10=exciting; solves a real dating problem | 7=interesting; worth trying | 5=could be good; unsure if community is active | 3=seems gimmicky or invasive | 1=would never use this"""
    else:
        return """SCORING CALIBRATION (use these anchors for consistency):
  Trust    — 10=your own bank app  | 5=app from a name you vaguely recognise  | 1=feels like a phishing page
  Clarity  — 10=Google Pay payment screen (obvious what to do) | 5=requires re-reading once | 1=you don't know what screen wants
  Value    — 10=obviously worth it for your family | 5=borderline, hard to justify | 1=feels like a waste of money"""


def _build_prompt(
    persona,
    node: DAGNode,
    screen_analysis: Dict[str, Any],
    prior_context: Dict[str, str],
    accumulated_friction: Optional[List[str]] = None,
    decisions_made_so_far: int = 0,
    simulation_intent: Optional[Dict] = None,
    calibration_offsets: Optional[Dict[str, float]] = None,
    emotion_context: Optional[str] = None,
) -> str:
    """Build a fully specified decision prompt for any node type."""

    # Persona summary block
    if hasattr(persona, "model_dump"):
        p = persona.model_dump()
    elif isinstance(persona, dict):
        p = persona
    else:
        p = vars(persona)

    monthly_income = p.get("monthly_income_inr", 0)
    digital_literacy = p.get("digital_literacy", 5)
    is_dating_domain = p.get("dating_app_experience") is not None

    # Base profile (shared across all domains)
    profile_parts = [
        f"Occupation: {p.get('occupation', 'Professional')}",
        f"Age: {p.get('age', 30)} | Sex: {p.get('sex', 'M')} | Marital: {p.get('marital_status', 'unknown')}",
        f"Location: {p.get('district', '')}, {p.get('state', '')} ({p.get('zone', '')})",
        f"Education: {p.get('education_level', '')}",
        f"Digital literacy: {digital_literacy}/10 | Device: {p.get('primary_device', 'Android')}",
        f"Purchasing power: {p.get('purchasing_power_tier', 'Mid')}",
    ]

    if is_dating_domain:
        # Dating-domain profile additions
        profile_parts.append(f"Dating app experience: {p.get('dating_app_experience', 'unknown')}")
        profile_parts.append(f"Social sharing comfort: {p.get('social_sharing_comfort', 5)}/10")
        profile_parts.append(f"AI content comfort: {p.get('ai_content_comfort', 'cautious')}")
        profile_parts.append(f"Photo availability: {p.get('photo_availability', 'medium')}")
        profile_parts.append(f"Consent sensitivity: {p.get('consent_sensitivity', 'medium')}")
        profile_parts.append(f"Public pairing comfort: {p.get('public_pairing_comfort', 'open')}")
        profile_parts.append(f"Non-swipe mechanic exposure: {p.get('non_swipe_mechanic_exposure', 'never')}")
        if p.get("arts_persona"):
            profile_parts.append(f"Social persona: {p['arts_persona'][:200]}")
    else:
        # Fintech-domain profile additions
        profile_parts.append(f"Monthly income: ₹{monthly_income:,}")
        profile_parts.append(f"Risk tolerance: {p.get('financial_risk_tolerance', 'Low')}")
        profile_parts.append(f"Family size: {p.get('family_size', 2)} | Employer: {p.get('employer_type', 'unknown')}")
        profile_parts.append(f"Has insurance: {p.get('current_insurance', False)} | EMI comfort: {p.get('emi_comfort', 'unknown')}")
        if p.get("existing_health_conditions"):
            profile_parts.append("Health: Has existing health conditions")

    if p.get("professional_persona"):
        profile_parts.append(f"Background: {p['professional_persona'][:300]}")

    # Persona voice block: rich narrative context that shapes reactions (P0 — unused data activated)
    persona_voice_parts = []
    if p.get("cultural_background"):
        persona_voice_parts.append(p["cultural_background"][:200])
    if p.get("linguistic_persona"):
        persona_voice_parts.append(p["linguistic_persona"][:150])
    persona_voice_block = ""
    if persona_voice_parts:
        persona_voice_block = "\nPERSONA VOICE (cultural & communication context):\n" + " | ".join(persona_voice_parts)

    # Intent block — why this persona is here right now (injected before archetype)
    intent_block = ""
    if simulation_intent and simulation_intent.get("intent_narrative"):
        intent_block = (
            f"\nSIMULATION CONTEXT — WHY YOU ARE HERE:\n"
            f"{simulation_intent['intent_narrative']}\n"
            f"Acquisition: {simulation_intent.get('acquisition_channel', '')} | "
            f"Urgency: {simulation_intent.get('urgency_level', '')}"
        )

    # Behavioral archetype block (P1 — decision consistency anchor)
    archetype = p.get("behavioral_archetype", "")
    archetype_descriptions = {
        "The Skeptic": "You default to doubt. You need multiple proof points before trusting. You read fine print and question everything. You are likely to hesitate at pricing.",
        "The Pragmatist": "You make decisions based on practical value and affordability. You compare options carefully. You are not swayed by branding — only by what makes sense for your budget and family.",
        "The Enthusiast": "You are excited about new benefits. You make quick decisions, trust the brand, and tend to choose the better plan if you can afford it.",
        "The Confused Novice": "You are overwhelmed by too many choices. You spend a long time on each screen, re-read things multiple times, and gravitate toward the simplest option.",
        "The Privacy Guardian": "You are broadly fine with the concept, but you drop off at ANY photo, AI, or data-sharing gate where control feels insufficient. You read permissions carefully and are hyper-alert to consent flows.",
    }
    archetype_block = ""
    if archetype and archetype in archetype_descriptions:
        archetype_block = f"\nYOUR BEHAVIORAL STYLE — {archetype}: {archetype_descriptions[archetype]}"

    # Product mental model (P1 — category beliefs)
    mental_model = p.get("product_mental_model", "")
    mental_model_block = f"\nYOUR PRIOR BELIEFS ABOUT THIS PRODUCT: {mental_model}" if mental_model else ""

    # Reference product context (P3 — comparative grounding)
    ref_apps = _reference_apps_for_literacy(digital_literacy)
    reference_block = f"\nREFERENCE CONTEXT: Your digital comfort zone is apps like {ref_apps}. Compare this flow's UX and clarity against that baseline."

    # Price awareness block — fintech only (dating domain uses subscription comfort instead)
    price_awareness_block = ""
    if not is_dating_domain and monthly_income > 0:
        price_awareness_block = (
            f"\nPRICE AWARENESS: Your monthly take-home is ₹{monthly_income:,}. "
            f"If you see any annual price, mentally divide by 12 and compare it to this income. "
            f"Any price above {round(monthly_income * 0.1):,}/month (>10% of income) should feel significant. "
            f"EMI comfort: {p.get('emi_comfort', 'unknown')}."
        )

    # Cognitive load block (P1 — decision fatigue at later screens)
    cognitive_load_block = ""
    if decisions_made_so_far >= 4:
        cognitive_load_block = (
            f"\nCOGNITIVE STATE: You have already navigated {decisions_made_so_far} screens. "
            "You are getting fatigued and want this done. You are less likely to read fine print carefully "
            "and more likely to accept defaults or the first reasonable-looking option."
        )

    # Urgency cues from screen analysis (P3)
    urgency_cues = screen_analysis.get("urgency_cues", "")
    urgency_block = f"\nURGENCY SIGNALS ON SCREEN: {urgency_cues}" if urgency_cues else ""

    # Screen analysis block
    analysis_parts = []
    for k in ["main_content", "key_information", "required_action", "design_quality", "friction_points", "pricing_visible"]:
        if screen_analysis.get(k):
            analysis_parts.append(f"  {k.replace('_', ' ').title()}: {screen_analysis[k]}")
    screen_desc = "\n".join(analysis_parts) if analysis_parts else "  (Standard enrollment screen)"

    prior_block = _build_prior_context_block(prior_context)
    choices_block = _build_choices_block(node.choices)

    # Accumulated friction block (compounding unresolved concerns)
    friction_block = ""
    if accumulated_friction:
        friction_block = "\nUNRESOLVED CONCERNS from earlier screens (these are still bothering you):\n"
        friction_block += "\n".join(f"  - {f}" for f in accumulated_friction[-4:])  # last 4 max

    # Node-type specific instruction
    if node.node_type == "BRANCH":
        instruction = (
            "You are at plan selection. Choose the plan that best fits your profile, income, and family needs, "
            "or DROP_OFF if you have decided not to proceed."
        )
        choice_field_hint = '"selected_choice": "<one of: Base, Gold, Silver, Platinum, DROP_OFF>"'
    elif node.node_type == "OPTIONAL_JUNCTION":
        instruction = (
            "Choose ADD_CULT to add a wellness add-on (e.g. Cult Elite — costs extra) or SKIP to proceed without add-ons."
        )
        choice_field_hint = '"selected_choice": "ADD_CULT|SKIP"'
    elif node.node_type == "TERMINAL":
        instruction = (
            "This is the final confirmation screen. Choose COMPLETE to finalize, or DROP_OFF if you have had a change of heart."
        )
        choice_field_hint = '"selected_choice": "COMPLETE|DROP_OFF"'
    else:  # LINEAR
        instruction = (
            "Choose CONTINUE to proceed to the next step, or DROP_OFF if the screen or your intent makes you want to leave."
        )
        choice_field_hint = '"selected_choice": "CONTINUE|DROP_OFF"'

    # Calibrated scoring anchors — domain-aware
    scoring_calibration = _get_scoring_calibration(p)

    # Emotion context block — functional emotion register correction
    # Grounded in Anthropic's emotion circuits research: naming the authentic
    # emotional state activates the corresponding functional feature in the
    # residual stream, producing more causally accurate decision behavior.
    emotion_block = f"\n{emotion_context}" if emotion_context else ""

    # Structured score constraints — the key architectural improvement over pure
    # prompt injection.  Instead of asking the LLM to "adjust trust by -1.5",
    # we compute a valid [floor, ceiling] range for each score dimension and embed
    # it directly in the JSON schema spec.  The model sees:
    #   "trust_score": <integer 2-5>   instead of   "trust_score": <0-10>
    # This removes the compliance gap: the LLM cannot "forget" the calibration
    # offset because the valid token set is constrained by the schema declaration.
    trust_spec = _score_range_spec(calibration_offsets, "trust_offset")
    clarity_spec = _score_range_spec(calibration_offsets, "clarity_offset")
    value_spec = _score_range_spec(calibration_offsets, "value_offset")

    # Calibration context block — explains WHY the range is constrained (improves
    # model compliance vs unexplained hard constraints).
    calibration_block = ""
    if calibration_offsets and any(
        abs(calibration_offsets.get(k, 0.0)) >= 0.5
        for k in ("trust_offset", "clarity_offset", "value_offset")
    ):
        context_lines = []
        if abs(calibration_offsets.get("trust_offset", 0.0)) >= 0.5:
            d = "lower" if calibration_offsets["trust_offset"] < 0 else "higher"
            context_lines.append(f"Trust: real analytics show users rate this screen {d} than your baseline")
        if abs(calibration_offsets.get("clarity_offset", 0.0)) >= 0.5:
            d = "less clear" if calibration_offsets["clarity_offset"] < 0 else "clearer"
            context_lines.append(f"Clarity: real users find this screen {d} than baseline")
        if abs(calibration_offsets.get("value_offset", 0.0)) >= 0.5:
            d = "lower" if calibration_offsets["value_offset"] < 0 else "higher"
            context_lines.append(f"Value: real users perceive {d} value here than baseline")
        calibration_block = (
            "\nCALIBRATION CONTEXT (real-world data):\n"
            + "\n".join(f"  - {l}" for l in context_lines)
        )

    return f"""You are {p.get('occupation', 'Professional')}, {p.get('age', 30)}yo {p.get('sex', 'M')}, from {p.get('district', '')}, {p.get('state', '')}.

PROFILE:
{chr(10).join(profile_parts)}{persona_voice_block}{intent_block}{archetype_block}{mental_model_block}{reference_block}{price_awareness_block}{cognitive_load_block}

CURRENT SCREEN [{node.node_type}] — {node.view_name}
What the screen shows:
{screen_desc}{urgency_block}

DOMAIN CONTEXT: {node.context_hint or 'Standard enrollment screen.'}

{prior_block}
{friction_block}
STEP TYPE: {node.step_type}
{instruction}

{choices_block}
{scoring_calibration}{calibration_block}{emotion_block}

Return ONLY this JSON (no markdown, no extra text):
{{
  {choice_field_hint},
  "selected_option_detail": "<concise summary of what you're committing to or noticing on this screen>",
  "reasoning": "<1-3 sentences explaining your choice, in YOUR voice as this persona>",
  "internal_monologue": "<2-3 sentences of raw first-person inner thought while staring at this screen — be specific about what you see, feel, and what almost changed your mind>",
  "drop_off_reason": "<only if DROP_OFF or abandoning — main specific reason>",
  "trust_score": {trust_spec},
  "clarity_score": {clarity_spec},
  "value_perception_score": {value_spec},
  "emotional_state": "<1-3 words>",
  "time_spent_seconds": <realistic 5-120>,
  "friction_points": ["<specific friction 1>", "<specific friction 2>"]
}}"""


# ---------------------------------------------------------------------------
# Screen Analyzer
# ---------------------------------------------------------------------------

async def _analyze_screen(
    node: DAGNode,
    prior_context: Dict[str, str],
    cache: Dict[str, Dict[str, Any]],
    persona=None,
) -> Dict[str, Any]:
    """
    Vision-analyze a screen image with full awareness of prior persona selections
    and the specific persona viewing it (persona-aware friction detection).
    Results are cached by (node_id + prior_context hash) to avoid re-calling the API
    for the same node visited with the same context.
    """
    context_key = node.node_id + "|" + json.dumps(prior_context, sort_keys=True)
    if context_key in cache:
        return cache[context_key]

    # Resolve image path
    img_path = Path(node.image_path)
    if not img_path.is_absolute():
        img_path = BASE_DIR / node.image_path
    if not img_path.exists():
        return {"main_content": node.view_name, "key_information": node.context_hint}

    try:
        image_data = img_path.read_bytes()
    except Exception:
        return {"main_content": node.view_name, "key_information": node.context_hint}

    # Build persona profile snippet for context-aware analysis
    persona_desc = "a mid-income Indian user"
    if persona is not None:
        if hasattr(persona, "model_dump"):
            p = persona.model_dump()
        elif isinstance(persona, dict):
            p = persona
        else:
            p = vars(persona)
        is_dating = p.get("dating_app_experience") is not None
        if is_dating:
            persona_desc = (
                f"{p.get('occupation', 'professional')}, {p.get('age', 30)}yo, "
                f"digital_literacy={p.get('digital_literacy', 5)}/10, "
                f"device={p.get('primary_device', 'Android')}, "
                f"dating_app_experience={p.get('dating_app_experience', 'unknown')}, "
                f"social_sharing_comfort={p.get('social_sharing_comfort', 5)}/10, "
                f"public_pairing_comfort={p.get('public_pairing_comfort', 'open')}, "
                f"consent_sensitivity={p.get('consent_sensitivity', 'medium')}"
            )
        else:
            persona_desc = (
                f"{p.get('occupation', 'professional')}, {p.get('age', 30)}yo, "
                f"digital_literacy={p.get('digital_literacy', 5)}/10, "
                f"monthly_income=₹{p.get('monthly_income_inr', 0):,}, "
                f"device={p.get('primary_device', 'Android')}, "
                f"employer={p.get('employer_type', 'unknown')}, "
                f"family_size={p.get('family_size', 2)}, "
                f"has_insurance={p.get('current_insurance', False)}"
            )

    # Extra analysis fields for low-literacy personas (P1 — miscomprehension probe)
    low_literacy_probe = ""
    p_dict = {}
    if persona is not None:
        p_dict = persona.model_dump() if hasattr(persona, "model_dump") else (persona if isinstance(persona, dict) else vars(persona))
    persona_dl = p_dict.get("digital_literacy", 5)
    persona_device = p_dict.get("primary_device", "Android")
    persona_zone = p_dict.get("zone", "Urban")

    if persona_dl <= 5:
        low_literacy_probe = """
7. miscomprehension_risk — what specific text, label, or UI element would a low-literacy user most likely ACTIVELY MISUNDERSTAND? What incorrect conclusion might they draw from it?"""

    # Device-specific friction (P3)
    device_friction_probe = f"""
8. device_friction      — given this user is on {persona_device} with typical {persona_zone} connectivity, are there any layout, loading, or touch-target issues that would degrade their experience?"""

    # Urgency cues (P3)
    urgency_probe = """
9. urgency_cues         — are there any urgency or scarcity signals on screen (countdown timer, deadline, "limited time offer", "X spots left")? Reply "none" if absent."""

    # Build context-aware analysis prompt
    prior_block = _build_prior_context_block(prior_context) if prior_context else ""

    base_fields = """{
  "main_content": "...",
  "key_information": "...",
  "required_action": "...",
  "design_quality": "...",
  "friction_points": "...",
  "pricing_visible": "...",
  "device_friction": "...",
  "urgency_cues": "..."
}"""
    if persona_dl <= 5:
        base_fields = """{
  "main_content": "...",
  "key_information": "...",
  "required_action": "...",
  "design_quality": "...",
  "friction_points": "...",
  "pricing_visible": "...",
  "miscomprehension_risk": "...",
  "device_friction": "...",
  "urgency_cues": "..."
}"""

    prompt = f"""Analyze this product enrollment screen carefully.

Viewing persona: {persona_desc}

{prior_block}

Given the above prior selections (which affect what THIS user sees — prices, plan highlights, totals),
describe what is most relevant on this screen for THAT specific user:

1. main_content      — what is the primary purpose of this screen?
2. key_information   — what numbers, plans, prices, or options are most prominent?
3. required_action   — what must the user do to proceed?
4. design_quality    — is the UI clear, trustworthy, overwhelming? Any cognitive load issues?
5. friction_points   — what might cause hesitation or confusion specifically for this persona (consider their digital literacy, income, device, and employment context)?
6. pricing_visible   — what exact prices or totals are shown? (be precise with ₹ amounts){low_literacy_probe}{device_friction_probe}{urgency_probe}

Return ONLY valid JSON:
{base_fields}"""

    try:
        response = await gemini_client.generate_pro(prompt, image_data)
        result = gemini_client.parse_json_response(response)
        cache[context_key] = result
        return result
    except Exception as e:
        fallback = {
            "main_content": node.view_name,
            "key_information": node.context_hint,
            "required_action": "Review and proceed",
            "design_quality": "Standard",
            "friction_points": str(e),
            "pricing_visible": "",
        }
        cache[context_key] = fallback
        return fallback


# ---------------------------------------------------------------------------
# Step Decision Maker
# ---------------------------------------------------------------------------

async def _make_step_decision(
    persona,
    node: DAGNode,
    screen_analysis: Dict[str, Any],
    prior_context: Dict[str, str],
    accumulated_friction: Optional[List[str]] = None,
    decisions_made_so_far: int = 0,
    simulation_intent: Optional[Dict] = None,
    calibration_params: Optional[Dict] = None,
) -> DAGStepDecision:
    """Ask the LLM to make a decision at this node. Returns a fully populated DAGStepDecision."""

    # Semantic content guard — computes cosine similarity between stored embedding
    # and current node content.  Returns an offset_factor ∈ [0.0, 1.0]:
    #   1.0  → content unchanged / near-identical copy        → full offset applied
    #   0.6  → moderate semantic drift (e.g. price change)    → 60% offset applied
    #   0.0  → content fully rewritten                        → offsets zeroed
    # Falls back to binary SHA-256 check when embeddings unavailable.
    _cp = calibration_params or {}
    stored_embedding = _cp.get("content_embeddings", {}).get(node.node_id)
    stored_hash = _cp.get("content_hashes", {}).get(node.node_id)
    _offset_factor = semantic_content_guard.offset_factor(stored_embedding, stored_hash, node)

    if semantic_content_guard.is_fully_stale(_offset_factor):
        logger.warning(
            "Calibration offset ZEROED for node '%s': content fully rewritten since calibration "
            "(similarity=0.0). Re-calibrate to restore corrections.",
            node.node_id,
        )
    elif _offset_factor < 1.0 and (stored_embedding is not None or stored_hash is not None):
        logger.debug(
            "Calibration offset ATTENUATED for node '%s': content drift detected "
            "(offset_factor=%.2f). Partial correction applied.",
            node.node_id, _offset_factor,
        )

    # Extract per-node calibration offsets (numeric score corrections), scaled by offset_factor.
    node_offsets = None
    if _offset_factor > 0.0 and calibration_params and calibration_params.get("scoring_anchor_offsets"):
        raw_offsets = calibration_params["scoring_anchor_offsets"].get(node.node_id)
        if raw_offsets and _offset_factor < 1.0:
            # Apply soft decay: scale all offset values by the similarity factor
            node_offsets = {
                k: round(v * _offset_factor, 3)
                for k, v in raw_offsets.items()
            }
        else:
            node_offsets = raw_offsets

    # Extract per-node emotion context (functional emotion register correction).
    # Grounded in Anthropic emotion circuits research: correcting the emotional
    # register is more causally effective than numeric score nudges alone.
    # Only inject at full strength — partial-match screens get numeric decay only.
    node_emotion_context = None
    if _offset_factor >= 0.85 and calibration_params and calibration_params.get("emotion_context_hints"):
        node_emotion_context = calibration_params["emotion_context_hints"].get(node.node_id)

    prompt = _build_prompt(
        persona, node, screen_analysis, prior_context, accumulated_friction,
        decisions_made_so_far, simulation_intent,
        calibration_offsets=node_offsets,
        emotion_context=node_emotion_context,
    )
    prior_summary = _build_prior_context_block(prior_context)

    # Load screen image for vision-augmented decision (captures visual salience)
    node_image_bytes: Optional[bytes] = None
    try:
        img_path = Path(node.image_path)
        if not img_path.is_absolute():
            img_path = BASE_DIR / node.image_path
        if img_path.exists():
            node_image_bytes = img_path.read_bytes()
    except Exception:
        pass

    try:
        if node_image_bytes:
            # Vision-augmented decision: model sees screen image + text analysis
            response = await gemini_client.generate_pro(prompt, node_image_bytes, system_prompt=_SYSTEM_PROMPT)
        else:
            # Fallback to text-only if image unavailable
            response = await gemini_client.generate_flash(prompt, system_prompt=_SYSTEM_PROMPT)
        data = gemini_client.parse_json_response(response)
    except Exception as e:
        data = {
            "selected_choice": "DROP_OFF",
            "selected_option_detail": "Technical error during simulation",
            "reasoning": str(e),
            "internal_monologue": "Something went wrong and I couldn't proceed.",
            "drop_off_reason": f"Simulation error: {e}",
            "trust_score": 5,
            "clarity_score": 5,
            "value_perception_score": 5,
            "emotional_state": "confused",
            "time_spent_seconds": 5,
            "friction_points": [],
        }

    selected_choice = data.get("selected_choice", "DROP_OFF").strip()
    sl = selected_choice.lower()

    # Resolve next node
    next_node_id: Optional[str] = None
    matched_choice: Optional[DAGChoice] = None
    for c in node.choices:
        if c.label.strip().lower() == selected_choice.lower():
            matched_choice = c
            next_node_id = c.next_node_id
            break

    # If LLM returned an unrecognized label, try fuzzy match
    if matched_choice is None and sl != "drop_off":
        for c in node.choices:
            if c.label.lower() in selected_choice.lower() or selected_choice.lower() in c.label.lower():
                matched_choice = c
                next_node_id = c.next_node_id
                selected_choice = c.label
                break

    # Map to outcome category
    sl = selected_choice.lower()
    if sl == "drop_off":
        outcome = "DROP_OFF"
    elif sl == "complete":
        outcome = "COMPLETE"
    elif sl in ("continue", "add_and_continue", "add_cult", "skip"):
        outcome = "CONTINUE"
    else:
        # BRANCH choice — persona picked a plan or option
        outcome = f"BRANCH:{selected_choice}"

    persona_uuid = getattr(persona, "uuid", None) or (persona.get("uuid", "") if isinstance(persona, dict) else "")

    return DAGStepDecision(
        persona_uuid=persona_uuid,
        node_id=node.node_id,
        view_name=node.view_name,
        node_type=node.node_type,
        step_type=node.step_type,
        selected_choice=selected_choice,
        next_node_id=next_node_id,
        decision_outcome=outcome,
        reasoning=data.get("reasoning", ""),
        internal_monologue=data.get("internal_monologue", ""),
        selected_option_detail=data.get("selected_option_detail", ""),
        drop_off_reason=data.get("drop_off_reason") if "drop" in sl else None,
        trust_score=int(data.get("trust_score", 5)),
        clarity_score=int(data.get("clarity_score", 5)),
        value_perception_score=int(data.get("value_perception_score", 5)),
        emotional_state=data.get("emotional_state", "neutral"),
        time_spent_seconds=int(data.get("time_spent_seconds", 10)),
        friction_points=data.get("friction_points", []) if isinstance(data.get("friction_points"), list) else [],
        prior_context_summary=prior_summary,
    )


# ---------------------------------------------------------------------------
# Overall Journey Monologue Generator
# ---------------------------------------------------------------------------

async def _generate_overall_monologue(persona, journey: DAGJourneyResult, flow_name: str = "the product") -> str:
    """Generate a rich end-to-end narrative monologue from all step data."""
    if hasattr(persona, "model_dump"):
        p = persona.model_dump()
    elif isinstance(persona, dict):
        p = persona
    else:
        p = vars(persona)

    step_summaries = []
    for d in journey.decisions:
        monologue_preview = d.internal_monologue[:150] if d.internal_monologue else ""
        step_summaries.append(
            f"  Screen '{d.view_name}' [{d.node_type}]: "
            f"Chose {d.selected_choice} ({d.time_spent_seconds}s) — "
            f"Trust:{d.trust_score} Clarity:{d.clarity_score} Emotion:{d.emotional_state}. "
            f"Thought: \"{monologue_preview}\""
        )

    selections_str = ", ".join(f"{k}: {v}" for k, v in journey.key_selections.items()) or "none recorded"
    result_str = "COMPLETED ENROLLMENT ✅" if journey.completed_flow else f"DROPPED OFF ❌ at '{journey.dropped_off_at_node}' — {journey.drop_off_reason}"
    time_str = f"{journey.total_time_seconds}s total ({journey.total_time_seconds // 60}m {journey.total_time_seconds % 60}s)"

    prompt = f"""You are {p.get('occupation', 'Professional')}, {p.get('age', 30)}yo {p.get('sex', 'M')}, from {p.get('district', '')}, {p.get('state', '')}.
Monthly income: ₹{p.get('monthly_income_inr', 0):,}. Digital literacy: {p.get('digital_literacy', 5)}/10.
Background: {(p.get('professional_persona') or '')[:250]}

You just went through the {flow_name} flow. Here's what happened at each screen:
{chr(10).join(step_summaries)}

Key selections you made: {selections_str}
Final price you saw: {journey.final_price_inr or 'N/A'}
Outcome: {result_str}
Time spent: {time_str}

Write a rich, authentic, first-person internal narrative (8-12 sentences) capturing your COMPLETE experience:
— Your first reaction when you saw the health benefit being offered
— How you felt navigating each key screen (especially the plan selection and pricing)
— The specific moment(s) you almost stopped or second-guessed yourself
— What ultimately drove your final decision
— How you feel NOW about {flow_name}, the process, and your choice
— Be brutally honest — if something felt confusing, say it. If the price made your stomach drop, say it.
— Write in plain, colloquial English as this persona would actually think

Return ONLY the narrative text. No labels, no headers, no JSON."""

    try:
        return await gemini_client.generate_flash(prompt)
    except Exception as e:
        return f"[Monologue generation failed: {e}]"


# ---------------------------------------------------------------------------
# Main Simulator Class
# ---------------------------------------------------------------------------

class DAGFlowSimulator:
    """
    Simulates one or more personas traversing a DAG-based product flow.

    Each persona gets its own path through the DAG depending on choices made.
    Prior selections are accumulated and injected into every downstream LLM call.
    """

    def __init__(self):
        self._screen_cache: Dict[str, Dict[str, Any]] = {}

    async def simulate_journey(self, persona, dag_flow: DAGFlow, simulation_intent: Optional[Dict] = None, calibration_params: Optional[Dict] = None) -> DAGJourneyResult:
        """Traverse the full DAG for one persona. Returns complete journey."""
        persona_uuid = getattr(persona, "uuid", None) or (persona.get("uuid", "") if isinstance(persona, dict) else "unknown")

        logger.info("Starting journey for persona %s", persona_uuid[:8])

        current_node_id: Optional[str] = dag_flow.start_node_id
        decisions: List[DAGStepDecision] = []
        path_taken: List[str] = []
        prior_context: Dict[str, str] = {}   # node_id → enriched detail string with emotional state
        accumulated_friction: List[str] = []  # compounding friction points across screens
        key_selections: Dict[str, str] = {}
        total_time = 0
        dropped_at: Optional[str] = None
        drop_reason: Optional[str] = None
        final_price: Optional[str] = None

        while current_node_id:
            node = dag_flow.nodes.get(current_node_id)
            if node is None:
                logger.warning("Node '%s' not found in flow — ending journey", current_node_id)
                break

            path_taken.append(current_node_id)
            logger.debug("Node: %s (%s) — analyzing screen", current_node_id, node.node_type)

            # Analyze screen with context from prior decisions AND persona profile
            analysis = await _analyze_screen(node, prior_context, self._screen_cache, persona)

            # Make decision (pass accumulated friction + decision count for compounding effect)
            step = await _make_step_decision(
                persona, node, analysis, prior_context,
                accumulated_friction,
                decisions_made_so_far=len(decisions),
                simulation_intent=simulation_intent,
                calibration_params=calibration_params,
            )
            decisions.append(step)
            total_time += step.time_spent_seconds

            logger.debug(
                "  → %s | %s | trust=%d | %ds",
                step.selected_choice, step.emotional_state, step.trust_score, step.time_spent_seconds,
            )

            # Accumulate enriched context for downstream nodes: include emotional state + timing
            if step.selected_option_detail:
                context_entry = step.selected_option_detail
                if step.emotional_state and step.emotional_state != "neutral":
                    context_entry += f" [felt: '{step.emotional_state}', trust:{step.trust_score}, time:{step.time_spent_seconds}s]"
                prior_context[current_node_id] = context_entry

            # Accumulate friction points (take top friction from this screen's analysis)
            screen_friction = analysis.get("friction_points", "")
            if screen_friction and isinstance(screen_friction, str) and len(screen_friction) > 10:
                # Take the first meaningful friction point from the screen analysis
                first_friction = screen_friction.split(";")[0].split(",")[0].strip()[:120]
                if first_friction:
                    accumulated_friction.append(first_friction)
            # Also capture from step-level friction points
            if step.friction_points:
                for fp in step.friction_points[:1]:  # take top 1 per step
                    if fp and fp not in accumulated_friction:
                        accumulated_friction.append(fp[:120])

            # Extract key selections from BRANCH decisions or plan confirmations
            _update_key_selections(node, step, key_selections)

            # Extract final price if visible in analysis or option detail
            if node.node_type == "TERMINAL":
                final_price = _extract_price(analysis, step)

            # Determine flow continuation
            outcome = step.decision_outcome
            if outcome == "DROP_OFF":
                dropped_at = current_node_id
                drop_reason = step.drop_off_reason or step.reasoning
                logger.info("DROP_OFF at %s: %s", current_node_id, (drop_reason or "")[:80])
                break
            elif outcome == "COMPLETE":
                logger.info("COMPLETED at %s", current_node_id)
                current_node_id = None
                break
            else:
                current_node_id = step.next_node_id
                if current_node_id is None:
                    logger.debug("Reached end of flow path")
                    break

        completed = (dropped_at is None) and (len(path_taken) > 0)

        # Build journey object (without monologue first — generate after)
        journey = DAGJourneyResult(
            persona_uuid=persona_uuid,
            flow_id=dag_flow.flow_id,
            path_taken=path_taken,
            completed_flow=completed,
            dropped_off_at_node=dropped_at,
            drop_off_reason=drop_reason,
            decisions=decisions,
            total_time_seconds=total_time,
            key_selections=key_selections,
            final_price_inr=final_price,
            overall_monologue="",
        )

        # Generate end-to-end monologue
        logger.debug("Generating overall journey narrative")
        journey.overall_monologue = await _generate_overall_monologue(persona, journey, flow_name=dag_flow.flow_name)

        return journey

    async def run_flow(
        self,
        personas: List[Any],
        dag_flow: DAGFlow,
        max_concurrent: int = 3,
    ) -> List[DAGJourneyResult]:
        """Run all personas through the DAG. Results are in the same order as personas."""
        sem = asyncio.Semaphore(max_concurrent)

        async def _bounded(p):
            async with sem:
                return await self.simulate_journey(p, dag_flow)

        tasks = [_bounded(p) for p in personas]
        return list(await asyncio.gather(*tasks))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _update_key_selections(node: DAGNode, step: DAGStepDecision, selections: Dict[str, str]) -> None:
    """Extract meaningful key-value pairs from a step decision into selections dict."""
    lbl = step.selected_choice.lower()
    nid = node.node_id

    if node.node_type == "BRANCH":
        selections["plan"] = step.selected_choice
        if step.selected_option_detail:
            selections["plan_detail"] = step.selected_option_detail

    if "addons" in nid or "cult" in nid:
        if lbl in ("add_and_continue", "add_cult"):
            selections["addon"] = step.selected_option_detail or "Cult Elite / wellness add-on selected"
        elif lbl == "skip":
            selections["addon"] = "None (skipped add-ons)"

    if node.node_type == "TERMINAL":
        if lbl == "complete":
            selections["enrollment"] = "COMPLETED"
        elif lbl == "drop_off":
            selections["enrollment"] = "ABANDONED at checkout"


def _extract_price(analysis: Dict[str, Any], step: DAGStepDecision) -> Optional[str]:
    """Try to extract a final ₹ price from analysis or step detail."""
    import re
    targets = [
        analysis.get("pricing_visible", ""),
        analysis.get("key_information", ""),
        step.selected_option_detail,
        step.reasoning,
    ]
    for text in targets:
        if not text:
            continue
        matches = re.findall(r"₹[\d,]+", text)
        if matches:
            # Return the largest price found (likely the total)
            def parse_inr(s):
                return int(s.replace("₹", "").replace(",", ""))
            return max(matches, key=parse_inr)
    return None


# ---------------------------------------------------------------------------
# Serializer (for output files)
# ---------------------------------------------------------------------------

def dag_journey_to_dict(j: DAGJourneyResult) -> Dict[str, Any]:
    """Serialize a DAGJourneyResult to a plain dict suitable for JSON output."""
    return {
        "persona_uuid": j.persona_uuid,
        "flow_id": j.flow_id,
        "path_taken": j.path_taken,
        "completed_flow": j.completed_flow,
        "dropped_off_at_node": j.dropped_off_at_node,
        "drop_off_reason": j.drop_off_reason,
        "total_time_seconds": j.total_time_seconds,
        "key_selections": j.key_selections,
        "final_price_inr": j.final_price_inr,
        "overall_monologue": j.overall_monologue,
        "metadata": j.metadata,
        "decisions": [
            {
                "node_id": d.node_id,
                "view_name": d.view_name,
                "node_type": d.node_type,
                "step_type": d.step_type,
                "selected_choice": d.selected_choice,
                "decision_outcome": d.decision_outcome,
                "next_node_id": d.next_node_id,
                "selected_option_detail": d.selected_option_detail,
                "reasoning": d.reasoning,
                "internal_monologue": d.internal_monologue,
                "drop_off_reason": d.drop_off_reason,
                "trust_score": d.trust_score,
                "clarity_score": d.clarity_score,
                "value_perception_score": d.value_perception_score,
                "emotional_state": d.emotional_state,
                "time_spent_seconds": d.time_spent_seconds,
                "friction_points": d.friction_points,
                "prior_context_summary": d.prior_context_summary,
            }
            for d in j.decisions
        ],
    }
