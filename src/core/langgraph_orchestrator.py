"""
LangGraph outer orchestration for DAG flow simulation.

Architecture
============
START
  → load_and_hydrate_personas
  → dispatch_simulations (fan-out via Send() — one task per persona, all parallel)
  → simulate_persona      (N instances run concurrently, accumulate via operator.add)
  → analyze_drop_off_clusters
  → analyze_completion_clusters
  → analyze_user_behavior   (per-screen behavioral analysis — usability research framing)
  → generate_insights       (fan-in: quantitative + LLM qualitative synthesis)
  → END

Checkpointing
=============
MemorySaver persists state after every node. If run N/20 crashes, resume
from that checkpoint — not from persona 1.

Streaming
=========
stream_events() yields NDJSON lines for the FastAPI StreamingResponse:
  {"type": "started",          "data": {...}}
  {"type": "personas_loaded",  "data": {"count": N}}
  {"type": "persona_complete", "data": {"persona_uuid": ..., "completed": bool, ...}}
  {"type": "insights_ready",   "data": {...usability test report JSON...}}
  {"type": "error",            "data": {"message": "..."}}

Requires: pip install langgraph
"""

import json
import logging
import math
import operator
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from typing_extensions import TypedDict

logger = logging.getLogger(__name__)

from src.api.gemini_client import gemini_client
from src.core.dag_flow import DAGFlow
from src.core.dag_flow_simulator import DAGFlowSimulator, dag_journey_to_dict
from src.core.persona_hydrator import persona_hydrator
from src.data.loader import data_loader
from src.data.mmr_selector import mmr_select


# ---------------------------------------------------------------------------
# State definitions
# ---------------------------------------------------------------------------

class SimulationState(TypedDict):
    """Shared state for the outer orchestration graph."""
    # ── Input (set at graph invocation) ──────────────────────────────────────
    simulation_id: str
    flow: DAGFlow                     # dataclass; MemorySaver pickles it fine
    target_group: str
    num_personas: int
    max_concurrent: int               # informational; LLM client semaphore enforces it
    expected_completion_rate_pct: Optional[float]  # optional real-world baseline for calibration
    # ── Provided by caller (frontend) ────────────────────────────────────────
    simulation_intent: Optional[Dict]             # intent_narrative + channel + urgency_level
    product_domain: str               # "fintech" | "dating" — controls hydration + scoring
    country: str                      # "IN" | "US" — controls which persona dataset to use
    # ── Set by load_and_hydrate_personas ─────────────────────────────────────
    personas: List[Dict]              # serialized EnrichedPersona.model_dump() dicts
    # ── Accumulated by simulate_persona fan-out ──────────────────────────────
    journey_results: Annotated[List[Dict], operator.add]   # each worker appends one item
    # ── Set by analyze_drop_off_clusters ─────────────────────────────────────
    drop_off_analysis: Dict[str, Any]
    # ── Set by analyze_completion_clusters ────────────────────────────────────
    completion_analysis: Dict[str, Any]
    # ── Set by analyze_user_behavior ─────────────────────────────────────────
    behavior_analysis: Dict[str, Any]
    # ── Set by generate_insights ─────────────────────────────────────────────
    insights: Dict[str, Any]
    # ── Optional: calibration params (set by CalibrationEngine) ──────────────
    calibration_params: Optional[Dict]  # CalibrationParams.model_dump() or None


class PersonaSimState(TypedDict):
    """State injected into each individual persona simulation via Send()."""
    persona: Dict       # serialized EnrichedPersona dict
    flow: DAGFlow
    simulation_id: str
    simulation_intent: Optional[Dict]
    calibration_params: Optional[Dict]  # CalibrationParams.model_dump() — None if uncalibrated


# ---------------------------------------------------------------------------
# Node: load_and_hydrate_personas
# ---------------------------------------------------------------------------

def _parse_demographic_constraints(target_group: str) -> Dict:
    """Parse hard demographic constraints (age, zone) from free-text target_group."""
    tg = target_group.lower()
    constraints: Dict[str, Any] = {}

    # Age: "above 30", "over 30", "30+", "older than 30", "30 years and above"
    for pat in [
        r"above\s+(\d+)", r"over\s+(\d+)", r"(\d+)\s*\+",
        r"older\s+than\s+(\d+)", r"(\d+)\s*years?\s+and\s+above",
        r"aged?\s+(\d+)\s*(?:and\s+above|plus|\+)",
    ]:
        m = re.search(pat, tg)
        if m:
            constraints["min_age"] = int(m.group(1))
            break

    # Zone: tier1/tier2/urban/metro all map to "Urban" in the DB
    if any(kw in tg for kw in ["tier1", "tier 1", "tier-1", "tier2", "tier 2", "tier-2",
                                 "metro", "urban", "city", "cities"]):
        constraints["allowed_zones"] = ["Urban"]

    return constraints


async def _decompose_target_group(target_group: str, num_segments: int) -> List[str]:
    """LLM call to split target_group into diverse sub-segments for varied persona search.

    num_segments is a MAXIMUM — the LLM returns fewer if the audience doesn't naturally
    subdivide into that many meaningfully distinct types.
    """
    prompt = (
        f"You are a market research expert. Given a target user group, generate AT MOST {num_segments} "
        f"distinct sub-segments that are all valid members of that group but differ meaningfully "
        f"(income variation, life stage, occupation variant, financial behavior, risk tolerance, "
        f"digital fluency, family situation, geographic tier, etc.).\n\n"
        f'Target group: "{target_group}"\n\n'
        f"IMPORTANT: Return FEWER than {num_segments} sub-segments if the target group doesn't "
        f"naturally divide into that many genuinely different user types. Do NOT create artificial "
        f"or superficial distinctions just to reach the number. Quality over quantity — each "
        f"sub-segment must represent a meaningfully different person with different behaviours.\n\n"
        f"Return a JSON array of short descriptive strings (1-2 sentences each). "
        f"Each string should work as a standalone search query to find a distinct persona type "
        f"within this group. Be specific.\n\n"
        f"Return ONLY the JSON array, no other text."
    )
    try:
        response = await gemini_client.generate_flash(prompt)
        segments = json.loads(response.strip())
        if isinstance(segments, list) and segments:
            return [str(s) for s in segments[:num_segments]]
    except Exception as exc:
        logger.warning("Sub-segment decomposition failed, using original query: %s", exc)
    return [target_group]


async def load_and_hydrate_personas(state: SimulationState) -> Dict:
    """Load raw personas matching target_group, then hydrate with LLM enrichment."""
    # Guard: if personas were pre-loaded by the caller (e.g. multi-flow orchestrator), skip.
    if state.get("personas"):
        return {}

    from src.data.embedding_index import get_embedding_index

    country = state.get("country", "IN")
    product_domain = state.get("product_domain", "fintech")
    embedding_index = get_embedding_index(country)

    logger.info("Loading personas", extra={"num_personas": state["num_personas"], "target": state["target_group"][:60], "country": country, "domain": product_domain})

    constraints = _parse_demographic_constraints(state["target_group"])
    min_age = constraints.get("min_age")
    allowed_zones = constraints.get("allowed_zones")
    if min_age or allowed_zones:
        logger.info("Demographic filters: min_age=%s zones=%s", min_age, allowed_zones)

    raw_personas = []

    # Primary: LLM sub-segmentation + per-segment cosine-similarity search
    if data_loader.conn and embedding_index.ready:
        try:
            num_personas = state["num_personas"]
            # Target ~10 personas per sub-segment; hard cap at 30 to avoid absurd decompositions.
            num_segments = min(math.ceil(num_personas / 10), 30)
            num_segments = max(num_segments, 1)
            segment_budget = math.ceil(num_personas / num_segments)

            sub_segments = await _decompose_target_group(state["target_group"], num_segments)
            logger.info("Decomposed target group into %d sub-segments", len(sub_segments))

            seen_uuids: set = set()
            for segment in sub_segments:
                if len(raw_personas) >= num_personas:
                    break

                # Fetch a large candidate pool with embedding vectors for MMR selection.
                # MMR ensures we pick the most behaviorally diverse subset of relevant
                # personas rather than clustering at the query centroid.
                pool_size = max(segment_budget * 20, 200)
                candidates_with_vecs = embedding_index.search_with_vectors(
                    segment, top_k=pool_size,
                )

                # Apply demographic hard filters: drop candidates that don't match
                # min_age / allowed_zones before MMR selection.
                if (min_age or allowed_zones) and candidates_with_vecs:
                    filtered_uuids = {
                        p.uuid for p in data_loader.search_by_embedding(
                            embedding_index, segment, count=pool_size,
                            min_age=min_age, allowed_zones=allowed_zones, country=country,
                        )
                    }
                    candidates_with_vecs = [
                        t for t in candidates_with_vecs if t[0] in filtered_uuids
                    ]

                if not candidates_with_vecs:
                    # Fallback to regular search if vector search unavailable
                    plain = data_loader.search_by_embedding(
                        embedding_index, segment, count=segment_budget,
                        min_age=min_age, allowed_zones=allowed_zones, country=country,
                    )
                    for p in plain:
                        if len(raw_personas) >= num_personas:
                            break
                        if p.uuid not in seen_uuids:
                            seen_uuids.add(p.uuid)
                            raw_personas.append(p)
                    continue

                # MMR selection: diverse + relevant, excluding already-selected personas
                selected_uuids = mmr_select(
                    candidates_with_vecs,
                    n=segment_budget,
                    excluded_uuids=seen_uuids,
                )

                if selected_uuids:
                    # Fetch full persona records for the MMR-selected UUIDs
                    segment_personas = data_loader.load_personas_by_uuids(
                        selected_uuids, country=country,
                    ) if hasattr(data_loader, "load_personas_by_uuids") else []

                    if not segment_personas:
                        # Fallback: use regular search and pick by UUID
                        all_candidates = data_loader.search_by_embedding(
                            embedding_index, segment, count=pool_size,
                            min_age=min_age, allowed_zones=allowed_zones, country=country,
                        )
                        uuid_to_persona = {p.uuid: p for p in all_candidates}
                        segment_personas = [
                            uuid_to_persona[uid]
                            for uid in selected_uuids
                            if uid in uuid_to_persona
                        ]

                    for p in segment_personas:
                        if len(raw_personas) >= num_personas:
                            break
                        if p.uuid not in seen_uuids:
                            seen_uuids.add(p.uuid)
                            raw_personas.append(p)

            # Top-up with original query if sub-segments didn't fill quota
            if len(raw_personas) < num_personas:
                top_up = data_loader.search_by_embedding(
                    embedding_index, state["target_group"], count=num_personas,
                    min_age=min_age, allowed_zones=allowed_zones, country=country,
                )
                for p in top_up:
                    if p.uuid not in seen_uuids and len(raw_personas) < num_personas:
                        seen_uuids.add(p.uuid)
                        raw_personas.append(p)

            logger.info("Diverse semantic search assembled %d personas", len(raw_personas))
        except Exception as e:
            logger.warning("Semantic search failed: %s", e)

    # Fallback 1: keyword LIKE filter — also fires when semantic returns too few
    if len(raw_personas) < state["num_personas"] and data_loader.conn:
        try:
            keywords = [
                kw.strip()
                for kw in state["target_group"].replace(",", " ").split()
                if len(kw.strip()) > 3
            ]
            raw_personas = data_loader.filter_by_keywords(
                keywords, count=state["num_personas"],
                min_age=min_age, allowed_zones=allowed_zones, country=country,
            )
            logger.info("Keyword filter returned %d personas", len(raw_personas))
        except Exception as e:
            logger.warning("Keyword filter failed: %s", e)

    # Fallback 2: random sample
    if not raw_personas:
        raw_personas = data_loader.load_sample_personas(count=state["num_personas"], country=country)
        logger.warning("Falling back to random sample: %d personas", len(raw_personas))

    enriched = await persona_hydrator.hydrate_batch(raw_personas, product_domain=product_domain, country=country)
    personas_dicts = [p.model_dump() for p in enriched]

    logger.info("Hydrated %d personas", len(personas_dicts))
    return {"personas": personas_dicts}


# ---------------------------------------------------------------------------
# Edge: dispatch_simulations  (conditional edge → returns List[Send])
# ---------------------------------------------------------------------------

def dispatch_simulations(state: SimulationState) -> List[Send]:
    """Fan-out: spawn one simulate_persona task per persona."""
    return [
        Send("simulate_persona", {
            "persona": persona,
            "flow": state["flow"],
            "simulation_id": state["simulation_id"],
            "simulation_intent": state.get("simulation_intent"),
            "calibration_params": state.get("calibration_params"),
        })
        for persona in state["personas"]
    ]


# ---------------------------------------------------------------------------
# Node: simulate_persona  (called N times in parallel via Send fan-out)
# ---------------------------------------------------------------------------

async def simulate_persona(state: PersonaSimState) -> Dict:
    """
    Run one persona through the full DAG.
    Returns a single-item list; operator.add on the parent state accumulates them.
    """
    simulator = DAGFlowSimulator()
    journey = await simulator.simulate_journey(
        state["persona"],
        state["flow"],
        simulation_intent=state.get("simulation_intent"),
        calibration_params=state.get("calibration_params"),
    )
    result = dag_journey_to_dict(journey)
    # Attach lightweight persona summary for insights attribution (used in qualitative synthesis)
    p = state["persona"]
    result["persona"] = {
        "occupation":          p.get("occupation", ""),
        "age":                 p.get("age", 0),
        "zone":                p.get("zone", ""),
        "digital_literacy":    p.get("digital_literacy", 5),
        "monthly_income_inr":  p.get("monthly_income_inr", 0),
        "behavioral_archetype": p.get("behavioral_archetype", ""),
        "employer_type":       p.get("employer_type", ""),
        "purchasing_power_tier": p.get("purchasing_power_tier", ""),
    }
    return {"journey_results": [result]}


# ---------------------------------------------------------------------------
# Node: analyze_drop_off_clusters
# ---------------------------------------------------------------------------

async def analyze_drop_off_clusters(state: SimulationState) -> Dict:
    """Embed and cluster drop-off reasonings across all persona journeys."""
    from src.core.drop_off_analyzer import analyze_drop_offs
    logger.info("analyze_drop_off_clusters: %d journeys", len(state["journey_results"]))
    result = analyze_drop_offs(state["journey_results"], top_n=3)
    logger.info(
        "Drop-off analysis complete: %d drop-offs across %d screens",
        result.get("total_drop_offs_analyzed", 0),
        len(result.get("screens", {})),
    )
    return {"drop_off_analysis": result}


# ---------------------------------------------------------------------------
# Node: analyze_completion_clusters
# ---------------------------------------------------------------------------

async def _synthesize_completion_analysis(
    completion_data: Dict[str, Any],
    flow_name: str,
    target_group: str,
) -> str:
    """LLM synthesis of why completers converted. Returns plain text paragraph."""
    total = completion_data.get("total_completers", 0)
    rate = completion_data.get("completion_rate_pct", 0.0)
    themes = completion_data.get("dominant_completion_themes", [])
    drivers = completion_data.get("conversion_drivers", {})

    screen_lines = []
    for sid, data in drivers.items():
        clusters = data.get("clusters", [])
        cluster_desc = "; ".join(
            f"[{c['cluster_id']}] {c['label']} ({c['persona_count']} personas)"
            for c in clusters if c.get("cluster_id") != -1
        )
        screen_lines.append(f"  {sid}: {cluster_desc}")

    prompt = f"""You are a senior product analyst. You've analyzed why users COMPLETED a product enrollment flow.

Flow: {flow_name}
Target group: {target_group}
Total completers: {total} ({rate:.1f}%)

Conversion drivers by screen:
{chr(10).join(screen_lines) or "  No screen-level data available."}

Dominant themes across all screens:
{", ".join(themes) if themes else "None identified."}

Write a detailed synthesis (400-600 words) explaining:
1. The PRIMARY psychological and contextual factors that drove completion
2. Which persona attributes (income, digital literacy, employer type, behavioral archetype) correlate with conversion
3. The specific moments in the flow where trust was built and commitment solidified
4. The contrast between completers and drop-offs — what differentiated them

Return ONLY plain text. No JSON. No headers."""

    try:
        return await gemini_client.generate_flash(prompt, max_tokens=12000)
    except Exception as e:
        logger.error("_synthesize_completion_analysis failed: %s", e, exc_info=True)
        return f"Completion analysis synthesis unavailable: {e}"


async def analyze_completion_clusters(state: SimulationState) -> Dict:
    """Embed and cluster completion reasonings; synthesize why users converted."""
    from src.core.drop_off_analyzer import analyze_completions
    logger.info("analyze_completion_clusters: %d journeys", len(state["journey_results"]))
    completion_data = analyze_completions(state["journey_results"], top_n=5)
    logger.info(
        "Completion analysis: %d completers (%.1f%%)",
        completion_data.get("total_completers", 0),
        completion_data.get("completion_rate_pct", 0.0),
    )
    synthesis = await _synthesize_completion_analysis(
        completion_data=completion_data,
        flow_name=state["flow"].flow_name,
        target_group=state["target_group"],
    )
    completion_data["llm_synthesis"] = synthesis
    return {"completion_analysis": completion_data}


# (generate_playbook_insights removed — replaced by analyze_user_behavior)


# ---------------------------------------------------------------------------
# Node: analyze_user_behavior  (replaces generate_playbook_insights + analyze_visual_design)
# ---------------------------------------------------------------------------

USER_BEHAVIOR_SYSTEM_PROMPT = (
    "You are a senior UX researcher who has just moderated a usability testing session "
    "with synthetic users. Your job is to write a rigorous, evidence-based behavioral "
    "analysis of each screen — exactly as you would in a formal usability test report.\n\n"
    "Ground EVERY observation in the simulation data provided. Do not speculate beyond "
    "what the data shows. Use direct quotes from user monologues as evidence. "
    "Focus on WHAT users did, WHY they did it, and WHERE they got stuck — not on "
    "visual design critique or heuristic scoring."
)


def _aggregate_screen_sim_data(journey_results: List[Dict], flow: "DAGFlow") -> Dict[str, Dict]:
    """Aggregate per-screen simulation stats from journey results. Pure function, no LLM."""
    screen_data: Dict[str, Dict[str, Any]] = {}

    for jr in journey_results:
        for d in jr.get("decisions", []):
            sid = d.get("node_id", "")
            if not sid:
                continue
            if sid not in screen_data:
                screen_data[sid] = {
                    "trust_scores": [],
                    "clarity_scores": [],
                    "value_scores": [],
                    "time_scores": [],
                    "friction_counter": Counter(),
                    "emotional_counter": Counter(),
                    "drop_off_count": 0,
                    "proceed_count": 0,
                    "drop_off_reasonings": [],
                    "proceed_reasonings": [],
                }
            entry = screen_data[sid]
            entry["trust_scores"].append(d.get("trust_score", 5))
            entry["clarity_scores"].append(d.get("clarity_score", 5))
            entry["value_scores"].append(d.get("value_perception_score", 5))
            entry["time_scores"].append(d.get("time_spent_seconds", 10))
            for fp in d.get("friction_points", []):
                if fp:
                    entry["friction_counter"][fp] += 1
            es = d.get("emotional_state", "")
            if es:
                entry["emotional_counter"][es] += 1
            outcome = d.get("decision_outcome", "")
            if outcome == "DROP_OFF":
                entry["drop_off_count"] += 1
                if d.get("reasoning") and len(entry["drop_off_reasonings"]) < 3:
                    entry["drop_off_reasonings"].append(d["reasoning"][:200])
            else:
                entry["proceed_count"] += 1
                if d.get("reasoning") and len(entry["proceed_reasonings"]) < 3:
                    entry["proceed_reasonings"].append(d["reasoning"][:200])

    result = {}
    for sid, raw in screen_data.items():
        total = raw["drop_off_count"] + raw["proceed_count"]
        _avg = lambda lst: round(sum(lst) / len(lst), 1) if lst else 0
        result[sid] = {
            "avg_trust": _avg(raw["trust_scores"]),
            "avg_clarity": _avg(raw["clarity_scores"]),
            "avg_value": _avg(raw["value_scores"]),
            "avg_time_seconds": _avg(raw["time_scores"]),
            "drop_off_count": raw["drop_off_count"],
            "proceed_count": raw["proceed_count"],
            "drop_off_rate_pct": round(raw["drop_off_count"] / total * 100, 1) if total else 0,
            "top_friction_points": [fp for fp, _ in raw["friction_counter"].most_common(5)],
            "emotional_states": dict(raw["emotional_counter"].most_common(5)),
            "sample_drop_off_reasonings": raw["drop_off_reasonings"],
            "sample_proceed_reasonings": raw["proceed_reasonings"],
        }
    return result


def _build_user_behavior_prompt(
    screen_id: str,
    node: "DAGNode",
    sim_data: Dict,
    drop_off_clusters: Optional[Dict],
    completion_clusters: Optional[Dict],
    verbatim_monologues: List[str],
) -> str:
    """Build per-screen behavioral analysis prompt for usability research output."""
    total = sim_data.get("drop_off_count", 0) + sim_data.get("proceed_count", 0)
    success_rate = round(sim_data.get("proceed_count", 0) / total * 100, 1) if total else 0

    sim_block = (
        f"Task success rate: {success_rate}%\n"
        f"Drop-off rate: {sim_data.get('drop_off_rate_pct', 0)}%\n"
        f"Average trust score: {sim_data.get('avg_trust', 'N/A')}/10\n"
        f"Average clarity score: {sim_data.get('avg_clarity', 'N/A')}/10\n"
        f"Average value perception: {sim_data.get('avg_value', 'N/A')}/10\n"
        f"Average time on screen: {sim_data.get('avg_time_seconds', 'N/A')}s\n"
        f"Top friction points: {json.dumps(sim_data.get('top_friction_points', []))}\n"
        f"Emotional states observed: {json.dumps(sim_data.get('emotional_states', {}))}"
    ) if sim_data else "No simulation data available for this screen."

    drop_block = ""
    if drop_off_clusters and drop_off_clusters.get("clusters"):
        lines = [f"  [{c.get('cluster_id')}] {c.get('label', '')} — {c.get('persona_count', 0)} users"
                 for c in drop_off_clusters["clusters"]]
        samples = [s for c in drop_off_clusters["clusters"] for s in c.get("sample_reasonings", [])[:2]]
        drop_block = (
            "\nDrop-off reasoning clusters:\n" + "\n".join(lines) +
            "\nSample drop-off reasons:\n" + "\n".join(f'  "{s}"' for s in samples[:4])
        )

    completion_block = ""
    if completion_clusters and completion_clusters.get("clusters"):
        lines = [f"  [{c.get('cluster_id')}] {c.get('label', '')} — {c.get('persona_count', 0)} users"
                 for c in completion_clusters["clusters"]]
        completion_block = "\nCompletion reasoning clusters:\n" + "\n".join(lines)

    monologue_block = ""
    if verbatim_monologues:
        monologue_block = "\nVerbatim user reactions (internal monologues):\n" + "\n".join(
            f'  "{m}"' for m in verbatim_monologues[:5]
        )

    return f"""USABILITY TEST SESSION — Screen Analysis

Screen: {screen_id} ("{node.view_name}")
Screen type: {node.node_type}
Context: {node.context_hint or 'N/A'}

BEHAVIORAL DATA FROM SIMULATION:
{sim_block}
{drop_block}
{completion_block}
{monologue_block}

You are writing a screen-level finding for a usability test report. Based on the behavioral
data above, produce a JSON object with EXACTLY this shape:
{{
  "primary_task": "<what the user needs to accomplish on this screen — 1 sentence>",
  "task_success_rate": {success_rate},
  "behavioral_observations": [
    "<specific, evidence-backed observation about what users did — e.g. 'Users with low digital literacy (score ≤5) spent 3x longer and dropped off at 60%'>",
    "<another distinct observation>"
  ],
  "confusion_signals": [
    "<where/why users got confused or stuck — quote data or monologues>"
  ],
  "decision_drivers": [
    "<what drove users to proceed — quote data or monologues>"
  ],
  "verbatim_reactions": [
    "<2-3 direct quotes from user internal monologues that best illustrate the screen experience>"
  ],
  "segment_differences": [
    "<how different user segments (income, literacy, archetype) behaved differently here>"
  ],
  "screen_verdict": "<1 sentence: the most important usability finding for this screen>"
}}
Return ONLY the JSON. No markdown fences."""


async def analyze_user_behavior(state: SimulationState) -> Dict:
    """Per-screen behavioral analysis: what users did, why, and where they got stuck.

    Replaces the former generate_playbook_insights + analyze_visual_design nodes.
    Produces usability-test-report style findings grounded in simulation data.
    """
    flow = state["flow"]
    nodes = flow.nodes
    if not nodes:
        logger.info("analyze_user_behavior: no nodes in flow, skipping")
        return {"behavior_analysis": {}}

    journey_results = state.get("journey_results", [])
    if not journey_results:
        logger.info("analyze_user_behavior: no journey results, skipping")
        return {"behavior_analysis": {}}

    sim_data_by_screen = _aggregate_screen_sim_data(journey_results, flow)

    drop_off_analysis = state.get("drop_off_analysis", {})
    drop_off_screens = drop_off_analysis.get("screens", {})

    completion_analysis = state.get("completion_analysis", {})
    completion_drivers = completion_analysis.get("conversion_drivers", {})

    # Collect verbatim monologues per screen from all persona decisions
    monologues_by_screen: Dict[str, List[str]] = {}
    for jr in journey_results:
        for d in jr.get("decisions", []):
            sid = d.get("node_id", "")
            mono = d.get("internal_monologue", "")
            if sid and mono:
                monologues_by_screen.setdefault(sid, []).append(mono[:200])

    import asyncio as _asyncio

    async def _analyze_one_screen(screen_id: str, node) -> tuple:
        sim_data = sim_data_by_screen.get(screen_id, {})
        drop_off_clusters = drop_off_screens.get(screen_id)
        completion_clusters = completion_drivers.get(screen_id)
        verbatim = monologues_by_screen.get(screen_id, [])[:5]

        prompt = _build_user_behavior_prompt(
            screen_id, node, sim_data,
            drop_off_clusters, completion_clusters, verbatim,
        )

        try:
            response = await gemini_client.generate_flash(
                prompt, system_prompt=USER_BEHAVIOR_SYSTEM_PROMPT, max_tokens=4000,
            )
            parsed = gemini_client.parse_json_response(response)
            return screen_id, parsed
        except Exception as e:
            logger.error("User behavior analysis failed for screen '%s': %s", screen_id, e)
            return screen_id, {"analysis_error": str(e)}

    tasks = [_analyze_one_screen(sid, node) for sid, node in nodes.items()]
    results_list = await _asyncio.gather(*tasks, return_exceptions=True)

    results: Dict[str, Any] = {}
    for item in results_list:
        if isinstance(item, Exception):
            logger.error("analyze_user_behavior task exception: %s", item)
            continue
        screen_id, data = item
        results[screen_id] = data

    logger.info("analyze_user_behavior complete for %d screens", len(results))
    return {"behavior_analysis": results}


# ---------------------------------------------------------------------------
# Persona details builder (pure data, no LLM)
# ---------------------------------------------------------------------------

def _build_persona_details(journey_results: List[Dict], personas: List[Dict]) -> List[Dict]:
    """
    Build full per-persona profiles with screen-level monologues.

    Merges lightweight journey persona summary with full persona dict from state["personas"].
    """
    persona_map = {p["uuid"]: p for p in personas if p.get("uuid")}
    result = []
    for jr in journey_results:
        pid = jr.get("persona_uuid", "")
        full_p = persona_map.get(pid, jr.get("persona", {}))
        screen_monologues = [
            {
                "screen_id": d.get("node_id", ""),
                "view_name": d.get("view_name", ""),
                "internal_monologue": d.get("internal_monologue", ""),
                "reasoning": d.get("reasoning", ""),
                "emotional_state": d.get("emotional_state", ""),
                "trust_score": d.get("trust_score"),
                "clarity_score": d.get("clarity_score"),
                "value_score": d.get("value_perception_score"),
                "time_seconds": d.get("time_spent_seconds"),
                "friction_points": d.get("friction_points", []),
                "selected_choice": d.get("selected_choice", ""),
                "decision_outcome": d.get("decision_outcome", ""),
            }
            for d in jr.get("decisions", [])
        ]
        outcome = (
            "completed"
            if jr.get("completed_flow")
            else f"dropped_off_at_{jr.get('dropped_off_at_node', 'unknown')}"
        )
        result.append({
            "persona_uuid": pid,
            "demographics": {
                "occupation": full_p.get("occupation"),
                "age": full_p.get("age"),
                "sex": full_p.get("sex"),
                "zone": full_p.get("zone"),
                "state": full_p.get("state"),
                "district": full_p.get("district"),
                "monthly_income_inr": full_p.get("monthly_income_inr"),
                "digital_literacy": full_p.get("digital_literacy"),
                "behavioral_archetype": full_p.get("behavioral_archetype"),
                "purchasing_power_tier": full_p.get("purchasing_power_tier"),
                "employer_type": full_p.get("employer_type"),
                "primary_device": full_p.get("primary_device"),
                "family_size": full_p.get("family_size"),
                "existing_health_conditions": full_p.get("existing_health_conditions"),
                "current_insurance": full_p.get("current_insurance"),
                "emi_comfort": full_p.get("emi_comfort"),
                "marital_status": full_p.get("marital_status"),
                "education_level": full_p.get("education_level"),
                "first_language": full_p.get("first_language"),
            },
            "professional_background": (full_p.get("professional_persona") or "")[:500],
            "cultural_background": (full_p.get("cultural_background") or "")[:300],
            "outcome": outcome,
            "key_selections": jr.get("key_selections", {}),
            "final_price_inr": jr.get("final_price_inr"),
            "total_time_seconds": jr.get("total_time_seconds"),
            "overall_monologue": jr.get("overall_monologue", ""),
            "screen_monologues": screen_monologues,
        })
    return result


# ---------------------------------------------------------------------------
# Power user archetype synthesis
# ---------------------------------------------------------------------------

async def _synthesize_power_users(
    completion_analysis: Dict[str, Any],
    journey_results: List[Dict],
    flow_name: str,
    target_group: str,
) -> Dict:
    """Identify power user archetypes from completers. Returns JSON dict."""
    completers = [jr for jr in journey_results if jr.get("completed_flow")]
    rate = completion_analysis.get("completion_rate_pct", 0.0)

    persona_lines = []
    for jr in completers[:20]:
        p = jr.get("persona", {})
        persona_lines.append(
            f"  {p.get('occupation','?')}, {p.get('age','?')}yo, {p.get('zone','?')}, "
            f"income=₹{p.get('monthly_income_inr',0):,}, literacy={p.get('digital_literacy','?')}/10, "
            f"archetype={p.get('behavioral_archetype','?')}, employer={p.get('employer_type','?')}, "
            f"plan={jr.get('key_selections',{}).get('plan','?')}, time={jr.get('total_time_seconds',0)}s"
        )

    drivers = completion_analysis.get("conversion_drivers", {})
    driver_lines = []
    for sid, data in drivers.items():
        themes = [c.get("governing_theme", "") for c in data.get("clusters", []) if c.get("cluster_id") != -1]
        driver_lines.append(f"  {sid}: {', '.join(themes)}")

    prompt = f"""You are an expert product analyst and growth strategist.

Flow: {flow_name}
Target group: {target_group}
Completion rate: {rate:.1f}%

Completion analysis synthesis:
{completion_analysis.get("llm_synthesis", "Not available")}

Conversion driver themes by screen:
{chr(10).join(driver_lines) or "  No screen data."}

Completed personas (demographics + outcomes):
{chr(10).join(persona_lines) or "  No completer data."}

Identify the POWER USER archetypes — the segments for whom this flow works exceptionally well.

Return a JSON object with this exact shape:
{{
  "power_user_archetypes": [
    {{
      "archetype_name": "<3-5 word name, e.g. 'Urban Salaried Tech Professional'>",
      "defining_traits": {{
        "income_range": "<e.g. ₹60,000-₹1,20,000/mo>",
        "digital_literacy": "<e.g. 7-10/10>",
        "employer_type": "<e.g. Private Sector / Tech>",
        "zone": "<Urban|Semi-Urban|Rural>",
        "behavioral_archetype": "<e.g. 'The Pragmatist'>",
        "age_range": "<e.g. 28-40>"
      }},
      "why_they_convert": "<3-4 sentences>",
      "what_resonates": ["<flow element 1>", "<flow element 2>"],
      "conversion_rate_estimate": "<e.g. '75-85% estimated completion rate'>",
      "persona_count_in_sample": <int>
    }}
  ],
  "flow_strengths_for_power_users": ["<strength 1>", "<strength 2>"],
  "acquisition_recommendation": "<1-2 sentences: which channels/campaigns would best reach these power users>"
}}
Return ONLY JSON. No markdown."""

    try:
        response = await gemini_client.generate_flash(prompt, max_tokens=8000)
        parsed = gemini_client.parse_json_response(response)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected dict, got {type(parsed)}")
        return parsed
    except Exception as e:
        logger.error("_synthesize_power_users failed: %s", e, exc_info=True)
        return {"power_user_archetypes": [], "flow_strengths_for_power_users": [], "acquisition_recommendation": str(e)}


# ---------------------------------------------------------------------------
# Flow assessment synthesis
# ---------------------------------------------------------------------------

async def _synthesize_flow_assessment(
    quant: Dict,
    completion_analysis: Dict[str, Any],
    drop_off_analysis: Dict[str, Any],
    flow_name: str,
    target_group: str,
    expected_completion_rate_pct: Optional[float] = None,
) -> Dict:
    """Usability test flow assessment. Returns JSON dict."""
    summary = quant.get("summary", {})
    rate = summary.get("completion_rate_pct", 0.0)
    top_friction = quant.get("top_friction_points", [])[:5]
    screen_metrics = quant.get("screen_metrics", {})
    funnel = quant.get("funnel_drop_off", [])[:3]

    baseline_note = (
        f"Expected baseline: {expected_completion_rate_pct:.0f}%"
        if expected_completion_rate_pct is not None
        else "Expected baseline: not provided"
    )

    screen_metric_lines = "\n".join(
        f"  {sid}: trust={m.get('avg_trust')}, clarity={m.get('avg_clarity')}, value={m.get('avg_value')}"
        for sid, m in list(screen_metrics.items())[:8]
    )

    prompt = f"""You are a senior UX researcher writing the executive assessment section of a usability test report.

Product flow under test: {flow_name}
Target users: {target_group}
Task completion rate: {rate:.1f}%
{baseline_note}

Highest drop-off screens: {json.dumps(funnel)}
Most reported friction points: {json.dumps(top_friction)}
Per-screen experience scores (trust / clarity / value perception):
{screen_metric_lines or "  Not available."}

Completion analysis synthesis:
{completion_analysis.get("llm_synthesis", "Not available")}

Write a structured usability assessment grounded in the data above. Return JSON:
{{
  "overall_verdict": "<one sentence usability verdict — e.g. 'Flow has critical task completion barriers at plan selection that prevent 60% of users from finishing'>",
  "what_works": [
    {{"element": "<specific flow element or screen>", "why": "<evidence-backed reason it works>", "for_whom": "<which user segment benefits most>"}}
  ],
  "what_needs_fixing": [
    {{"element": "<screen or task step>", "problem": "<root cause from behavioral data>", "for_whom": "<affected segment>", "fix": "<concrete product/content change>", "priority": "P0|P1|P2"}}
  ],
  "quick_wins": [
    {{"change": "<low-effort, high-impact change>", "expected_uplift": "<e.g. +5-8% task completion>"}}
  ],
  "usability_score": <int 0-10, overall usability of this flow>,
  "emotional_journey_map": {{
    "completers": "<aggregate emotional arc observed in completing users — e.g. 'curious → cautious → confident → committed'>",
    "drop_offs": "<aggregate emotional arc of users who abandoned — e.g. 'curious → confused → overwhelmed → abandoned'>"
  }},
  "cognitive_load_assessment": [
    {{"screen_id": "<str>", "load_level": "low|medium|high", "reason": "<specific reason from data>"}}
  ]
}}
Return ONLY JSON."""

    try:
        response = await gemini_client.generate_flash(prompt, max_tokens=8000)
        parsed = gemini_client.parse_json_response(response)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected dict, got {type(parsed)}")
        return parsed
    except Exception as e:
        logger.error("_synthesize_flow_assessment failed: %s", e, exc_info=True)
        return {"overall_verdict": f"Flow assessment unavailable: {e}"}


# ---------------------------------------------------------------------------
# Node: generate_insights
# ---------------------------------------------------------------------------

async def generate_insights(state: SimulationState) -> Dict:
    """
    Translate raw journey_results into a usability test report JSON.

    Two-phase synthesis:
      1. Quantitative metrics — computed programmatically (no LLM)
      2. Three concurrent LLM calls: qualitative synthesis, power users, flow assessment
    """
    results = state["journey_results"]
    completion_analysis = state.get("completion_analysis", {})
    logger.info("generate_insights: %d results", len(results))

    try:
        quant = _compute_quantitative_metrics(results)
        logger.info("Quant computed: completion=%.1f%%", quant.get("summary", {}).get("completion_rate_pct", 0))
    except Exception as e:
        logger.error("Quant metrics failed: %s", e, exc_info=True)
        quant = {
            "error": str(e),
            "summary": {
                "total_personas": len(results),
                "completed": 0,
                "dropped_off": len(results),
                "completion_rate_pct": 0.0,
                "avg_time_to_complete_seconds": 0,
                "dominant_plan": "N/A",
                "dominant_plan_pct": 0.0,
            },
            "plan_distribution": {},
            "addon_adoption": {"with_addon": {"count": 0, "pct": 0.0}, "skipped": {"count": 0, "pct": 0.0}},
            "funnel_drop_off": [],
            "top_friction_points": [],
            "screen_metrics": {},
        }

    # Three concurrent LLM synthesis calls
    import asyncio as _asyncio

    qual_fallback = {
        "executive_summary": (
            f"Usability test completed with {len(results)} synthetic users. "
            f"Task completion rate: {quant.get('summary', {}).get('completion_rate_pct', 0):.1f}%. "
            "LLM qualitative synthesis unavailable."
        ),
        "usability_findings": [],
        "user_mental_models": {"expectations": [], "gaps_found": [], "surprising_behaviors": []},
        "behavioral_insights": [],
        "segment_analysis": {"summary": "LLM synthesis unavailable"},
        "persona_journeys": [],
    }

    try:
        qual_result, power_result, assess_result = await _asyncio.gather(
            _synthesize_qualitative_insights(
                results, quant, state["flow"],
                expected_completion_rate_pct=state.get("expected_completion_rate_pct"),
            ),
            _synthesize_power_users(
                completion_analysis, results,
                state["flow"].flow_name, state["target_group"],
            ),
            _synthesize_flow_assessment(
                quant, completion_analysis, state.get("drop_off_analysis", {}),
                state["flow"].flow_name, state["target_group"],
                state.get("expected_completion_rate_pct"),
            ),
        )
        logger.info("All three synthesis calls complete")
    except Exception as e:
        logger.error("Synthesis gather failed: %s", e, exc_info=True)
        qual_result = qual_fallback
        power_result = {"power_user_archetypes": []}
        assess_result = {"overall_verdict": "Assessment unavailable"}

    qualitative = qual_result if isinstance(qual_result, dict) else qual_fallback
    power_users_result = power_result if isinstance(power_result, dict) else {"power_user_archetypes": []}
    flow_assessment_result = assess_result if isinstance(assess_result, dict) else {"overall_verdict": "Assessment unavailable"}

    # Build persona details (pure data, no LLM)
    persona_details = _build_persona_details(results, state.get("personas", []))

    logger.debug("Assembling final insights dict")
    insights: Dict[str, Any] = {
        "simulation_id": state["simulation_id"],
        "flow_id": state["flow"].flow_id,
        "flow_name": state["flow"].flow_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **quant,
        **qualitative,
        "drop_off_analysis": state.get("drop_off_analysis", {}),
        "behavior_analysis": state.get("behavior_analysis", {}),
        "completion_analysis": completion_analysis,
        "power_users": power_users_result,
        "flow_assessment": flow_assessment_result,
        "persona_details": persona_details,
    }
    logger.info("insights_ready — keys: %s", list(insights.keys()))
    return {"insights": insights}


# ---------------------------------------------------------------------------
# Quantitative metrics (no LLM)
# ---------------------------------------------------------------------------

def _compute_quantitative_metrics(results: List[Dict]) -> Dict:
    total = len(results)
    if total == 0:
        return {"error": "No simulation results"}

    completed = [r for r in results if r.get("completed_flow")]
    dropped   = [r for r in results if not r.get("completed_flow")]

    # Plan distribution
    plan_counts: Dict[str, int] = {}
    addon_with = 0
    addon_skip = 0
    for r in completed:
        plan = r.get("key_selections", {}).get("plan", "Unknown")
        plan_counts[plan] = plan_counts.get(plan, 0) + 1
        addon = r.get("key_selections", {}).get("addon", "")
        if addon and "none" not in addon.lower() and "skipped" not in addon.lower():
            addon_with += 1
        else:
            addon_skip += 1

    # Drop-off by screen
    drop_by_screen: Dict[str, int] = {}
    for r in dropped:
        screen = r.get("dropped_off_at_node") or "unknown"
        drop_by_screen[screen] = drop_by_screen.get(screen, 0) + 1

    funnel_drop_off = sorted(
        [
            {
                "screen_id": s,
                "drop_offs": c,
                "drop_off_pct": round(c / total * 100, 1),
            }
            for s, c in drop_by_screen.items()
        ],
        key=lambda x: -x["drop_offs"],
    )

    # Average time for completers
    avg_time = (
        round(sum(r.get("total_time_seconds", 0) for r in completed) / len(completed), 1)
        if completed else 0
    )

    # Friction frequency across all decisions
    friction_freq: Dict[str, int] = {}
    for r in results:
        for d in r.get("decisions", []):
            for fp in d.get("friction_points", []):
                if fp and len(fp) > 5:
                    key = fp[:100].lower().strip()
                    friction_freq[key] = friction_freq.get(key, 0) + 1

    top_friction = [
        {"friction": k, "frequency": v}
        for k, v in sorted(friction_freq.items(), key=lambda x: -x[1])[:8]
    ]

    # Per-screen average trust / clarity / value
    screen_scores: Dict[str, Dict[str, list]] = {}
    for r in results:
        for d in r.get("decisions", []):
            sid = d.get("node_id", "")
            if sid not in screen_scores:
                screen_scores[sid] = {"trust": [], "clarity": [], "value": [], "time": []}
            screen_scores[sid]["trust"].append(d.get("trust_score", 5))
            screen_scores[sid]["clarity"].append(d.get("clarity_score", 5))
            screen_scores[sid]["value"].append(d.get("value_perception_score", 5))
            screen_scores[sid]["time"].append(d.get("time_spent_seconds", 10))

    screen_metrics = {
        sid: {
            "avg_trust":   round(sum(v["trust"]) / len(v["trust"]), 1),
            "avg_clarity": round(sum(v["clarity"]) / len(v["clarity"]), 1),
            "avg_value":   round(sum(v["value"]) / len(v["value"]), 1),
            "avg_time_s":  round(sum(v["time"]) / len(v["time"]), 1),
            "sample_size": len(v["trust"]),
        }
        for sid, v in screen_scores.items()
    }

    dominant_plan = max(plan_counts, key=plan_counts.get) if plan_counts else "N/A"
    dominant_pct  = round(plan_counts.get(dominant_plan, 0) / len(completed) * 100, 1) if completed else 0

    # Confidence intervals — simple margin of error estimate (P2)
    # Using 80% confidence normal approximation for a proportion
    import math
    completion_rate = len(completed) / total if total > 0 else 0
    # z=1.28 for 80% CI, z=1.96 for 95% CI
    z = 1.28
    margin_of_error_pct = round(z * math.sqrt(completion_rate * (1 - completion_rate) / total) * 100, 1) if total > 1 else 50.0
    recommended_sample = max(30, total)  # suggest at least 30 for ±8% error

    return {
        "summary": {
            "total_personas":              total,
            "completed":                   len(completed),
            "dropped_off":                 len(dropped),
            "completion_rate_pct":         round(completion_rate * 100, 1),
            "avg_time_to_complete_seconds": avg_time,
            "dominant_plan":               dominant_plan,
            "dominant_plan_pct":           dominant_pct,
        },
        "sample_quality": {
            "sample_size":          total,
            "margin_of_error_pct":  margin_of_error_pct,
            "confidence_level":     "80%",
            "note": (
                f"Results are directional. At n={total}, completion rate has ±{margin_of_error_pct}% uncertainty. "
                f"Run {recommended_sample}+ personas for ±8% error at 80% confidence."
            ) if total < 30 else (
                f"Sample size of {total} is adequate for directional insights at 80% confidence (±{margin_of_error_pct}%)."
            ),
        },
        "plan_distribution": {
            plan: {
                "count": count,
                "pct": round(count / len(completed) * 100, 1) if completed else 0,
            }
            for plan, count in sorted(plan_counts.items(), key=lambda x: -x[1])
        },
        "addon_adoption": {
            "with_addon": {
                "count": addon_with,
                "pct": round(addon_with / len(completed) * 100, 1) if completed else 0,
            },
            "skipped": {
                "count": addon_skip,
                "pct": round(addon_skip / len(completed) * 100, 1) if completed else 0,
            },
        },
        "funnel_drop_off":  funnel_drop_off,
        "top_friction_points": top_friction,
        "screen_metrics":   screen_metrics,
    }


# ---------------------------------------------------------------------------
# Qualitative synthesis (LLM)
# ---------------------------------------------------------------------------

async def _synthesize_qualitative_insights(
    results: List[Dict],
    quant: Dict,
    flow: DAGFlow,
    expected_completion_rate_pct: Optional[float] = None,
) -> Dict:
    """LLM synthesis: usability findings, mental models, behavioral patterns, persona stories."""

    # Compact journey summaries for the LLM (cap at 20 to stay in token budget)
    journey_summaries = []
    for r in results[:20]:
        try:
            path = " → ".join(
                f"{d.get('view_name','?')}:{d.get('selected_choice','?')}[{d.get('emotional_state','?')}]"
                for d in r.get("decisions", [])
            )
            journey_summaries.append(
                f"{'✅' if r.get('completed_flow') else '❌'} "
                f"plan={r.get('key_selections', {}).get('plan', '?')} "
                f"time={r.get('total_time_seconds', 0)}s | {path[:250]}"
            )
        except Exception:
            journey_summaries.append(f"{'✅' if r.get('completed_flow') else '❌'} [summary unavailable]")

    monologues = [
        r.get("overall_monologue", "")[:300]
        for r in results
        if r.get("overall_monologue")
    ][:8]

    # Build persona demographic summary for attribution
    persona_profiles = []
    for r in results[:20]:
        p = r.get("persona", {})
        if p:
            persona_profiles.append(
                f"  {p.get('occupation','?')}, {p.get('age','?')}yo, {p.get('zone','?')}, "
                f"literacy={p.get('digital_literacy','?')}/10, income=₹{p.get('monthly_income_inr',0):,}, "
                f"archetype={p.get('behavioral_archetype','?')}, "
                f"{'✅ completed' if r.get('completed_flow') else '❌ dropped at ' + str(r.get('dropped_off_at_node','?'))}"
            )
    persona_profile_block = "\n".join(persona_profiles) if persona_profiles else "Not available"

    # Real-world baseline calibration block
    baseline_block = ""
    if expected_completion_rate_pct is not None:
        simulated_rate = quant.get("summary", {}).get("completion_rate_pct", 0)
        delta = round(simulated_rate - expected_completion_rate_pct, 1)
        direction = "above" if delta >= 0 else "below"
        baseline_block = (
            f"\nREAL-WORLD BASELINE: The client's real-world completion is approximately "
            f"{expected_completion_rate_pct:.0f}%. Simulation produced {simulated_rate:.1f}% — "
            f"{abs(delta)}pp {direction} baseline. Reference this in your executive summary."
        )

    prompt = f"""You are a senior UX researcher writing the findings section of a usability test report for "{flow.flow_name}".{baseline_block}

Your job is to synthesise what synthetic users DID, FELT, and STRUGGLED WITH — not to evaluate design aesthetics.
Ground every finding in the behavioral data below. Use direct quotes from user voices as evidence.

TASK COMPLETION METRICS:
{json.dumps(quant.get("summary", {}), indent=2)}

Plan distribution: {json.dumps(quant.get("plan_distribution", {}), indent=2)}
Top friction points: {json.dumps(quant.get("top_friction_points", [])[:6], indent=2)}
Highest drop-off screens: {json.dumps(quant.get("funnel_drop_off", [])[:6], indent=2)}

PARTICIPANT PROFILES:
{persona_profile_block}

INDIVIDUAL SESSION PATHS (first {len(journey_summaries)} of {len(results)} total):
{chr(10).join(journey_summaries)}

PARTICIPANT VOICES (verbatim internal monologues from simulated users):
{chr(10).join(f'"{m}"' for m in monologues) or "None available."}

Produce a JSON object with EXACTLY these top-level keys:

{{
  "executive_summary": "<3-4 sentence usability test report summary a product team would present to stakeholders: task completion rate, key barriers found, which user segments struggled most, overall usability verdict>",

  "usability_findings": [
    {{
      "severity": "critical|major|minor",
      "type": "task_failure|confusion|unexpected_behavior|trust_issue|friction_point",
      "screen": "<screen name>",
      "finding": "<what users did or failed to do — describe the behavior, not the design>",
      "evidence": "<direct quote or specific observation from simulation data>",
      "affected_segments": ["<which user types experienced this>"],
      "recommendation": "<product/content/flow change that would address the root cause — frame as a behavioral fix, not a UI design fix>"
    }}
  ],

  "user_mental_models": {{
    "expectations": ["<what users expected to happen or find at each step — based on monologues>"],
    "gaps_found": ["<where reality diverged from user expectations — specific examples>"],
    "surprising_behaviors": ["<unexpected user actions observed that reveal something important about the user model>"]
  }},

  "behavioral_insights": [
    "<specific, data-backed behavioral pattern tied to persona attributes — e.g. 'Users with digital_literacy < 5 spent 2x longer at plan selection and dropped off 80% of the time'>",
    "<another insight cross-referencing archetype, income tier, or emotional state>",
    "..."
  ],

  "segment_analysis": {{
    "summary": "<2-3 sentence description of which user segments completed vs dropped off and why>",
    "high_propensity_segment": "<segment most likely to complete — describe occupation, income, digital literacy, behavioral archetype, and why they succeed>",
    "low_propensity_segment": "<segment most likely to abandon — describe specific barriers they face in behavioral terms>"
  }},

  "persona_journeys": [
    {{
      "persona_type": "<occupation / archetype label>",
      "plan_chosen": "<plan or 'dropped off at [screen]'>",
      "key_decision_moment": "<the exact screen and what triggered their decision — be specific, quote their monologue>",
      "emotional_arc": "<e.g. 'curious → anxious → resigned → abandoned'>"
    }}
  ]
}}

Return ONLY the JSON. No markdown fences, no explanation outside the JSON."""

    try:
        response = await gemini_client.generate_pro(prompt, max_tokens=20000)
        parsed = gemini_client.parse_json_response(response)
        if not isinstance(parsed, dict):
            raise ValueError(f"LLM returned non-dict type: {type(parsed)}")
        return parsed
    except Exception as e:
        logger.error("Qualitative synthesis failed: %s", e, exc_info=True)
        return {
            "executive_summary": (
                f"Usability test completed with {len(results)} synthetic users. "
                f"Task completion rate: {quant.get('summary', {}).get('completion_rate_pct', 0):.1f}%. "
                f"LLM qualitative synthesis unavailable: {e}"
            ),
            "usability_findings": [],
            "user_mental_models": {"expectations": [], "gaps_found": [], "surprising_behaviors": []},
            "behavioral_insights": [],
            "segment_analysis": {"summary": "LLM synthesis unavailable"},
            "persona_journeys": [],
        }


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_simulation_graph() -> StateGraph:
    """Assemble the LangGraph orchestration graph."""
    graph = StateGraph(SimulationState)

    graph.add_node("load_and_hydrate_personas", load_and_hydrate_personas)
    graph.add_node("simulate_persona", simulate_persona)
    graph.add_node("analyze_drop_off_clusters", analyze_drop_off_clusters)
    graph.add_node("analyze_completion_clusters", analyze_completion_clusters)
    graph.add_node("analyze_user_behavior", analyze_user_behavior)
    graph.add_node("generate_insights", generate_insights)

    graph.add_edge(START, "load_and_hydrate_personas")

    # Fan-out: each persona gets its own Send → simulate_persona runs in parallel
    graph.add_conditional_edges(
        "load_and_hydrate_personas",
        dispatch_simulations,
        ["simulate_persona"],
    )

    # Fan-in: drop-off clusters → completion clusters → behavior analysis → insights
    graph.add_edge("simulate_persona", "analyze_drop_off_clusters")
    graph.add_edge("analyze_drop_off_clusters", "analyze_completion_clusters")
    graph.add_edge("analyze_completion_clusters", "analyze_user_behavior")
    graph.add_edge("analyze_user_behavior", "generate_insights")
    graph.add_edge("generate_insights", END)

    return graph


# ---------------------------------------------------------------------------
# Orchestrator class
# ---------------------------------------------------------------------------

class SimulationOrchestrator:
    """Compiled LangGraph graph with MemorySaver checkpointing and streaming."""

    def __init__(self):
        self.checkpointer = MemorySaver()
        self.app = build_simulation_graph().compile(checkpointer=self.checkpointer)

    def _initial_state(
        self,
        simulation_id: str,
        flow: DAGFlow,
        target_group: str,
        num_personas: int,
        max_concurrent: int,
        expected_completion_rate_pct: Optional[float] = None,
        simulation_intent: Optional[Dict] = None,
        preloaded_personas: Optional[List[Dict]] = None,
        product_domain: str = "fintech",
        country: str = "IN",
        calibration_params: Optional[Dict] = None,
    ) -> SimulationState:
        return {
            "simulation_id": simulation_id,
            "flow": flow,
            "target_group": target_group,
            "num_personas": num_personas,
            "max_concurrent": max_concurrent,
            "expected_completion_rate_pct": expected_completion_rate_pct,
            "simulation_intent": simulation_intent,
            "product_domain": product_domain,
            "country": country,
            "personas": preloaded_personas or [],
            "journey_results": [],
            "drop_off_analysis": {},
            "completion_analysis": {},
            "behavior_analysis": {},
            "insights": {},
            "calibration_params": calibration_params,
        }

    async def load_personas(
        self,
        target_group: str,
        num_personas: int,
        simulation_intent: Optional[Dict] = None,
        product_domain: str = "fintech",
        country: str = "IN",
    ) -> List[Dict]:
        """
        Load and hydrate personas without running the full simulation graph.
        Used by MultiFlowOrchestrator to share one persona set across all flows.
        """
        state: Dict[str, Any] = {
            "target_group": target_group,
            "num_personas": num_personas,
            "simulation_intent": simulation_intent,
            "product_domain": product_domain,
            "country": country,
            "personas": [],
        }
        result = await load_and_hydrate_personas(state)
        return result.get("personas", [])

    async def run(
        self,
        simulation_id: str,
        flow: DAGFlow,
        target_group: str,
        num_personas: int,
        max_concurrent: int = 3,
        expected_completion_rate_pct: Optional[float] = None,
        simulation_intent: Optional[Dict] = None,
        preloaded_personas: Optional[List[Dict]] = None,
        product_domain: str = "fintech",
        country: str = "IN",
        calibration_params: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Run full simulation and return final insights dict (blocking)."""
        config = {"configurable": {"thread_id": simulation_id}}
        state  = self._initial_state(simulation_id, flow, target_group, num_personas, max_concurrent, expected_completion_rate_pct, simulation_intent, preloaded_personas, product_domain, country, calibration_params)
        final  = await self.app.ainvoke(state, config=config)
        return final["insights"]

    async def run_state(
        self,
        simulation_id: str,
        flow: DAGFlow,
        target_group: str,
        num_personas: int,
        max_concurrent: int = 3,
        expected_completion_rate_pct: Optional[float] = None,
        simulation_intent: Optional[Dict] = None,
        preloaded_personas: Optional[List[Dict]] = None,
        product_domain: str = "fintech",
        country: str = "IN",
        calibration_params: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Run full simulation and return the complete LangGraph state dict.
        Used by CalibrationEngine to access journey_results alongside insights.
        External callers should prefer run() which returns the insights dict directly.
        """
        config = {"configurable": {"thread_id": simulation_id}}
        state  = self._initial_state(simulation_id, flow, target_group, num_personas, max_concurrent, expected_completion_rate_pct, simulation_intent, preloaded_personas, product_domain, country, calibration_params)
        return await self.app.ainvoke(state, config=config)

    async def stream_events(
        self,
        simulation_id: str,
        flow: DAGFlow,
        target_group: str,
        num_personas: int,
        max_concurrent: int = 3,
        expected_completion_rate_pct: Optional[float] = None,
        simulation_intent: Optional[Dict] = None,
        preloaded_personas: Optional[List[Dict]] = None,
        product_domain: str = "fintech",
        country: str = "IN",
        calibration_params: Optional[Dict] = None,
    ):
        """
        Async generator that yields NDJSON strings.

        Consumers (FastAPI StreamingResponse) call:
            async for line in orchestrator.stream_events(...):
                yield line
        """
        config = {"configurable": {"thread_id": simulation_id}}
        state  = self._initial_state(simulation_id, flow, target_group, num_personas, max_concurrent, expected_completion_rate_pct, simulation_intent, preloaded_personas, product_domain, country, calibration_params)

        yield json.dumps({
            "type": "started",
            "data": {
                "simulation_id": simulation_id,
                "flow_id": flow.flow_id,
                "flow_name": flow.flow_name,
                "num_personas": num_personas,
            },
        }) + "\n"

        try:
            async for event in self.app.astream_events(state, config=config, version="v2"):
                etype = event.get("event", "")
                ename = event.get("name", "")
                edata = event.get("data", {})

                if etype == "on_chain_end" and ename == "load_and_hydrate_personas":
                    count = len(edata.get("output", {}).get("personas", []))
                    yield json.dumps({
                        "type": "personas_loaded",
                        "data": {"count": count},
                    }) + "\n"

                elif etype == "on_chain_end" and ename == "simulate_persona":
                    results = edata.get("output", {}).get("journey_results", [])
                    if results:
                        r = results[0]
                        yield json.dumps({
                            "type": "persona_complete",
                            "data": {
                                "persona_uuid":        r.get("persona_uuid", ""),
                                "completed":           r.get("completed_flow", False),
                                "plan":                r.get("key_selections", {}).get("plan", ""),
                                "addon":               r.get("key_selections", {}).get("addon", ""),
                                "total_time_seconds":  r.get("total_time_seconds", 0),
                                "path_taken":          r.get("path_taken", []),
                                "drop_off_at":         r.get("dropped_off_at_node"),
                            },
                        }) + "\n"

                elif etype == "on_chain_end" and ename == "generate_insights":
                    insights = edata.get("output", {}).get("insights", {})
                    yield json.dumps({
                        "type": "insights_ready",
                        "data": insights,
                    }) + "\n"

        except Exception as e:
            yield json.dumps({
                "type": "error",
                "data": {"message": str(e)},
            }) + "\n"


# Global singleton
simulation_orchestrator = SimulationOrchestrator()
