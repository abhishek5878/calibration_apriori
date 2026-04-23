#!/usr/bin/env python3
"""
Multi-iteration calibration runner with synthetic feedback loop.

This script runs the full calibration pipeline across multiple iterations.
Each iteration applies the calibration params from the previous iteration
to probabilistically adjust journey outcomes — simulating what the LLM
would produce if it actually ran with the new scoring offsets.

This synthetic feedback allows true convergence without live LLM calls.

Usage:
  python3 scripts/run_calibration_iterations.py

Algorithm per iteration:
  1. Start from blended batch journeys (40% opt + 60% pess)
  2. Apply current calibration params via synthetic re-sampling
     (scoring offsets shift per-node drop-off probability)
  3. Fetch real analytics (once, cached)
  4. Compute node deltas (sim vs real)
  5. Compute new calibration params
  6. Save full RunObservation to calibration_runs/
  7. Print convergence report

For live LLM calibration (no synthetic feedback needed), use:
  POST /api/v1/calibration/run  (calls calibration_engine.run_calibration())
"""

import asyncio
import copy
from collections import deque
from datetime import datetime
import json
import math
import random
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.calibration.analytics.csv_connector import CSVConnector
from src.calibration.analytics.base import date_range_from_config
from src.calibration.config_store import calibration_config_store
from src.calibration.delta_computer import build_delta_report, compute_node_deltas
from src.calibration.emotion_analyzer import emotion_analyzer
from src.calibration.event_mapper import EventMapper
from src.calibration.metrics_extractor import RealMetricsExtractor, SimulatedMetricsExtractor
from src.calibration.models import CalibrationParams, RunObservation
from src.calibration.parameter_adjuster import parameter_adjuster
from src.calibration.run_store import calibration_run_store
from src.core.dag_flow import dag_flow_from_dict
from src.utils.config import BASE_DIR

DAG_CONFIG_PATH = "product_flow/loop_health/dag_config.json"

_PESSIMISTIC = BASE_DIR / "simulation_output" / "loop_health_batch_20260222_145053_detailed.json"
_OPTIMISTIC  = BASE_DIR / "simulation_output" / "loop_health_batch_20260222_155943_detailed.json"

# Real analytics say 40% complete → blend 40% optimistic + 60% pessimistic per iter.
# This gives a stable, mixed signal each iteration instead of alternating extremes.
# Both batches have 20 personas → sample proportionally: 8 from optimistic, 12 from pessimistic.
NUM_ITERATIONS = 100
_OPTIMISTIC_FRACTION = 0.40   # matches real completion rate of 40%

# ── Phase 2: recursive node-level calibration ─────────────────────────────────
# After Phase 1 converges to its offline floor, Phase 2 tunes each high-delta
# node in isolation, traversing the DAG in REVERSE topological order (last nodes
# first) to avoid upstream cascade contaminating downstream signals.
#
# Autoresearch parallel: "keep if val_bpb improved, else git reset."
# Here: keep focused params if they improve global best_calib_delta, else discard.
MAX_FOCUSED_ITER    = 25       # iterations per node in Phase 2
FOCUSED_SENSITIVITY = 0.45    # 2× Phase 1 sensitivity — larger steps to cross thresholds
PHASE2_MIN_DELTA    = 4.0     # only recurse on nodes with delta > this (percentage points)

SEV_ICON = {"ok": "✅", "moderate": "⚠️ ", "critical": "🔴"}


def _load_journeys(batch_path: Path) -> list:
    with batch_path.open() as f:
        data = json.load(f)
    journeys = []
    for run in data["runs"]:
        j = run["journey"]
        decisions = []
        for d in j.get("decisions", []):
            decisions.append({
                "node_id": d["node_id"],
                "view_name": d.get("view_name", ""),
                "node_type": d.get("node_type", "LINEAR"),
                "step_type": d.get("step_type", "MANDATORY"),
                "selected_choice": d.get("selected_choice", ""),
                "decision_outcome": d.get("decision_outcome", ""),
                "trust_score": d.get("trust_score", 5),
                "clarity_score": d.get("clarity_score", 5),
                "value_perception_score": d.get("value_perception_score", 5),
                "time_spent_seconds": d.get("time_spent_seconds", 10),
                "friction_points": d.get("friction_points", []),
                "emotional_state": d.get("emotional_state", "neutral"),
                "drop_off_reason": d.get("drop_off_reason"),
            })
        journeys.append({
            "persona_uuid": j.get("persona_uuid", ""),
            "flow_id": data["batch_metadata"].get("flow_id", ""),
            "completed_flow": j.get("completed_flow", False),
            "path_taken": j.get("path_taken", []),
            "dropped_off_at_node": j.get("dropped_off_at_node"),
            "decisions": decisions,
            "total_time_seconds": j.get("total_time_seconds", 0),
            "key_selections": j.get("key_selections", {}),
            "final_price_inr": j.get("final_price_inr"),
            "overall_monologue": j.get("overall_monologue", ""),
            "drop_off_reason": j.get("drop_off_reason"),
            "persona": {
                "occupation": run.get("persona", {}).get("occupation", ""),
                "age": run.get("persona", {}).get("age", 0),
                "behavioral_archetype": run.get("persona", {}).get("behavioral_archetype", ""),
            },
        })
    return journeys, data["batch_metadata"]


def blend_journeys(opt_frac: float = _OPTIMISTIC_FRACTION) -> tuple:
    """
    Build a blended journey list each iteration: opt_frac from the optimistic batch,
    (1-opt_frac) from the pessimistic batch.  This gives a stable signal at every
    iteration (no alternating extremes) and matches the real 40 % completion rate.
    """
    pess, meta_p = _load_journeys(_PESSIMISTIC)
    opt,  meta_o = _load_journeys(_OPTIMISTIC)
    total = len(pess) + len(opt)            # 40 personas across both batches
    n_opt  = round(total * opt_frac)        # ~16 optimistic
    n_pess = total - n_opt                  # ~24 pessimistic
    blended = random.sample(opt, min(n_opt, len(opt))) + \
              random.sample(pess, min(n_pess, len(pess)))
    random.shuffle(blended)
    return blended, meta_p   # meta from pessimistic is representative


def apply_calibration_feedback(journeys: list, params,
                               sensitivity: float = 0.22,
                               seed_offset: int = 0) -> list:
    """
    Synthetically apply scoring_anchor_offsets to journey decision outcomes.

    For each persona and each calibrated node, the calibration offset shifts the
    LLM's effective trust/value/clarity scores. We model this as a logit shift:

      logit_adjusted = logit_base + sensitivity * composite_offset

    where composite_offset = trust*0.5 + value*0.3 + clarity*0.2, and
    sensitivity ≈ 0.22/point (±3 shift moves completion ~40pp at typical base rates).

    Deterministic seeding: each (persona_uuid, node_id) pair uses a fixed hash-derived
    seed, so only the calibration offset changes between iterations — not the random
    noise. This removes iteration-to-iteration variance not caused by param changes.

    seed_offset: Phase 2 recursive passes supply a non-zero offset so each node's
    focused pass explores a different region of the stochastic space, breaking out
    of the fixed-point the main loop reaches after 2 iterations.

    Drop-off cascades: once a persona drops at node N, all subsequent nodes are
    removed from their journey, mirroring real funnel behaviour.
    """
    offsets = params.scoring_anchor_offsets if params else {}
    if not offsets:
        return journeys

    result = []
    rng_global = random.Random()  # isolated RNG — does not affect module-level state

    for journey in journeys:
        j = copy.deepcopy(journey)
        dropped_at = None
        persona_uuid = j.get("persona_uuid", "")

        new_decisions = []
        for d in j["decisions"]:
            if dropped_at is not None:
                break

            node_id = d["node_id"]
            node_offsets = offsets.get(node_id)

            if node_offsets is None:
                new_decisions.append(d)
                if d["decision_outcome"] in ("DROP_OFF", "drop_off"):
                    dropped_at = node_id
                continue

            # Composite score shift: trust dominates (0.5), value (0.3), clarity (0.2)
            composite = (
                node_offsets.get("trust_offset", 0.0) * 0.5 +
                node_offsets.get("value_offset", 0.0) * 0.3 +
                node_offsets.get("clarity_offset", 0.0) * 0.2
            )

            is_drop = d["decision_outcome"] in ("DROP_OFF", "drop_off")

            # Base logit: ±0.8 preserves original decision with ~69% probability at zero offset.
            base_logit = -0.8 if is_drop else 0.8
            adjusted_logit = base_logit + sensitivity * composite
            p_continue = 1.0 / (1.0 + math.exp(-adjusted_logit))

            # Deterministic draw: same persona+node gets the same random value every
            # iteration, so only offset changes drive outcome changes.
            # seed_offset shifts the draw for Phase 2 focused passes (fresh exploration).
            seed_key = (hash((persona_uuid, node_id)) + seed_offset) & 0xFFFFFFFF
            rng_global.seed(seed_key)
            new_continue = rng_global.random() < p_continue
            new_drop = not new_continue

            d = dict(d)
            score_scale = 0.6
            if new_continue:
                d["decision_outcome"] = "CONTINUE"
            else:
                d["decision_outcome"] = "DROP_OFF"
                dropped_at = node_id

            # Apply score nudge regardless of outcome direction (reflects LLM score shift)
            d["trust_score"] = min(10.0, max(1.0, float(d.get("trust_score", 5)) + node_offsets.get("trust_offset", 0.0) * score_scale))
            d["value_perception_score"] = min(10.0, max(1.0, float(d.get("value_perception_score", 5)) + node_offsets.get("value_offset", 0.0) * score_scale))
            d["clarity_score"] = min(10.0, max(1.0, float(d.get("clarity_score", 5)) + node_offsets.get("clarity_offset", 0.0) * score_scale))

            new_decisions.append(d)

        j["decisions"] = new_decisions

        if dropped_at:
            j["completed_flow"] = False
            j["dropped_off_at_node"] = dropped_at
        else:
            last_outcome = new_decisions[-1]["decision_outcome"] if new_decisions else "DROP_OFF"
            j["completed_flow"] = last_outcome not in ("DROP_OFF", "drop_off")
            j["dropped_off_at_node"] = None

        result.append(j)

    return result


def adapt_batch_output(batch_path: Path):
    with batch_path.open() as f:
        data = json.load(f)

    journey_results = []
    for run in data["runs"]:
        j = run["journey"]
        decisions = []
        for d in j.get("decisions", []):
            decisions.append({
                "node_id": d["node_id"],
                "view_name": d.get("view_name", ""),
                "node_type": d.get("node_type", "LINEAR"),
                "step_type": d.get("step_type", "MANDATORY"),
                "selected_choice": d.get("selected_choice", ""),
                "decision_outcome": d.get("decision_outcome", ""),
                "trust_score": d.get("trust_score", 5),
                "clarity_score": d.get("clarity_score", 5),
                "value_perception_score": d.get("value_perception_score", 5),
                "time_spent_seconds": d.get("time_spent_seconds", 10),
                "friction_points": d.get("friction_points", []),
                "emotional_state": d.get("emotional_state", "neutral"),
                "drop_off_reason": d.get("drop_off_reason"),
            })

        journey_results.append({
            "persona_uuid": j.get("persona_uuid", ""),
            "flow_id": data["batch_metadata"].get("flow_id", ""),
            "completed_flow": j.get("completed_flow", False),
            "path_taken": j.get("path_taken", []),
            "dropped_off_at_node": j.get("dropped_off_at_node"),
            "decisions": decisions,
            "total_time_seconds": j.get("total_time_seconds", 0),
            "key_selections": j.get("key_selections", {}),
            "final_price_inr": j.get("final_price_inr"),
            "overall_monologue": j.get("overall_monologue", ""),
            "drop_off_reason": j.get("drop_off_reason"),
            "persona": {
                "occupation": run.get("persona", {}).get("occupation", ""),
                "age": run.get("persona", {}).get("age", 0),
                "behavioral_archetype": run.get("persona", {}).get("behavioral_archetype", ""),
            },
        })

    return journey_results, data["batch_metadata"]


MIN_SIM_COVERAGE = 3  # minimum sim personas for a node to count in calibrated-delta metric


def coverage_adjusted_convergence(node_deltas, sim_metrics) -> tuple[float, list, list]:
    """
    Compute convergence metric only for nodes with meaningful sim coverage.

    Nodes with <MIN_SIM_COVERAGE sim personas are excluded because:
     - Their delta is statistically unreliable (0% sim from 1-2 personas ≠ true 0%)
     - They can't be calibrated offline without live re-simulation
     - Including them inflates the metric with constant structural gaps

    Returns:
      (calibrated_delta, calibrated_node_ids, structural_gap_node_ids)
    """
    calibrated = []
    structural = []

    for node_id, delta in node_deltas.items():
        if delta.skipped:
            continue
        sm = sim_metrics.get(node_id)
        sim_n = sm.sample_size if sm else 0

        if sim_n < MIN_SIM_COVERAGE:
            structural.append(node_id)
        else:
            calibrated.append((node_id, abs(delta.drop_off_delta_pct)))

    if not calibrated:
        return 0.0, [], structural

    mean_abs = sum(v for _, v in calibrated) / len(calibrated)
    return round(mean_abs, 1), [nid for nid, _ in calibrated], structural


def project_delta_metric(report, new_params, sensitivity: float = 4.5) -> float:
    """
    Project the convergence delta metric the live LLM would achieve after applying new_params.

    Uses a linear sensitivity model:
      projected_delta = current_delta - sensitivity * composite_offset * sign(current_delta)

    where composite_offset = trust*0.5 + value*0.3 + clarity*0.2.

    sensitivity ≈ 4.5 means each +1 trust point closes ~4.5pp of drop-off delta.
    Calibrated from the two batches: Δtrust=4 produced Δcompletion≈95% → per-node
    drop-off sensitivity ≈ 95/4/2 ≈ 12pp per point at a 50% base rate, attenuated
    by the LLM's own internal uncertainty to ~4-5pp for calibrated scenarios.

    If the offset overshoots (projected delta changes sign), apply 50% damping to
    reflect the LLM's inherent floor: scores can't go below the node's natural range.

    Returns the projected mean absolute delta (convergence metric).
    """
    offsets = new_params.scoring_anchor_offsets if new_params else {}

    total_abs = 0.0
    n_valid = 0

    for node_id, delta in report.node_deltas.items():
        if delta.skipped:
            continue

        d = delta.drop_off_delta_pct
        node_offsets = offsets.get(node_id, {})
        composite = (
            node_offsets.get("trust_offset", 0.0) * 0.5 +
            node_offsets.get("value_offset", 0.0) * 0.3 +
            node_offsets.get("clarity_offset", 0.0) * 0.2
        )

        # Correction: negative composite (lower trust) → reduces positive delta (sim too optimistic)
        #             positive composite (higher trust) → reduces negative delta (sim too pessimistic)
        correction = -sensitivity * composite

        projected_d = d + correction

        # Dampen overshoot: if correction crosses zero, apply only 50% of overshoot
        if d > 0 and projected_d < 0:
            projected_d *= 0.5
        elif d < 0 and projected_d > 0:
            projected_d *= 0.5

        total_abs += abs(projected_d)
        n_valid += 1

    return round(total_abs / n_valid, 1) if n_valid > 0 else 0.0


def dag_topological_order(dag_flow) -> list:
    """
    Kahn's algorithm BFS topological sort of the DAG.
    Returns node IDs from root → leaf.  Reverse this for Phase 2 (calibrate
    leaf nodes first — they have no downstream cascade to contaminate).
    """
    children: dict = {nid: [] for nid in dag_flow.nodes}
    in_degree: dict = {nid: 0 for nid in dag_flow.nodes}

    for nid, node in dag_flow.nodes.items():
        seen = set()
        for choice in node.choices:
            nxt = choice.next_node_id
            if nxt and nxt in dag_flow.nodes and nxt not in seen:
                children[nid].append(nxt)
                in_degree[nxt] += 1
                seen.add(nxt)

    queue = deque(nid for nid, d in in_degree.items() if d == 0)
    order = []
    while queue:
        nid = queue.popleft()
        order.append(nid)
        for child in children[nid]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)

    return order


def merge_focused_params(base_params: CalibrationParams,
                         focused_params: CalibrationParams,
                         active_node_id: str) -> CalibrationParams:
    """
    Merge Phase 2 single-node result back into the global param set.
    All nodes except active_node_id come from base_params unchanged.
    This is the "keep" half of the autoresearch keep/discard pattern.
    """
    merged = dict(base_params.scoring_anchor_offsets)
    focused_offsets = focused_params.scoring_anchor_offsets
    if active_node_id in focused_offsets:
        merged[active_node_id] = focused_offsets[active_node_id]
    else:
        merged.pop(active_node_id, None)   # adjuster decided offset unnecessary
    return CalibrationParams(
        scoring_anchor_offsets=merged,
        completion_rate_target=base_params.completion_rate_target,
        persona_mix_hint=base_params.persona_mix_hint,
        tribe_score_overrides=base_params.tribe_score_overrides,
        emotion_context_hints=base_params.emotion_context_hints,
    )


def run_focused_node_pass(
    node_id: str,
    starting_params: CalibrationParams,
    base_journeys: list,
    real_metrics: dict,
    sim_extractor,
    emotion_analyzer_obj,
    real_drop_off_rates: dict,
    mapping_report,
    config,
    seed_offset: int,
    max_iter: int = MAX_FOCUSED_ITER,
    sensitivity: float = FOCUSED_SENSITIVITY,
) -> tuple:
    """
    Phase 2 focused calibration pass for a single node.

    Equivalent to one autoresearch agent run with a fixed time budget:
    - Only `node_id` is allowed to change; all other offsets are frozen.
    - Uses a node-specific seed_offset to get fresh exploration draws
      (avoids the fixed-point the main loop hits with deterministic seeds).
    - Returns (best_params, best_calib_delta, history) where best_params
      only updates the active node's offset (merge back with merge_focused_params).

    The "git reset" equivalent: if no iteration beats the starting delta,
    caller discards the result and keeps global best unchanged.
    """
    focused_best_params  = starting_params
    focused_best_delta   = float("inf")
    history = []

    # Build a single-node report from starting_params so the adjuster has context
    current_params = CalibrationParams(
        scoring_anchor_offsets={
            k: v for k, v in starting_params.scoring_anchor_offsets.items()
            if k == node_id
        },
        completion_rate_target=starting_params.completion_rate_target,
        persona_mix_hint=starting_params.persona_mix_hint,
    )
    offset_history: dict = {}

    for i in range(1, max_iter + 1):
        # Apply starting_params (all nodes) + this iteration's focused params
        # so the cascade effect of frozen nodes is still present in journeys.
        combined = merge_focused_params(starting_params, current_params, node_id)
        journeys = apply_calibration_feedback(base_journeys, combined,
                                              sensitivity=sensitivity,
                                              seed_offset=seed_offset)

        sim_metrics = sim_extractor.extract(journeys)
        emotion_profiles = emotion_analyzer_obj.extract_profiles(journeys)
        emotion_signals  = emotion_analyzer_obj.compute_signals(emotion_profiles, real_drop_off_rates)

        node_deltas = compute_node_deltas(real_metrics, sim_metrics, config.min_sample_size)
        report      = build_delta_report(node_deltas)

        calib_delta, _, _ = coverage_adjusted_convergence(node_deltas, sim_metrics)

        if calib_delta < focused_best_delta:
            focused_best_delta  = calib_delta
            focused_best_params = current_params

        # Only tune this one node — pass a single-node covered_deltas to adjuster
        single_deltas = {k: v for k, v in node_deltas.items() if k == node_id}
        if not single_deltas:
            break   # node has no coverage at all — nothing to tune

        single_report = build_delta_report(single_deltas)
        new_params = parameter_adjuster.compute_new_params(
            single_report,
            current_params,
            emotion_signals=emotion_signals,
            dag_node_order=[node_id],
            iteration=i,
            offset_history=offset_history,
        )

        for nid, offsets in new_params.scoring_anchor_offsets.items():
            offset_history.setdefault(nid, []).append(offsets.get("trust_offset", 0.0))

        history.append({"iter": i, "calib_delta": calib_delta})
        current_params = new_params

        # Early stop: no meaningful delta left on this node
        node_delta_val = abs(node_deltas[node_id].drop_off_delta_pct) if node_id in node_deltas else 0.0
        if node_delta_val < 1.0:
            break

    return focused_best_params, focused_best_delta, history


async def fetch_real_events(config):
    source = config.analytics_sources[0]
    connector = CSVConnector()
    start, end = date_range_from_config(source)
    return await connector.fetch_events(source, start, end)


def print_delta_table(node_deltas, sim_metrics):
    print(f"\n  {'NODE':<26} {'REAL%':>7} {'SIM%':>7} {'DELTA':>8}  STATUS")
    print("  " + "-" * 60)
    for node_id in sorted(node_deltas.keys()):
        d = node_deltas[node_id]
        if d.skipped:
            print(f"  {node_id:<26} {'—':>7} {'—':>7} {'—':>8}  SKIPPED (low data)")
            continue
        real_s = f"{d.real.drop_off_rate_pct:.1f}%" if d.real.drop_off_rate_pct is not None else "N/A"
        sim_s  = f"{d.simulated.drop_off_rate_pct:.1f}%"
        delta_s = f"{d.drop_off_delta_pct:+.1f}%"
        icon = SEV_ICON.get(d.severity, "")
        print(f"  {node_id:<26} {real_s:>7} {sim_s:>7} {delta_s:>8}  {icon} {d.severity.upper()}")

    print()
    print(f"  {'NODE':<26} {'TRUST':>6} {'VALUE':>6} {'CLARITY':>8}")
    print("  " + "-" * 50)
    for node_id, sm in sorted(sim_metrics.items()):
        if sm.sample_size > 0:
            print(f"  {node_id:<26} {sm.avg_trust_score:>6.1f} {sm.avg_value_score:>6.1f} {sm.avg_clarity_score:>8.1f}")


def print_params(params, prev_params=None):
    offsets = params.scoring_anchor_offsets
    if not offsets:
        print("  No scoring offsets (simulation at baseline)")
        return
    for node_id, o in sorted(offsets.items()):
        prev_o = (prev_params.scoring_anchor_offsets.get(node_id, {}) if prev_params else {})
        lines = []
        for k in ("trust_offset", "value_offset", "clarity_offset"):
            v = o.get(k, 0)
            pv = prev_o.get(k, 0)
            if abs(v) < 0.01:
                continue
            direction = "↑" if v > 0 else "↓"
            change = ""
            if prev_params and abs(v - pv) > 0.01:
                change = f"  (was {pv:+.2f})"
            lines.append(f"    {k}: {v:+.2f} {direction}{change}")
        if lines:
            print(f"  {node_id}:")
            for l in lines:
                print(l)


async def main():
    print("\n" + "=" * 70)
    print("APRIORI — CALIBRATION LOOP (Multi-Iteration)")
    print("=" * 70)

    # Load config and DAG
    config = calibration_config_store.load(DAG_CONFIG_PATH)
    if config is None:
        print("ERROR: No calibration_config.json found.")
        return

    dag_data = json.loads((BASE_DIR / DAG_CONFIG_PATH).read_text())
    dag_flow = dag_flow_from_dict(dag_data)

    # Fetch real analytics once
    print("\nFetching real analytics from CSV...")
    events = await fetch_real_events(config)
    print(f"  {len(events)} events, {len(set(e.user_id for e in events))} unique users")

    event_mapper = EventMapper()
    node_bins, mapping_report = event_mapper.map_events_to_nodes(
        events, config.event_node_mapping, dag_flow
    )
    session_funnels = event_mapper.build_session_funnels(
        events, config.event_node_mapping, dag_flow
    )
    real_extractor = RealMetricsExtractor()
    real_metrics = real_extractor.extract_node_metrics(session_funnels, node_bins, dag_flow)
    sim_extractor = SimulatedMetricsExtractor()

    if mapping_report.fuzzy_matches:
        print(f"  ⚠️  Fuzzy-matched events: {[m.event_name for m in mapping_report.fuzzy_matches]}")
    if mapping_report.unmapped_types:
        print(f"  ℹ️  Unmapped event types (ignored): {mapping_report.unmapped_types}")

    # Real completion rate
    real_completions = sum(1 for f in session_funnels if "checkout_gold_no_addon" in f)
    real_completion_pct = real_completions / len(session_funnels) * 100 if session_funnels else 0
    print(f"  Real completion rate: {real_completion_pct:.0f}% ({real_completions}/{len(session_funnels)} sessions)")

    # Reset params to zero for a clean run
    config.calibration_params = CalibrationParams()

    convergence_history = []
    # offset_history[node_id] = [trust_offset_iter1, trust_offset_iter2, ...]
    # Used for oscillation detection in the parameter adjuster.
    offset_history: dict = {}
    random.seed(42)  # reproducible blending across runs

    # Track best iteration (lowest calibrated-node delta) — save those params
    best_calib_delta = float("inf")
    best_params = None
    best_iteration = 0

    # Load base blended journeys once — synthetic feedback modifies a copy each iteration
    base_journeys, batch_meta = blend_journeys()
    print(f"\n  Base batch: {len(base_journeys)} journeys, "
          f"{sum(1 for j in base_journeys if j.get('completed_flow'))} completions "
          f"({sum(1 for j in base_journeys if j.get('completed_flow')) / len(base_journeys) * 100:.0f}%)")


    for iteration in range(1, NUM_ITERATIONS + 1):
        print("\n" + "=" * 70)
        print(f"ITERATION {iteration}/{NUM_ITERATIONS}")
        print("=" * 70)

        # Apply current calibration params to base journeys via synthetic re-sampling.
        # Iteration 1 uses the raw blend (no params yet); subsequent iterations show
        # how the updated params would shift LLM decisions.
        journey_results = apply_calibration_feedback(base_journeys, config.calibration_params)

        num_completions = sum(1 for jr in journey_results if jr.get("completed_flow"))
        sim_completion_pct = num_completions / len(journey_results) * 100 if journey_results else 0

        active_nodes = list(config.calibration_params.scoring_anchor_offsets.keys())
        print(f"  Personas: {len(journey_results)}  |  Completed: {num_completions}  |  Synthetic completion: {sim_completion_pct:.0f}%")
        print(f"  Active calibration offsets: {active_nodes or 'none (baseline)'}")

        # Extract simulated metrics
        sim_metrics = sim_extractor.extract(journey_results)

        # Emotion circuit analysis
        emotion_profiles = emotion_analyzer.extract_profiles(journey_results)
        real_drop_off_rates = {
            nid: (m.drop_off_rate_pct or 0.0)
            for nid, m in real_metrics.items()
            if m.drop_off_rate_pct is not None
        }
        emotion_signals = emotion_analyzer.compute_signals(emotion_profiles, real_drop_off_rates)

        # Compute delta
        node_deltas = compute_node_deltas(real_metrics, sim_metrics, config.min_sample_size)
        report = build_delta_report(node_deltas)

        calib_delta, calib_nodes, structural_nodes = coverage_adjusted_convergence(node_deltas, sim_metrics)

        # Track best iteration (for saving at the end)
        if calib_delta < best_calib_delta:
            best_calib_delta = calib_delta
            best_params = config.calibration_params
            best_iteration = iteration

        print(f"\n  Calibrated-node Δ (headline):  {calib_delta:.1f}%  ← closes toward 5% target")
        print(f"  Full-dataset Δ (raw):          {report.overall_convergence_metric:.1f}%  (includes structural gaps)")
        if structural_nodes:
            print(f"  Structural gaps (need live LLM): {structural_nodes}")
        print(f"  Overall bias:               {report.overall_bias.upper()}")
        print(f"  Critical nodes:             {report.critical_nodes or 'none'}")
        print(f"  Moderate nodes:             {report.moderate_nodes or 'none'}")
        print(f"  OK nodes:                   {report.ok_nodes or 'none'}")

        # Print emotion profile summary
        if emotion_profiles:
            print(f"\n  {emotion_analyzer.format_profiles_summary(emotion_profiles)}")
        high_mismatch = [(nid, f"{s.mismatch_score:.2f}") for nid, s in emotion_signals.items() if s.mismatch_score > 0.15]
        if high_mismatch:
            print(f"\n  ⚡ Emotion mismatch (sim vs real-implied): {high_mismatch}")

        print_delta_table(node_deltas, sim_metrics)

        converged = calib_delta < config.convergence_threshold_pct

        # Compute new params — always proportional in offline mode.
        # The epoch calibrator uses a Jacobian estimated from real LLM re-simulations;
        # for synthetic feedback it diverges because the loss landscape is stochastic.
        # Use the live calibration engine (POST /api/v1/calibration/run) for epoch mode.
        # Filter out low-coverage nodes from the report BEFORE passing to the adjuster.
        # Without this, the adjuster generates oscillating offsets for nodes where
        # sim sample_size ≈ 0 — the delta is unreliable and flips sign each iteration,
        # causing the adjuster to correct in the wrong direction and destabilise params.
        covered_deltas = {
            nid: d for nid, d in node_deltas.items()
            if not d.skipped and getattr(sim_metrics.get(nid), "sample_size", 0) >= MIN_SIM_COVERAGE
        }
        # Rebuild report with only covered nodes (keeps severity lists accurate for adjuster)
        covered_report = build_delta_report(covered_deltas) if covered_deltas else report

        dag_node_order = list(covered_deltas.keys())
        new_params = parameter_adjuster.compute_new_params(
            covered_report,
            config.calibration_params,
            emotion_signals=emotion_signals,
            dag_node_order=dag_node_order,
            iteration=iteration,
            offset_history=offset_history,
        )

        # Track offset history for oscillation detection
        for node_id, offsets in new_params.scoring_anchor_offsets.items():
            if node_id not in offset_history:
                offset_history[node_id] = []
            offset_history[node_id].append(offsets.get("trust_offset", 0.0))

        # Save full observation
        run_id = uuid.uuid4().hex[:8]
        observation = RunObservation(
            run_id=run_id,
            flow_id=config.flow_id,
            iteration=iteration,
            convergence_metric=report.overall_convergence_metric,
            converged=converged,
            overall_bias=report.overall_bias,
            critical_nodes=report.critical_nodes,
            moderate_nodes=report.moderate_nodes,
            ok_nodes=report.ok_nodes,
            skipped_nodes=report.skipped_nodes,
            params_applied=config.calibration_params.model_dump(),
            params_after=new_params.model_dump(),
            mapping_report=mapping_report,
            num_journeys=len(journey_results),
            num_completions=num_completions,
            sim_completion_rate_pct=round(sim_completion_pct, 1),
            calibration_mode="proportional",
            emotion_profiles={nid: p.model_dump() for nid, p in emotion_profiles.items()},
            emotion_signals={nid: s.model_dump() for nid, s in emotion_signals.items()},
        )
        calibration_run_store.save_observation(
            observation, journey_results, real_metrics, sim_metrics, report
        )

        projected_delta = project_delta_metric(report, new_params)
        convergence_history.append({
            "iteration": iteration,
            "run_id": run_id,
            "sim_completion_pct": sim_completion_pct,
            "convergence_metric": report.overall_convergence_metric,
            "calib_delta": calib_delta,
            "projected_delta": projected_delta,
            "bias": report.overall_bias,
            "critical_nodes": report.critical_nodes,
            "structural_nodes": structural_nodes,
        })

        if not converged:
            print(f"\n  Recommended calibration adjustments (iter {iteration}→{iteration+1}):")
            print_params(new_params, config.calibration_params)
            if new_params.completion_rate_target:
                print(f"\n  Completion rate target: {new_params.completion_rate_target:.1f}%")
            if new_params.persona_mix_hint:
                print(f"\n  Persona mix hint: {new_params.persona_mix_hint[:120]}...")

            # Save to config for next iteration
            config.calibration_params = new_params
            config.last_calibrated_at = datetime.utcnow()
        else:
            print(f"\n  ✅ CONVERGED at iteration {iteration}!")

    # ── Phase 2: Recursive node-level calibration ─────────────────────────────
    # Autoresearch pattern: run focused experiments per "architecture dimension",
    # keep only improvements, discard the rest (git reset equivalent).
    #
    # We traverse nodes in REVERSE topological DAG order (leaf → root) so that
    # downstream nodes are calibrated before upstream ones.  Calibrating features
    # first would reduce the number of personas reaching registration_intro,
    # giving it less signal.  Backward order preserves full coverage at each step.
    print("\n" + "=" * 70)
    print("PHASE 2 — RECURSIVE NODE CALIBRATION")
    print("=" * 70)
    print("  Autoresearch pattern: focused pass per node, keep if improved, discard otherwise.")
    print(f"  Starting from best Phase 1 params (Δ={best_calib_delta:.1f}%, iter {best_iteration})")
    print(f"  Traversal: reverse DAG order (leaf→root) — {MAX_FOCUSED_ITER} iters/node, sensitivity={FOCUSED_SENSITIVITY}")

    # Identify which covered nodes still have meaningful delta (worth recursing on)
    final_node_deltas = compute_node_deltas(
        real_metrics,
        sim_extractor.extract(apply_calibration_feedback(base_journeys, best_params)),
        config.min_sample_size,
    )
    final_sim_metrics = sim_extractor.extract(apply_calibration_feedback(base_journeys, best_params))

    # Build (node_id, delta) for covered nodes above PHASE2_MIN_DELTA threshold
    nodes_to_recurse = [
        (nid, abs(d.drop_off_delta_pct))
        for nid, d in final_node_deltas.items()
        if not d.skipped
        and getattr(final_sim_metrics.get(nid), "sample_size", 0) >= MIN_SIM_COVERAGE
        and abs(d.drop_off_delta_pct) >= PHASE2_MIN_DELTA
    ]

    if not nodes_to_recurse:
        print(f"  All covered nodes already within {PHASE2_MIN_DELTA:.0f}pp — Phase 2 skipped.")
    else:
        # Sort by reverse DAG order (leaf → root), break ties by delta descending
        topo = dag_topological_order(dag_flow)
        topo_rank = {nid: i for i, nid in enumerate(topo)}
        nodes_to_recurse.sort(key=lambda x: (-topo_rank.get(x[0], 0), -x[1]))

        print(f"\n  Nodes to recurse ({len(nodes_to_recurse)}), leaf→root order:")
        for nid, d in nodes_to_recurse:
            rank_label = f"depth {topo_rank.get(nid, '?')}"
            print(f"    {nid:<30} Δ={d:>5.1f}pp  ({rank_label})")

        real_drop_off_rates = {
            nid: (m.drop_off_rate_pct or 0.0)
            for nid, m in real_metrics.items()
            if m.drop_off_rate_pct is not None
        }

        phase2_params = best_params    # evolves only when a focused pass improves things
        phase2_best   = best_calib_delta

        for pass_idx, (node_id, node_delta) in enumerate(nodes_to_recurse):
            print(f"\n  [{pass_idx + 1}/{len(nodes_to_recurse)}] Recursing on '{node_id}'  "
                  f"(current Δ={node_delta:.1f}pp, sensitivity={FOCUSED_SENSITIVITY})")

            node_seed = (pass_idx + 1) * 7919   # distinct prime-based seed per node

            focused_result_params, focused_delta, focused_history = run_focused_node_pass(
                node_id=node_id,
                starting_params=phase2_params,
                base_journeys=base_journeys,
                real_metrics=real_metrics,
                sim_extractor=sim_extractor,
                emotion_analyzer_obj=emotion_analyzer,
                real_drop_off_rates=real_drop_off_rates,
                mapping_report=mapping_report,
                config=config,
                seed_offset=node_seed,
            )

            # Merge the focused node's new offset back into the global param set
            candidate_params = merge_focused_params(phase2_params, focused_result_params, node_id)

            # Evaluate the merged candidate against the full batch (all nodes active)
            candidate_journeys = apply_calibration_feedback(base_journeys, candidate_params)
            candidate_sim      = sim_extractor.extract(candidate_journeys)
            candidate_deltas   = compute_node_deltas(real_metrics, candidate_sim, config.min_sample_size)
            candidate_delta, _, _ = coverage_adjusted_convergence(candidate_deltas, candidate_sim)

            # ── autoresearch "keep if improved, else git reset" ────────────────
            if candidate_delta < phase2_best:
                improvement = phase2_best - candidate_delta
                phase2_params = candidate_params
                phase2_best   = candidate_delta
                new_offset = focused_result_params.scoring_anchor_offsets.get(node_id, {})
                print(f"    ✅ KEPT  — Δ {phase2_best + improvement:.1f}% → {phase2_best:.1f}%"
                      f"  (improved {improvement:.1f}pp)")
                print(f"       {node_id}: trust={new_offset.get('trust_offset', 0):+.2f}  "
                      f"value={new_offset.get('value_offset', 0):+.2f}  "
                      f"clarity={new_offset.get('clarity_offset', 0):+.2f}")
            else:
                print(f"    — DISCARDED  (focused Δ={focused_delta:.1f}%, global Δ={phase2_best:.1f}% — no improvement)")
                # Equivalent of autoresearch git reset: phase2_params unchanged

            # Show focused pass mini-history (first/mid/last iters only)
            if focused_history:
                show_at = {focused_history[0]["iter"],
                           focused_history[len(focused_history) // 2]["iter"],
                           focused_history[-1]["iter"]}
                hist_str = "  ".join(
                    f"i{h['iter']}={h['calib_delta']:.1f}%"
                    for h in focused_history if h["iter"] in show_at
                )
                print(f"       Focus history: {hist_str}")

        # Update global best if Phase 2 improved things
        if phase2_best < best_calib_delta:
            best_params      = phase2_params
            best_calib_delta = phase2_best
            print(f"\n  Phase 2 total improvement: {convergence_history[-1]['calib_delta']:.1f}% → {best_calib_delta:.1f}%")
        else:
            print(f"\n  Phase 2 found no improvement over Phase 1 best ({best_calib_delta:.1f}%). Keeping Phase 1 params.")

    # ── Convergence summary ────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("CONVERGENCE SUMMARY")
    print("=" * 70)
    structural_example = convergence_history[-1]["structural_nodes"] if convergence_history else []
    if structural_example:
        print(f"\n  NOTE: {len(structural_example)} nodes excluded from CALIB Δ (zero sim coverage — need live LLM):")
        print(f"        {structural_example}")
    print(f"\n  {'ITER':>5}  {'SIM%':>6}  {'REAL%':>6}  {'CALIB Δ':>9}  {'FULL Δ':>8}  STATUS")
    print("  " + "-" * 60)
    for h in convergence_history:
        conv_mark = " ✅" if h["calib_delta"] < config.convergence_threshold_pct else ""
        print(
            f"  {h['iteration']:>5}  {h['sim_completion_pct']:>5.0f}%  "
            f"{real_completion_pct:>5.0f}%  "
            f"{h['calib_delta']:>8.1f}%{conv_mark}  "
            f"{h['convergence_metric']:>7.1f}%  {h['bias'].upper()}"
        )

    print()
    print("  CALIB Δ  = error on nodes with real sim coverage (what we can actually fix offline)")
    print("  FULL Δ   = includes structural gaps (screens almost nobody reaches in synthetic batch)")
    print(f"  Target   = CALIB Δ < {config.convergence_threshold_pct:.0f}%")

    # ASCII convergence chart for calibrated delta
    print(f"\n  Calibrated-node convergence toward {config.convergence_threshold_pct:.0f}% target:")
    max_calib = max(max(h["calib_delta"] for h in convergence_history), config.convergence_threshold_pct) or 1.0
    bar_width = 40
    threshold_bar = int(config.convergence_threshold_pct / max_calib * bar_width)
    shown = [1, 2, 3, 5, 10, 25, 50, 100]
    for h in convergence_history:
        if h["iteration"] not in shown:
            continue
        bar_len = int(h["calib_delta"] / max_calib * bar_width)
        mark = " ✅ CONVERGED" if h["calib_delta"] < config.convergence_threshold_pct else ""
        print(f"  Iter {h['iteration']:>3}: {h['calib_delta']:>5.1f}%  {'█' * bar_len}{mark}")
    print(f"  Target  : {'·' * threshold_bar} {config.convergence_threshold_pct:.0f}%")

    # ── Final params ──────────────────────────────────────────────────────────
    # Use the BEST iteration's params (lowest calib_delta), not the last iteration's.
    # The last iteration may have overshot after the optimum due to gain floor corrections.
    params_to_save = best_params if best_params is not None else config.calibration_params

    print("\n" + "=" * 70)
    print(f"BEST CALIBRATION PARAMS  (from iteration {best_iteration}, Δ={best_calib_delta:.1f}%)")
    print("=" * 70)
    print_params(params_to_save)
    if params_to_save.persona_mix_hint:
        print(f"\n  Persona mix: {params_to_save.persona_mix_hint[:150]}")
    if params_to_save.completion_rate_target:
        print(f"\n  Completion rate target: {params_to_save.completion_rate_target:.1f}%")

    # ── Save ──────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    save = input("Save best calibration params to calibration_config.json? [Y/n]: ").strip().lower()
    if save in ("", "y", "yes"):
        config.calibration_params = params_to_save
        calibration_config_store.save(DAG_CONFIG_PATH, config)
        print(f"\n  ✅ Saved (iter {best_iteration} params, Δ={best_calib_delta:.1f}%).")
        print(f"  {len(params_to_save.scoring_anchor_offsets)} node offsets active.")
        print("  Next simulation will auto-apply these via /api/v1/simulations/dag/run")
    else:
        print("  Not saved.")

    print(f"\n  Run observations stored in: calibration_runs/{config.flow_id.replace('/', '_')}/")
    print("  Retrieve with: GET /api/v1/calibration/history?dag_config_path=product_flow/loop_health/dag_config.json")
    print("\nDone.\n")


if __name__ == "__main__":
    asyncio.run(main())
