#!/usr/bin/env python3
"""
Test calibration against an existing simulation output file.

Usage:
  python3 scripts/test_calibration_from_output.py

What this does:
  1. Loads the batch simulation output JSON
  2. Adapts it to the journey_results format expected by SimulatedMetricsExtractor
  3. Loads real analytics from the CSV connector
  4. Runs the full delta computation (no re-simulation needed)
  5. Prints a side-by-side comparison + recommended calibration params
"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.calibration.analytics.csv_connector import CSVConnector
from src.calibration.analytics.base import date_range_from_config
from src.calibration.config_store import calibration_config_store
from src.calibration.delta_computer import build_delta_report, compute_node_deltas
from src.calibration.event_mapper import EventMapper
from src.calibration.metrics_extractor import RealMetricsExtractor, SimulatedMetricsExtractor
from src.calibration.models import AnalyticsSourceConfig
from src.calibration.parameter_adjuster import parameter_adjuster
from src.core.dag_flow import dag_flow_from_dict
from src.utils.config import BASE_DIR


# ---------------------------------------------------------------------------
# Step 1: Batch output → journey_results adapter
# ---------------------------------------------------------------------------

def adapt_batch_output(batch_path: Path):
    """
    Convert the legacy batch simulation output format to the flat journey_results
    list that SimulatedMetricsExtractor.extract() expects.

    Input format:
      {batch_metadata: {...}, runs: [{run_metadata, persona, flow_definition, journey, segment}]}

    Output format:
      [{persona_uuid, flow_id, completed_flow, path_taken, decisions: [{node_id, decision_outcome, ...}]}]
    """
    with batch_path.open() as f:
        data = json.load(f)

    journey_results = []
    for run in data["runs"]:
        j = run["journey"]
        # Normalize decisions — strip legacy step_index / node_context wrappers
        decisions = []
        for d in j.get("decisions", []):
            decisions.append({
                "node_id": d["node_id"],
                "view_name": d.get("view_name", ""),
                "node_type": d.get("node_type", "LINEAR"),
                "step_type": d.get("step_type", "MANDATORY"),
                "selected_choice": d.get("selected_choice", ""),
                "next_node_id": d.get("next_node_id"),
                "decision_outcome": d.get("decision_outcome", ""),
                "reasoning": d.get("reasoning", ""),
                "internal_monologue": d.get("internal_monologue", ""),
                "selected_option_detail": d.get("selected_option_detail", ""),
                "drop_off_reason": d.get("drop_off_reason"),
                "trust_score": d.get("trust_score", 5),
                "clarity_score": d.get("clarity_score", 5),
                "value_perception_score": d.get("value_perception_score", 5),
                "emotional_state": d.get("emotional_state", "neutral"),
                "time_spent_seconds": d.get("time_spent_seconds", 10),
                "friction_points": d.get("friction_points", []),
                "prior_context_summary": d.get("prior_context_summary", ""),
            })

        journey_results.append({
            "persona_uuid": j.get("persona_uuid", ""),
            "flow_id": data["batch_metadata"].get("flow_id", ""),
            "completed_flow": j.get("completed_flow", False),
            "path_taken": j.get("path_taken", []),
            "dropped_off_at_node": j.get("dropped_off_at_node"),
            "drop_off_reason": j.get("drop_off_reason"),
            "total_time_seconds": j.get("total_time_seconds", 0),
            "key_selections": j.get("key_selections", {}),
            "final_price_inr": j.get("final_price_inr"),
            "overall_monologue": j.get("overall_monologue", ""),
            "decisions": decisions,
            "persona": {
                "occupation": run.get("persona", {}).get("occupation", ""),
                "age": run.get("persona", {}).get("age", 0),
                "zone": run.get("persona", {}).get("zone", ""),
                "digital_literacy": run.get("persona", {}).get("digital_literacy", 5),
                "monthly_income_inr": run.get("persona", {}).get("monthly_income_inr", 0),
                "behavioral_archetype": run.get("persona", {}).get("behavioral_archetype", ""),
                "employer_type": run.get("persona", {}).get("employer_type", ""),
                "purchasing_power_tier": run.get("persona", {}).get("purchasing_power_tier", ""),
            },
        })

    return journey_results, data["batch_metadata"]


# ---------------------------------------------------------------------------
# Step 2: Fetch real analytics
# ---------------------------------------------------------------------------

async def fetch_real_analytics(config):
    source = config.analytics_sources[0]
    connector = CSVConnector()
    start, end = date_range_from_config(source)
    events = await connector.fetch_events(source, start, end)
    return events


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    batch_path = BASE_DIR / "simulation_output" / "loop_health_batch_20260222_145053_detailed.json"
    dag_config_path = "product_flow/loop_health/dag_config.json"

    print("=" * 70)
    print("APRIORI CALIBRATION — TEST RUN")
    print("=" * 70)

    # ── Step 1: Adapt simulation output ──────────────────────────────────────
    print("\n[1/5] Adapting simulation output...")
    journey_results, batch_meta = adapt_batch_output(batch_path)
    print(f"  Loaded {len(journey_results)} persona journeys")
    print(f"  Flow: {batch_meta['flow_name']}")
    print(f"  Simulation completion rate: {batch_meta['completion_count']}/{batch_meta['total_runs']} = {batch_meta['completion_count']/batch_meta['total_runs']*100:.0f}%")

    # ── Step 2: Load dag_flow ─────────────────────────────────────────────────
    print("\n[2/5] Loading DAG flow...")
    dag_path = BASE_DIR / dag_config_path
    dag_data = json.loads(dag_path.read_text())
    dag_flow = dag_flow_from_dict(dag_data)
    print(f"  Flow ID: {dag_flow.flow_id} | Nodes: {len(dag_flow.nodes)}")

    # ── Step 3: Load calibration config & real analytics ─────────────────────
    print("\n[3/5] Loading calibration config + real analytics CSV...")
    config = calibration_config_store.load(dag_config_path)
    if config is None:
        print("  ERROR: No calibration_config.json found. Run setup first.")
        return

    events = await fetch_real_analytics(config)
    print(f"  Fetched {len(events)} events from CSV")
    print(f"  Unique users: {len(set(e.user_id for e in events))}")
    print(f"  Event types: {sorted(set(e.event_name for e in events))}")

    # ── Step 4: Map events → nodes, extract metrics ───────────────────────────
    print("\n[4/5] Computing metrics...")
    mapper = EventMapper()
    node_bins = mapper.map_events_to_nodes(events, config.event_node_mapping, dag_flow)
    session_funnels = mapper.build_session_funnels(events, config.event_node_mapping, dag_flow)

    real_extractor = RealMetricsExtractor()
    sim_extractor = SimulatedMetricsExtractor()

    real_metrics = real_extractor.extract_node_metrics(session_funnels, node_bins, dag_flow)
    sim_metrics = sim_extractor.extract(journey_results)

    print(f"  Real metrics computed for {len(real_metrics)} nodes")
    print(f"  Simulated metrics computed for {len(sim_metrics)} nodes")

    # ── Step 5: Delta computation + calibration recommendations ───────────────
    print("\n[5/5] Computing delta...")
    node_deltas = compute_node_deltas(real_metrics, sim_metrics, min_sample_size=config.min_sample_size)
    report = build_delta_report(node_deltas)

    # ── Print full delta report ───────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("DELTA REPORT — Real Analytics vs Simulation")
    print("=" * 70)
    print(f"\nOverall convergence metric:  {report.overall_convergence_metric:.1f}% mean absolute delta")
    print(f"Overall bias:                {report.overall_bias.upper()}")
    print(f"Critical nodes:              {report.critical_nodes or 'none'}")
    print(f"Moderate nodes:              {report.moderate_nodes or 'none'}")
    print(f"OK nodes:                    {report.ok_nodes or 'none'}")
    print(f"Skipped (low data):          {report.skipped_nodes or 'none'}")

    print("\n" + "-" * 70)
    print(f"{'NODE':<28} {'REAL %':>8} {'SIM %':>8} {'DELTA':>8} {'SEVERITY':<12}")
    print("-" * 70)

    for node_id in sorted(node_deltas.keys()):
        d = node_deltas[node_id]
        if d.skipped:
            print(f"  {node_id:<26} {'N/A (low data)':>37}  SKIPPED")
            continue
        real_pct = f"{d.real.drop_off_rate_pct:.1f}%" if d.real.drop_off_rate_pct is not None else "N/A"
        sim_pct  = f"{d.simulated.drop_off_rate_pct:.1f}%"
        delta_str = f"{d.drop_off_delta_pct:+.1f}%"
        sev_icon = {"ok": "✅", "moderate": "⚠️ ", "critical": "🔴"}.get(d.severity, "")
        print(f"  {node_id:<26} {real_pct:>8} {sim_pct:>8} {delta_str:>8}  {sev_icon} {d.severity.upper()}")

    # ── Per-node score analysis ───────────────────────────────────────────────
    print("\n" + "-" * 70)
    print("SIMULATED SCORES (avg per node):")
    print("-" * 70)
    print(f"  {'NODE':<28} {'TRUST':>6} {'CLARITY':>8} {'VALUE':>7} {'AVG TIME':>10}")
    for node_id, sm in sorted(sim_metrics.items()):
        if sm.sample_size > 0:
            print(f"  {node_id:<28} {sm.avg_trust_score:>6.1f} {sm.avg_clarity_score:>8.1f} {sm.avg_value_score:>7.1f} {sm.avg_time_on_screen_seconds:>8.0f}s")

    # ── Recommended calibration params ───────────────────────────────────────
    print("\n" + "=" * 70)
    print("RECOMMENDED CALIBRATION PARAMS")
    print("=" * 70)

    new_params = parameter_adjuster.compute_new_params(report, config.calibration_params)

    if not new_params.scoring_anchor_offsets:
        print("\n  No adjustments needed — simulation is within threshold.")
    else:
        print("\n  Scoring anchor offsets to apply:")
        for node_id, offsets in sorted(new_params.scoring_anchor_offsets.items()):
            print(f"  {node_id}:")
            for k, v in offsets.items():
                direction = "↑" if v > 0 else "↓"
                print(f"    {k}: {v:+.2f} {direction}")

    if new_params.completion_rate_target is not None:
        print(f"\n  Completion rate target: {new_params.completion_rate_target:.1f}%")

    if new_params.persona_mix_hint:
        print(f"\n  Persona mix hint: {new_params.persona_mix_hint}")

    # ── Save calibration config with new params ────────────────────────────────
    print("\n" + "=" * 70)
    save = input("Save these calibration params to calibration_config.json? [y/N]: ").strip().lower()
    if save == "y":
        config.calibration_params = new_params
        from datetime import datetime
        config.last_calibrated_at = datetime.utcnow()
        calibration_config_store.save(dag_config_path, config)
        print("  ✅ Saved. Next simulation run will inject these offsets into decision prompts.")
    else:
        print("  Params NOT saved. Run again with --dry-run to inspect without saving.")

    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
