#!/usr/bin/env python3
"""
Standalone calibration script for SuperAstro onboarding flow.

Builds synthetic uncalibrated journey_results (~38-40% completion vs real 62%),
runs the full delta → parameter_adjuster pipeline, and saves fully-populated
RunObservation records including:

  - coherence_report     (H1/H2/H3/H4 via coherence_scorer)
  - stability            (CI half-width across 3 sub-batches)
  - batch_consistency    (completion rate CoV across sub-batches)
  - holdout_delta        (80/20 session split — model generalisation check)
  - mean_mechanism_overlap
  - behavioral_fidelity  (all 4 Blok components when available)

No LLM calls. No live DB needed.

Usage:
    python3 scripts/calibrate_superastro.py
"""

import json
import math
import random
import sys
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.calibration.analytics.csv_connector import CSVConnector
from src.calibration.analytics.base import date_range_from_config
from src.calibration.coherence_scorer import coherence_scorer
from src.calibration.config_store import calibration_config_store
from src.calibration.delta_computer import build_delta_report, compute_node_deltas
from src.calibration.emotion_analyzer import emotion_analyzer
from src.calibration.event_mapper import EventMapper
from src.calibration.fidelity_scorer import behavioral_fidelity_scorer
from src.calibration.metrics_extractor import RealMetricsExtractor, SimulatedMetricsExtractor
from src.calibration.models import (
    AnalyticsSourceConfig,
    CalibrationConfig,
    CalibrationParams,
    RunObservation,
)
from src.calibration.parameter_adjuster import parameter_adjuster
from src.calibration.run_store import calibration_run_store
from src.core.dag_flow import dag_flow_from_dict
from src.utils.config import BASE_DIR

random.seed(42)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

FLOW_ID = "superastro_onboarding_v1"
DAG_CONFIG_PATH = "product_flow/superastro/dag_config.json"
NUM_ITERATIONS = 5

# Real funnel derived from analytics CSV (94 sessions)
REAL_DROPS = {
    "mobile_number":   8,   # 94 → 86
    "otp_verify":      1,   # 86 → 85
    "name_input":      2,   # 85 → 83
    "gender_select":   1,   # 83 → 82
    "marital_status":  2,   # 82 → 80
    "dob_picker":      3,   # 80 → 77
    "time_of_birth":   2,   # 77 → 75
    "place_of_birth":  3,   # 75 → 72
    "journey_purpose": 4,   # 72 → 68
    "ai_chat":         6,   # 68 → 62
}
TOTAL_REAL_SESSIONS = 94
HOLDOUT_FRACTION = 0.20   # 19 sessions holdout, 75 train

NODE_ORDER = [
    "mobile_number", "otp_verify", "name_input", "gender_select",
    "marital_status", "dob_picker", "time_of_birth", "place_of_birth",
    "journey_purpose", "ai_chat",
]

# Uncalibrated drop-off rates — LLM over-pessimistic at several nodes
UNCAL_DROP_RATES = {
    "mobile_number":   0.16,  # real ~8.5%  → sim 16% (privacy stigma over-penalised)
    "otp_verify":      0.03,
    "name_input":      0.04,
    "gender_select":   0.03,
    "marital_status":  0.04,
    "dob_picker":      0.08,  # real ~3.8%  → sim 8%
    "time_of_birth":   0.06,
    "place_of_birth":  0.10,  # real ~4.0%  → sim 10%
    "journey_purpose": 0.14,  # real ~5.6%  → sim 14%
    "ai_chat":         0.12,  # real ~8.8%  → sim 12%
}

AVG_TIMES = {
    "mobile_number":   8,
    "otp_verify":      6,
    "name_input":      5,
    "gender_select":   3,
    "marital_status":  4,
    "dob_picker":     14,
    "time_of_birth":  12,
    "place_of_birth": 10,
    "journey_purpose": 8,
    "ai_chat":        22,
}

# Archetype-specific drop-off modifiers — needed for H4 differentiation
# Skeptic: +50% at trust nodes; Pragmatist: baseline; Enthusiast: −30% everywhere
ARCHETYPE_MODIFIERS = {
    "Skeptic":      {"mobile_number": 1.6, "marital_status": 1.4, "journey_purpose": 1.4},
    "Pragmatist":   {},
    "Enthusiast":   {"mobile_number": 0.5, "dob_picker": 0.5, "journey_purpose": 0.5},
    "ConfusedNovice": {"dob_picker": 1.5, "time_of_birth": 1.6, "place_of_birth": 1.5},
}
ARCHETYPES = ["Skeptic", "Pragmatist", "Enthusiast", "ConfusedNovice"]

NODE_EMOTIONS = {
    "mobile_number":   "skeptical",
    "otp_verify":      "hesitant",
    "name_input":      "cautious",
    "gender_select":   "uncomfortable",
    "marital_status":  "uncomfortable",
    "dob_picker":      "frustrated",
    "time_of_birth":   "anxious",
    "place_of_birth":  "frustrated",
    "journey_purpose": "confused",
    "ai_chat":         "skeptical",
}

# Drop-off emotion — more negative for archetypes that drop
DROP_EMOTIONS = {
    "Skeptic":      {"mobile_number": "suspicious", "marital_status": "worried", "journey_purpose": "frustrated"},
    "ConfusedNovice": {"dob_picker": "overwhelmed", "time_of_birth": "anxious", "place_of_birth": "confused"},
}

NODE_SCORES = {
    "mobile_number":   (4.5, 5.0, 4.0),
    "otp_verify":      (6.5, 7.0, 6.0),
    "name_input":      (6.0, 7.0, 5.5),
    "gender_select":   (5.5, 6.5, 5.0),
    "marital_status":  (5.5, 6.0, 4.5),
    "dob_picker":      (5.0, 5.5, 4.5),
    "time_of_birth":   (5.0, 5.5, 5.0),
    "place_of_birth":  (4.5, 4.5, 4.5),
    "journey_purpose": (5.5, 5.0, 4.5),
    "ai_chat":         (5.0, 5.0, 4.0),
}

FRICTION_BY_NODE = {
    "mobile_number":   [
        "Linking phone number to astrology app creates social stigma anxiety",
        "WhatsApp/UPI identity at risk — not comfortable sharing",
    ],
    "otp_verify":      ["OTP delay frustrating", "SMS not received"],
    "name_input":      ["Surprised onboarding is multi-step", "Expected chat immediately"],
    "gender_select":   ["Binary-only options feel exclusionary"],
    "marital_status":  ["'Separated' option missing", "Suspicious of data use for targeting"],
    "dob_picker":      [
        "Calendar scroll-backwards months UI very slow for 1980s/90s users",
        "Don't know Gregorian DOB — only Hindu calendar",
    ],
    "time_of_birth":   [
        "Don't know exact birth time, no approximate option",
        "Unsure whether to use IST or current timezone",
    ],
    "place_of_birth":  [
        "City not in dropdown — Tier-2/3 city or NRI",
        "No search field or typo tolerance",
    ],
    "journey_purpose": [
        "Only 3 options: Marriage/Career/Relationship — my concern is health",
        "9 screens of onboarding to reach this narrow option list",
    ],
    "ai_chat":         [
        "Generic Rahu/Saturn planetary analysis doesn't answer 'Does he miss me?'",
        "Expected personalised advice, got generic transit report",
    ],
}

# Event → node mapping (onboarding_complete → virtual flow_complete node)
EVENT_NODE_MAPPING = {
    "mobile_number_viewed": "mobile_number",
    "otp_viewed":           "otp_verify",
    "name_viewed":          "name_input",
    "gender_viewed":        "gender_select",
    "marital_viewed":       "marital_status",
    "dob_viewed":           "dob_picker",
    "time_viewed":          "time_of_birth",
    "place_viewed":         "place_of_birth",
    "purpose_viewed":       "journey_purpose",
    "chat_started":         "ai_chat",
    "onboarding_complete":  "flow_complete",  # virtual — marks ai_chat as "continued"
}


# ---------------------------------------------------------------------------
# Build synthetic journey results
# ---------------------------------------------------------------------------

def _build_journey_results(num_personas: int = 50, seed_offset: int = 0) -> list:
    """
    Build synthetic journey_results with uncalibrated drop-off rates.

    Personas are assigned archetypes (Skeptic/Pragmatist/Enthusiast/ConfusedNovice)
    with archetype-specific drop-off modifiers — required for H4 archetype
    differentiation scoring to produce meaningful results.
    """
    journeys = []

    for i in range(num_personas):
        persona_id = f"sa_synth_{seed_offset + i:04d}"
        archetype = ARCHETYPES[i % len(ARCHETYPES)]
        arch_mods = ARCHETYPE_MODIFIERS.get(archetype, {})
        drop_emotions = DROP_EMOTIONS.get(archetype, {})

        decisions = []
        dropped_at = None
        completed = True

        for node_id in NODE_ORDER:
            base_rate = UNCAL_DROP_RATES[node_id]
            drop_rate = base_rate * arch_mods.get(node_id, 1.0)
            drop_rate = min(1.0, drop_rate)

            t, c, v = NODE_SCORES[node_id]
            time_spent = max(1, int(random.gauss(AVG_TIMES[node_id], AVG_TIMES[node_id] * 0.3)))
            emotion = NODE_EMOTIONS[node_id]
            friction = random.sample(FRICTION_BY_NODE[node_id], k=min(1, len(FRICTION_BY_NODE[node_id])))

            # Persona-level noise
            t += random.gauss(0, 0.5)
            c += random.gauss(0, 0.5)
            v += random.gauss(0, 0.5)
            t = max(1.0, min(10.0, t))
            c = max(1.0, min(10.0, c))
            v = max(1.0, min(10.0, v))

            will_drop = random.random() < drop_rate
            outcome = "DROP_OFF" if will_drop else "CONTINUE"
            if node_id == "ai_chat":
                outcome = "DROP_OFF" if will_drop else "COMPLETE"

            # Use archetype-specific exit emotion if dropping
            if will_drop and node_id in drop_emotions:
                emotion = drop_emotions[node_id]
            # Completers at terminal node end positively
            if not will_drop and node_id == "ai_chat":
                emotion = "satisfied"

            decisions.append({
                "node_id":                node_id,
                "view_name":              node_id.replace("_", " ").title(),
                "node_type":              "TERMINAL" if node_id == "ai_chat" else "LINEAR",
                "step_type":              "MANDATORY",
                "selected_choice":        outcome,
                "decision_outcome":       outcome,
                "trust_score":            round(t, 1),
                "clarity_score":          round(c, 1),
                "value_perception_score": round(v, 1),
                "time_spent_seconds":     time_spent,
                "friction_points":        friction,
                "emotional_state":        emotion,
                "drop_off_reason":        f"Synthetic friction at {node_id}" if will_drop else None,
            })

            if will_drop:
                dropped_at = node_id
                completed = False
                break

        path = [d["node_id"] for d in decisions]
        journeys.append({
            "persona_uuid":        persona_id,
            "flow_id":             FLOW_ID,
            "completed_flow":      completed,
            "path_taken":          path,
            "dropped_off_at_node": dropped_at,
            "decisions":           decisions,
            "total_time_seconds":  sum(d["time_spent_seconds"] for d in decisions),
            "key_selections":      {},
            "final_price_inr":     None,
            "overall_monologue":   "",
            "drop_off_reason":     f"Dropped at {dropped_at}" if dropped_at else None,
            "persona": {
                "occupation":           "Software Engineer",
                "age":                  28,
                "behavioral_archetype": archetype,
            },
        })

    return journeys


# ---------------------------------------------------------------------------
# Fetch real analytics → RealNodeMetrics (with optional session subset)
# ---------------------------------------------------------------------------

async def _fetch_all_events(dag_flow):
    """Load all events from CSV and build session funnels + node_events."""
    source_cfg = AnalyticsSourceConfig(
        source_type="csv",
        credentials={"file_path": "data/superastro_analytics.csv"},
        date_range_days=90,
        filters={
            "column_map": {
                "event_name": "event",
                "user_id": "distinct_id",
                "timestamp": "time",
                "session_id": "session_id",
                "time_spent": "time_spent_seconds",
            },
            "event_names": (
                "mobile_number_viewed,otp_viewed,name_viewed,gender_viewed,"
                "marital_viewed,dob_viewed,time_viewed,place_viewed,"
                "purpose_viewed,chat_started,onboarding_complete"
            ),
        },
    )
    connector = CSVConnector()
    start, end = date_range_from_config(source_cfg)
    raw_events = await connector.fetch_events(source_cfg, start, end)

    mapper = EventMapper()
    node_events, mapping_report = mapper.map_events_to_nodes(raw_events, EVENT_NODE_MAPPING, dag_flow)
    session_funnels = mapper.build_session_funnels(raw_events, EVENT_NODE_MAPPING, dag_flow)
    return raw_events, session_funnels, node_events, mapping_report


def _split_sessions(session_funnels, node_events, holdout_fraction: float = HOLDOUT_FRACTION):
    """
    Split session_funnels 80/20 into train/holdout sets.
    Returns (train_funnels, train_node_events, holdout_funnels, holdout_node_events).

    Shuffles before splitting so the holdout is a representative random sample
    (not just the last sessions, which would be all-completers given generation order).
    """
    n = len(session_funnels)
    n_holdout = max(1, int(n * holdout_fraction))
    n_train = n - n_holdout

    # Shuffle with fixed seed for reproducibility
    shuffled = session_funnels[:]
    rng = random.Random(99)
    rng.shuffle(shuffled)

    # Stratified split (deterministic after shuffle)
    train_funnels = shuffled[:n_train]
    holdout_funnels = shuffled[n_train:]

    # For node_events: since they're aggregated by node_id across all sessions,
    # we split by proportionally sub-sampling each node's events
    def _split_node_events(ne):
        train_ne, holdout_ne = {}, {}
        for nid, evs in ne.items():
            n_total = len(evs)
            n_h = max(1, int(n_total * holdout_fraction))
            n_t = n_total - n_h
            train_ne[nid] = evs[:n_t]
            holdout_ne[nid] = evs[n_t:]
        return train_ne, holdout_ne

    train_ne, holdout_ne = _split_node_events(node_events)
    return train_funnels, train_ne, holdout_funnels, holdout_ne


# ---------------------------------------------------------------------------
# Stability: run 3 sub-batches, compute CI half-width on completion rate
# ---------------------------------------------------------------------------

def _compute_stability(num_personas: int = 50, n_batches: int = 3):
    """
    Run n_batches independent sub-batches, compute:
      - completion rates per batch
      - batch_consistency [0, 1] = 1 - CoV(completion_rates)
      - ci95_halfwidth_pct = 1.96 × std / √n_batches × 100
    """
    batch_size = num_personas // n_batches
    rates = []
    for b in range(n_batches):
        jrs = _build_journey_results(batch_size, seed_offset=b * batch_size + 1000)
        completed = sum(1 for j in jrs if j["completed_flow"])
        rates.append(completed / len(jrs))

    mean_rate = mean(rates)
    std_rate = stdev(rates) if len(rates) > 1 else 0.0
    cov = std_rate / mean_rate if mean_rate > 1e-6 else 0.0
    batch_consistency = max(0.0, min(1.0, 1.0 - cov))
    ci95 = 1.96 * std_rate / math.sqrt(n_batches) * 100

    return {
        "batch_rates": [round(r * 100, 1) for r in rates],
        "mean_completion_pct": round(mean_rate * 100, 1),
        "batch_consistency": round(batch_consistency, 4),
        "completion_rate_ci95_halfwidth_pct": round(ci95, 2),
        "n_batches": n_batches,
    }


# ---------------------------------------------------------------------------
# Print delta report
# ---------------------------------------------------------------------------

def _print_delta_report(report, iteration: int):
    sev_icon = {"ok": "OK  ", "moderate": "WARN", "critical": "CRIT"}
    print(f"\n  ── Iteration {iteration} Delta Report ──")
    print(f"  Convergence: {report.overall_convergence_metric:.1f}%  bias={report.overall_bias}")
    for node_id in NODE_ORDER:
        d = report.node_deltas.get(node_id)
        if d is None:
            continue
        if d.skipped:
            print(f"    SKIP  {node_id:<22}  sample too small")
            continue
        icon = sev_icon.get(d.severity, "?   ")
        real_drop = d.real.drop_off_rate_pct or 0
        sim_drop = d.simulated.drop_off_rate_pct
        delta = d.drop_off_delta_pct
        print(f"    {icon}  {node_id:<22}  real={real_drop:5.1f}%  sim={sim_drop:5.1f}%  Δ={delta:+.1f}%")


# ---------------------------------------------------------------------------
# Main calibration loop
# ---------------------------------------------------------------------------

async def main():
    print("=" * 70)
    print("SuperAstro Calibration — offline synthetic loop (full Blok validation)")
    print("=" * 70)

    # Load DAG
    dag_path = BASE_DIR / DAG_CONFIG_PATH
    dag_dict = json.loads(dag_path.read_text())
    dag_flow = dag_flow_from_dict(dag_dict)
    print(f"\nLoaded DAG: {FLOW_ID} ({len(dag_flow.nodes)} nodes)")

    # ------------------------------------------------------------------
    # [1] Load analytics, holdout split
    # ------------------------------------------------------------------
    print("\n[1] Fetching real analytics + holdout split...")
    raw_events, all_funnels, all_node_events, mapping_report = await _fetch_all_events(dag_flow)
    print(f"  Loaded {len(raw_events)} raw events, {len(all_funnels)} sessions")

    train_funnels, train_node_events, holdout_funnels, holdout_node_events = _split_sessions(
        all_funnels, all_node_events
    )
    print(f"  Split: {len(train_funnels)} train / {len(holdout_funnels)} holdout sessions")

    extractor = RealMetricsExtractor()
    real_metrics_train = extractor.extract_node_metrics(train_funnels, train_node_events, dag_flow)
    real_metrics_holdout = extractor.extract_node_metrics(holdout_funnels, holdout_node_events, dag_flow)

    print("\n  Train funnel:")
    for node_id in NODE_ORDER:
        rm = real_metrics_train.get(node_id)
        if rm:
            print(f"    {node_id:<22}  drop={rm.drop_off_rate_pct:5.1f}%  n={rm.sample_size}")

    print("\n  Holdout funnel:")
    for node_id in NODE_ORDER:
        rm = real_metrics_holdout.get(node_id)
        if rm:
            print(f"    {node_id:<22}  drop={rm.drop_off_rate_pct:5.1f}%  n={rm.sample_size}")

    # ------------------------------------------------------------------
    # [2] Stability: 3 sub-batches → batch_consistency + CI half-width
    # ------------------------------------------------------------------
    print("\n[2] Computing stability (3 sub-batches)...")
    stability = _compute_stability(num_personas=60, n_batches=3)
    print(f"  Batch completion rates: {stability['batch_rates']}%")
    print(f"  Batch consistency: {stability['batch_consistency']:.2%}")
    print(f"  CI 95% half-width: ±{stability['completion_rate_ci95_halfwidth_pct']:.1f}pp")

    # ------------------------------------------------------------------
    # [3] Calibration iterations (train set only)
    # ------------------------------------------------------------------
    config = calibration_config_store.load(DAG_CONFIG_PATH)
    if config is None:
        print(f"\n[!] Creating config on the fly for {FLOW_ID}...")
        config = CalibrationConfig(
            flow_id=FLOW_ID,
            analytics_sources=[
                AnalyticsSourceConfig(
                    source_type="csv",
                    credentials={"file_path": "data/superastro_analytics.csv"},
                    date_range_days=90,
                    filters={
                        "column_map": {
                            "event_name": "event",
                            "user_id": "distinct_id",
                            "timestamp": "time",
                            "session_id": "session_id",
                            "time_spent": "time_spent_seconds",
                        },
                        "event_names": (
                            "mobile_number_viewed,otp_viewed,name_viewed,gender_viewed,"
                            "marital_viewed,dob_viewed,time_viewed,place_viewed,"
                            "purpose_viewed,chat_started,onboarding_complete"
                        ),
                    },
                )
            ],
            event_node_mapping=EVENT_NODE_MAPPING,
            max_iterations=NUM_ITERATIONS,
            convergence_threshold_pct=5.0,
            min_sample_size=5,
            tribe_enabled=False,
        )

    current_params = config.calibration_params
    sim_extractor = SimulatedMetricsExtractor()

    best_convergence = float("inf")
    best_params = current_params
    best_run_id = None

    print(f"\n[3] Running {NUM_ITERATIONS} calibration iterations (train set)...")

    for iteration in range(1, NUM_ITERATIONS + 1):
        print(f"\n  ── Iteration {iteration}/{NUM_ITERATIONS} ──")

        # Build synthetic journeys
        journeys = _build_journey_results(num_personas=60, seed_offset=iteration * 100)
        completions = sum(1 for j in journeys if j["completed_flow"])
        sim_rate = completions / len(journeys) * 100
        print(f"  Synthetic batch: {len(journeys)} personas, {completions} completed ({sim_rate:.1f}%)")

        # Extract sim metrics (vs TRAIN real metrics)
        sim_metrics = sim_extractor.extract(journeys)
        node_deltas = compute_node_deltas(real_metrics_train, sim_metrics, min_sample_size=config.min_sample_size)
        delta_report = build_delta_report(node_deltas)
        _print_delta_report(delta_report, iteration)

        # Emotion analysis
        profiles = emotion_analyzer.extract_profiles(journeys)
        real_drop_rates = {
            nid: real_metrics_train[nid].drop_off_rate_pct or 0
            for nid in real_metrics_train
            if real_metrics_train[nid].drop_off_rate_pct is not None
        }
        emotion_signals = emotion_analyzer.compute_signals(profiles, real_drop_rates)

        # Coherence analysis on this batch's journeys
        coherence_report = coherence_scorer.score(journeys)
        print(
            f"  Coherence: {coherence_report.overall_coherence_score:.0%}  "
            f"H1={coherence_report.per_hypothesis_pass_rate['h1_trust_monotonicity']:.0%}  "
            f"H2={coherence_report.per_hypothesis_pass_rate['h2_friction_per_screen']:.0%}  "
            f"H3={coherence_report.per_hypothesis_pass_rate['h3_emotional_direction']:.0%}  "
            f"H4={coherence_report.per_hypothesis_pass_rate['h4_archetype_differentiation']:.0%}"
        )

        # Holdout delta: sim vs holdout sessions
        holdout_node_deltas = compute_node_deltas(
            real_metrics_holdout, sim_metrics, min_sample_size=1
        )
        holdout_delta_report = build_delta_report(holdout_node_deltas)
        holdout_delta = holdout_delta_report.overall_convergence_metric
        print(f"  Holdout Δ: {holdout_delta:.1f}%  (train Δ: {delta_report.overall_convergence_metric:.1f}%)")

        # Mechanism overlap
        new_params_preview = parameter_adjuster.compute_new_params(
            report=delta_report,
            current_params=current_params,
            emotion_signals=emotion_signals,
            dag_node_order=NODE_ORDER,
            iteration=iteration,
        )
        mechanism_overlap = emotion_analyzer.compute_mechanism_overlap(
            profiles, new_params_preview.emotion_context_hints
        )
        mean_mech_overlap = (
            sum(mechanism_overlap.values()) / len(mechanism_overlap)
            if mechanism_overlap else None
        )

        # Behavioral fidelity (all 4 Blok components)
        fidelity_report = behavioral_fidelity_scorer.score(
            mean_probability_fidelity=delta_report.mean_probability_fidelity,
            coherence_score=coherence_report.overall_coherence_score,
            batch_consistency=stability["batch_consistency"],
            ci95_halfwidth_pct=stability["completion_rate_ci95_halfwidth_pct"],
            holdout_delta=holdout_delta,
            calibration_threshold_pct=config.convergence_threshold_pct,
        )
        print(f"  Behavioral fidelity: {fidelity_report.fidelity_pct:.1f}% ({fidelity_report.grade} — {fidelity_report.grade_label})")

        # Save fully-populated RunObservation
        run_id = f"superastro_iter_{iteration:04d}_{uuid.uuid4().hex[:8]}"
        observation = RunObservation(
            run_id=run_id,
            flow_id=FLOW_ID,
            iteration=iteration,
            convergence_metric=delta_report.overall_convergence_metric,
            converged=delta_report.overall_convergence_metric <= config.convergence_threshold_pct,
            overall_bias=delta_report.overall_bias,
            critical_nodes=delta_report.critical_nodes,
            moderate_nodes=delta_report.moderate_nodes,
            ok_nodes=delta_report.ok_nodes,
            skipped_nodes=delta_report.skipped_nodes,
            params_applied=current_params.model_dump(),
            params_after=new_params_preview.model_dump(),
            mapping_report=mapping_report,
            num_journeys=len(journeys),
            num_completions=completions,
            sim_completion_rate_pct=sim_rate,
            calibration_mode="proportional",
            batch_consistency=stability["batch_consistency"],
            mean_mechanism_overlap=mean_mech_overlap,
            stability=stability,
            coherence=coherence_report.to_dict(),
            behavioral_fidelity=fidelity_report.to_dict(),
            emotion_profiles={nid: p.model_dump() for nid, p in profiles.items()},
            emotion_signals={nid: s.model_dump() for nid, s in emotion_signals.items()},
        )
        calibration_run_store.save_observation(
            observation, journeys, real_metrics_train, sim_metrics, delta_report
        )

        if delta_report.overall_convergence_metric < best_convergence:
            best_convergence = delta_report.overall_convergence_metric
            best_params = new_params_preview
            best_run_id = run_id

        current_params = new_params_preview

        if observation.converged:
            print(f"\n  Converged at iteration {iteration}! Δ={delta_report.overall_convergence_metric:.1f}%")
            break

    # ------------------------------------------------------------------
    # [4] Save final calibration params
    # ------------------------------------------------------------------
    print(f"\n[4] Best run: {best_run_id}  (Δ={best_convergence:.1f}%)")

    from src.core.dag_flow_simulator import hash_node_content
    content_hashes = {nid: hash_node_content(node) for nid, node in dag_flow.nodes.items()}

    best_params = CalibrationParams(
        scoring_anchor_offsets=best_params.scoring_anchor_offsets,
        emotion_context_hints=best_params.emotion_context_hints,
        completion_rate_target=best_params.completion_rate_target,
        persona_mix_hint=best_params.persona_mix_hint,
        tribe_score_overrides=best_params.tribe_score_overrides,
        content_hashes=content_hashes,
    )
    config.event_node_mapping = EVENT_NODE_MAPPING
    config.calibration_params = best_params
    config.last_calibrated_at = datetime.utcnow()
    calibration_config_store.save(DAG_CONFIG_PATH, config)
    print(f"  Saved → product_flow/superastro/calibration_config.json")

    # ------------------------------------------------------------------
    # [5] Final report
    # ------------------------------------------------------------------
    print("\n[5] Calibration params (scoring offsets):")
    for node_id in NODE_ORDER:
        o = best_params.scoring_anchor_offsets.get(node_id)
        if o:
            print(
                f"    {node_id:<22}  trust={o.get('trust_offset', 0):+.2f}  "
                f"value={o.get('value_offset', 0):+.2f}  clarity={o.get('clarity_offset', 0):+.2f}"
            )
        else:
            print(f"    {node_id:<22}  (no offset — converged OK)")

    print(f"\n  Emotion hints: {len(best_params.emotion_context_hints)} nodes")
    print(f"  Content hashes: {len(content_hashes)} nodes")
    print(f"  Persona mix hint: {(best_params.persona_mix_hint or '')[:80]}...")
    print(f"  Completion rate target: {best_params.completion_rate_target}%")

    print("\n[6] Validation summary:")
    print(f"  Train Δ:           {best_convergence:.1f}%  (threshold {config.convergence_threshold_pct}%)")
    print(f"  Batch consistency: {stability['batch_consistency']:.1%}")
    print(f"  CI 95% half-width: ±{stability['completion_rate_ci95_halfwidth_pct']:.1f}pp")
    print(f"  Holdout Δ:         {holdout_delta:.1f}%")

    # Load best run's behavioral_fidelity for final summary
    try:
        best_obs_meta = json.loads(
            (BASE_DIR / "calibration_runs" / FLOW_ID / best_run_id / "meta.json").read_text()
        )
        bf = best_obs_meta.get("behavioral_fidelity", {})
        coh = best_obs_meta.get("coherence", {})
        if bf:
            print(f"\n  Behavioral fidelity: {bf.get('fidelity_pct')}% ({bf.get('grade')} — {bf.get('grade_label')})")
            cs = bf.get("component_scores", {})
            print(f"    Decision alignment:  {cs.get('decision_alignment', 'N/A')}")
            print(f"    Trajectory coherence:{cs.get('trajectory_coherence', 'N/A')}")
            print(f"    Inter-run stability: {cs.get('inter_run_stability', 'N/A')}")
            print(f"    Holdout validation:  {cs.get('holdout_validation', 'N/A')}")
        if coh:
            print(f"\n  Coherence detail:")
            hr = coh.get("per_hypothesis_pass_rate", {})
            print(f"    H1 trust trend:         {hr.get('h1_trust_monotonicity', 'N/A'):.0%}")
            print(f"    H2 friction/screen:     {hr.get('h2_friction_per_screen', 'N/A'):.0%}")
            print(f"    H3 emotional direction: {hr.get('h3_emotional_direction', 'N/A'):.0%}")
            print(f"    H4 archetype differ.:   {hr.get('h4_archetype_differentiation', 'N/A'):.0%}")
    except Exception:
        pass

    print("\nCalibration complete.")
    print("=" * 70)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
