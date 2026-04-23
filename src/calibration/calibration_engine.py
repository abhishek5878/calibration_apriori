"""
CalibrationEngine — orchestrates the full calibration loop.

Algorithm (per iteration):
  1. Fetch real analytics from all configured sources (async, parallel)
  2. Merge events across sources
  3. Map events → DAG nodes; build session funnels; produce MappingReport
  4. Extract RealNodeMetrics per node
  5. [If tribe_enabled] Score all flow screens with TRIBE v2
  6. Run simulation with current calibration_params injected
     (params include scoring_anchor_offsets + emotion_context_hints)
  7. Extract SimulatedNodeMetrics from journey_results
  8. Analyze emotion profiles from journey_results (grounded in Anthropic
     emotion circuits research) → compute emotion mismatch signals
  9. Compute NodeDeltas
  10. Check convergence → stop if mean abs delta < threshold
  11. Compute new CalibrationParams:
      - mode="proportional": adaptive gain with emotion weighting + cascade
      - mode="epoch": Jacobian-estimated gradient step + LR schedule
      - mode="genetic": (future) population evolution across genomes
      - mode="auto": proportional for iter 1-2, epoch for iter 3+,
                     switch to GA if plateau detected
  12. Save updated config + full RunObservation to disk
  13. Repeat until converged or max_iterations reached
  14. Yield CalibrationProgressEvent at each step (for streaming API)

The engine is also callable standalone (CLI) via run_blocking().
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, List, Optional

from src.calibration.analytics.amplitude_connector import AmplitudeConnector
from src.calibration.analytics.base import merge_events, date_range_from_config
from src.calibration.analytics.csv_connector import CSVConnector
from src.calibration.analytics.mixpanel_connector import MixpanelConnector
from src.calibration.analytics.moengage_connector import MoEngageConnector
from src.calibration.analytics.posthog_connector import PostHogConnector
from src.calibration.coherence_scorer import coherence_scorer
from src.calibration.config_store import CalibrationConfigStore
from src.calibration.delta_computer import build_delta_report, compute_node_deltas
from src.calibration.emotion_analyzer import emotion_analyzer
from src.calibration.epoch_calibrator import epoch_calibrator
from src.calibration.event_mapper import EventMapper
from src.calibration.fidelity_scorer import behavioral_fidelity_scorer
from src.calibration.metrics_extractor import RealMetricsExtractor, SimulatedMetricsExtractor
from src.calibration.models import (
    AnalyticsSourceConfig,
    CalibrationConfig,
    CalibrationMode,
    CalibrationParams,
    CalibrationProgressEvent,
    CalibrationRun,
    DeltaReport,
    MappingReport,
    RawAnalyticsEvent,
    RunObservation,
    TRIBEScreenScore,
)
from src.calibration.bayesian_calibrator import BayesianCalibrator
from src.calibration.genetic_calibrator import GeneticCalibrator
from src.calibration.models import GAGenome
from src.calibration.parameter_adjuster import parameter_adjuster
from src.calibration.pareto_calibrator import ParetoCalibrator
from src.calibration.prior_library import calibration_prior_library
from src.calibration.reliability_diagrams import reliability_scorer
from src.calibration.run_store import CalibrationRunStore
from src.calibration.tribe_scorer import tribe_scorer
from src.core.dag_flow import DAGFlow

logger = logging.getLogger(__name__)

_CONNECTOR_MAP = {
    "amplitude": AmplitudeConnector,
    "mixpanel": MixpanelConnector,
    "moengage": MoEngageConnector,
    "posthog": PostHogConnector,
    "csv": CSVConnector,
    "hotjar": CSVConnector,  # Hotjar exports are CSVs
}


class CalibrationEngine:

    def __init__(self):
        self._config_store = CalibrationConfigStore()
        self._run_store = CalibrationRunStore()
        self._event_mapper = EventMapper()
        self._real_extractor = RealMetricsExtractor()
        self._sim_extractor = SimulatedMetricsExtractor()

    # -------------------------------------------------------------------------
    # Main streaming loop
    # -------------------------------------------------------------------------

    async def run_calibration(
        self,
        dag_config_path: str,
        dag_flow: DAGFlow,
        simulation_orchestrator,       # SimulationOrchestrator instance
        target_group: str,
        num_personas: int = 20,
        product_domain: str = "fintech",
        country: str = "IN",
        max_iterations: Optional[int] = None,
        convergence_threshold_pct: Optional[float] = None,
        mode: CalibrationMode = "auto",
        n_batches: int = 3,
    ) -> AsyncGenerator[CalibrationProgressEvent, None]:
        """
        Full calibration loop. Yields CalibrationProgressEvent at each step.
        Use as: async for event in engine.run_calibration(...): ...
        """
        config = self._config_store.load(dag_config_path)
        if config is None:
            yield CalibrationProgressEvent(
                type="error",
                data={"message": f"No calibration_config.json found alongside {dag_config_path}. Run /api/v1/calibration/setup first."},
            )
            return

        max_iter = max_iterations or config.max_iterations
        threshold = convergence_threshold_pct or config.convergence_threshold_pct

        # Drift check: warn if offsets were calibrated more than 30 days ago.
        # After that threshold, real user behaviour may have shifted enough that
        # the saved offsets are correcting for a product state that no longer exists.
        _DRIFT_WARNING_DAYS = 30
        offset_age_days: Optional[int] = None
        drift_warning: Optional[str] = None
        if config.last_calibrated_at and config.calibration_params.scoring_anchor_offsets:
            age = (datetime.utcnow() - config.last_calibrated_at).days
            offset_age_days = age
            if age > _DRIFT_WARNING_DAYS:
                drift_warning = (
                    f"Calibration offsets are {age} days old (threshold: {_DRIFT_WARNING_DAYS} days). "
                    f"User behaviour may have drifted. Re-calibration recommended before "
                    f"making product decisions from simulation output."
                )
                logger.warning("Drift warning: %s", drift_warning)

        yield CalibrationProgressEvent(
            type="calibration_started",
            data={
                "flow_id": config.flow_id,
                "max_iterations": max_iter,
                "threshold_pct": threshold,
                "offset_age_days": offset_age_days,
                "drift_warning": drift_warning,
            },
        )

        if drift_warning:
            yield CalibrationProgressEvent(
                type="error",
                data={"message": drift_warning, "severity": "warning", "offset_age_days": offset_age_days},
            )

        # Step 1: Fetch real analytics (once, reused across iterations)
        events = await self._fetch_all_analytics(config)

        # Step 2: Map events → node bins + session funnels + MappingReport (once)
        node_bins, mapping_report = self._event_mapper.map_events_to_nodes(
            events, config.event_node_mapping, dag_flow
        )
        session_funnels = self._event_mapper.build_session_funnels(
            events, config.event_node_mapping, dag_flow
        )

        # Step 2b: Build timed funnels (carries per-node dwell times for attribution).
        timed_funnels = self._event_mapper.build_timed_session_funnels(
            events, config.event_node_mapping, dag_flow
        )

        # Step 2c: Holdout split (80/20 — once, reused every iteration).
        train_timed, holdout_timed = self._split_sessions(timed_funnels)
        train_funnels = [[nid for nid, _ in s] for s in train_timed]
        holdout_funnels = [[nid for nid, _ in s] for s in holdout_timed]

        # Time-weighted attribution on train set: re-attributes drops to the node
        # where the user actually dwelt long before quitting (not the nominal exit node).
        real_metrics = self._real_extractor.extract_node_metrics_timed(
            train_timed, node_bins, dag_flow
        )
        real_metrics_holdout = self._real_extractor.extract_node_metrics_timed(
            holdout_timed, node_bins, dag_flow
        ) if holdout_timed else {}

        yield CalibrationProgressEvent(
            type="analytics_fetched",
            data={
                "total_events": len(events),
                "sources": list({e.source for e in events}),
                "mapped_events": mapping_report.mapped_events,
                "unmapped_events": mapping_report.unmapped_events,
                "fuzzy_matches": [
                    {"event": m.event_name, "node": m.matched_node_id, "confidence": m.confidence}
                    for m in mapping_report.fuzzy_matches
                ],
                "unmapped_types": mapping_report.unmapped_types,
                "nodes_with_data": mapping_report.nodes_with_data,
                "train_sessions": len(train_funnels),
                "holdout_sessions": len(holdout_funnels),
            },
        )

        # Step 3: TRIBE scoring (once, cached)
        tribe_scores: Dict[str, TRIBEScreenScore] = {}
        if config.tribe_enabled and config.tribe_screen_paths:
            tribe_scores = await tribe_scorer.score_all_flow_screens(config.tribe_screen_paths)
            yield CalibrationProgressEvent(
                type="tribe_scored",
                data={"scored_nodes": list(tribe_scores.keys())},
            )

        # Resolve effective calibration mode
        effective_mode = mode
        epoch_calibrator.reset()
        _genetic_calibrator = GeneticCalibrator()
        _pareto_calibrator = ParetoCalibrator()
        _bayesian_calibrator: Optional[BayesianCalibrator] = None
        _stagnation_counter: Dict[str, int] = {}  # node_id → consecutive iters without offset change
        _STAGNATION_LIMIT = 5

        # DAG node topological order (for cascade + epoch calibrator)
        dag_node_order = list(dag_flow.nodes.keys()) if hasattr(dag_flow, "nodes") else []

        # Genetic escape state — used when epoch plateaus twice in auto mode.
        # Population is evaluated lazily: one genome per iteration (no extra sim runs).
        _ga_population: Optional[List[GAGenome]] = None
        _ga_current_idx: int = 0          # index of genome whose params are active this iteration
        _ga_base_params: Optional[CalibrationParams] = None
        _consecutive_plateaus: int = 0
        _GA_INLINE_POP_SIZE = 3           # current + proportional-estimate + 1 random

        # Inject warm priors from cross-flow prior library before iteration 1.
        # For nodes with no existing offsets, populate with similarity-weighted
        # offsets from previously calibrated similar screens (meta-learning lite).
        # Expected benefit: reduce average iterations from ~4 to ~2-3 for flows
        # that reuse common UI components (plan selection, registration, checkout).
        if config.calibration_params.is_empty():
            warm_priors = calibration_prior_library.get_priors(dag_flow)
            if warm_priors:
                config.calibration_params.scoring_anchor_offsets = warm_priors
                logger.info(
                    "Prior library: injected warm priors for %d nodes as iteration-0 offsets",
                    len(warm_priors),
                )
                yield CalibrationProgressEvent(
                    type="calibration_started",
                    data={
                        "prior_transfer": True,
                        "prior_nodes": list(warm_priors.keys()),
                        "library_stats": calibration_prior_library.stats(),
                    },
                )

        # Calibration loop
        for iteration in range(1, max_iter + 1):
            logger.info(
                "Calibration iteration %d/%d (flow: %s, mode: %s)",
                iteration, max_iter, config.flow_id, effective_mode,
            )
            current_params = config.calibration_params
            run_id = uuid.uuid4().hex[:8]

            # Run N batches with different persona seeds; average metrics across them.
            # This prevents calibrating against a single deterministic fixed point —
            # each batch draws different personas, so the averaged signal is more
            # representative of the true simulator behaviour.
            journey_results, sim_metrics, batch_consistency, stability = await self._run_simulation_batched(
                simulation_orchestrator,
                dag_flow,
                target_group,
                num_personas,
                product_domain,
                country,
                current_params,
                n_batches=n_batches,
            )

            yield CalibrationProgressEvent(
                type="simulation_complete",
                iteration=iteration,
                data={
                    "num_journeys": len(journey_results),
                    "iteration": iteration,
                    "run_id": run_id,
                    "mode": effective_mode,
                    "n_batches": n_batches,
                    "batch_consistency": round(batch_consistency, 3),
                    "stability": stability,
                },
            )

            # Emotion circuit analysis (Anthropic research grounding)
            emotion_profiles = emotion_analyzer.extract_profiles(journey_results)
            real_drop_off_rates = {
                node_id: (m.drop_off_rate_pct or 0.0)
                for node_id, m in real_metrics.items()
                if m.drop_off_rate_pct is not None
            }
            emotion_signals = emotion_analyzer.compute_signals(
                emotion_profiles,
                real_drop_off_rates,
                tribe_scores=tribe_scores or None,
            )

            # Mechanism overlap: do sim friction themes match real friction themes?
            # This is the "convergence ≠ correctness" check — rates can match but
            # for the wrong reasons. Low overlap = offsets are correct but mechanisms aren't.
            mechanism_overlap = emotion_analyzer.compute_mechanism_overlap(
                emotion_profiles,
                current_params.emotion_context_hints,
            )
            mean_overlap = (
                sum(mechanism_overlap.values()) / len(mechanism_overlap)
                if mechanism_overlap else None
            )
            if mean_overlap is not None and mean_overlap < 0.3:
                logger.warning(
                    "Low mechanism overlap at iter %d (%.0f%%). Sim drop-off rates may match "
                    "real rates for wrong reasons. Consider qualitative user research to "
                    "validate friction themes.",
                    iteration, mean_overlap * 100,
                )

            yield CalibrationProgressEvent(
                type="emotion_analyzed",
                iteration=iteration,
                data={
                    "nodes_analyzed": list(emotion_profiles.keys()),
                    "high_mismatch_nodes": [
                        nid for nid, sig in emotion_signals.items()
                        if sig.mismatch_score > 0.3
                    ],
                    "mechanism_overlap": mechanism_overlap,
                    "mean_mechanism_overlap": round(mean_overlap, 3) if mean_overlap is not None else None,
                    "emotion_summary": {
                        nid: {
                            "valence": round(p.valence, 2),
                            "anxiety": round(p.anxiety_score, 2),
                            "confusion": round(p.confusion_score, 2),
                        }
                        for nid, p in emotion_profiles.items()
                    },
                },
            )

            # Compute train delta (used for all param updates)
            node_deltas = compute_node_deltas(real_metrics, sim_metrics, config.min_sample_size)
            report = build_delta_report(node_deltas)

            # Holdout delta — purely diagnostic, never touches the adjuster.
            # Bootstrapped 5× to produce statistically defensible CI (±5pp target).
            holdout_metric: Optional[float] = None
            holdout_bootstrap: dict = {}
            overfitting_detected = False
            if real_metrics_holdout:
                holdout_deltas = compute_node_deltas(real_metrics_holdout, sim_metrics, config.min_sample_size)
                holdout_report = build_delta_report(holdout_deltas)
                holdout_metric = holdout_report.overall_convergence_metric
                train_metric = report.overall_convergence_metric

                # Bootstrap CI for holdout to quantify uncertainty in the holdout estimate
                holdout_bootstrap = self._bootstrap_holdout_ci(
                    holdout_timed,
                    node_bins,
                    dag_flow,
                    sim_metrics,
                    self._real_extractor,
                    config.min_sample_size,
                    n_bootstrap=5,
                )

                if train_metric > 0 and holdout_metric > 1.5 * train_metric:
                    overfitting_detected = True
                    logger.warning(
                        "Overfitting detected at iter %d: train_delta=%.1f%% holdout_delta=%.1f%% "
                        "(ratio=%.2fx > 1.5x threshold). Offsets may be memorising training sessions.",
                        iteration, train_metric, holdout_metric, holdout_metric / train_metric,
                    )

            # Intra-trajectory coherence (Blok component 2)
            coherence_report = coherence_scorer.score(journey_results)

            # Reliability diagrams: validate that LLM scores are predictively valid.
            # Measures whether higher trust/clarity/value → lower drop-off probability
            # (Spearman rank correlation per score dimension).
            reliability_report = reliability_scorer.score(journey_results)

            # Use bootstrapped holdout CI halfwidth for fidelity scoring when available
            holdout_ci_halfwidth = holdout_bootstrap.get("holdout_ci_halfwidth")
            holdout_for_fidelity = holdout_bootstrap.get("holdout_delta_mean", holdout_metric)

            # Behavioral fidelity headline (all available components)
            fidelity_report = behavioral_fidelity_scorer.score(
                mean_probability_fidelity=report.mean_probability_fidelity,
                coherence_score=coherence_report.overall_coherence_score,
                batch_consistency=batch_consistency,
                ci95_halfwidth_pct=stability.get("completion_rate_ci95_halfwidth_pct"),
                holdout_delta=holdout_for_fidelity,
                holdout_ci_halfwidth=holdout_ci_halfwidth,
                calibration_threshold_pct=threshold,
            )

            yield CalibrationProgressEvent(
                type="delta_computed",
                iteration=iteration,
                data={
                    "convergence_metric": report.overall_convergence_metric,
                    "holdout_metric": holdout_metric,
                    "overfitting_detected": overfitting_detected,
                    "bias": report.overall_bias,
                    "critical_nodes": report.critical_nodes,
                    "moderate_nodes": report.moderate_nodes,
                    "ok_nodes": report.ok_nodes,
                    "skipped_nodes": report.skipped_nodes,
                    "run_id": run_id,
                    "mean_probability_fidelity": report.mean_probability_fidelity,
                    "coherence": coherence_report.to_dict(),
                    "behavioral_fidelity": fidelity_report.to_dict(),
                    "reliability_diagrams": reliability_report.to_dict(),
                    "holdout_bootstrap": holdout_bootstrap,
                },
            )

            if overfitting_detected:
                yield CalibrationProgressEvent(
                    type="error",
                    iteration=iteration,
                    data={
                        "message": (
                            f"Overfitting warning at iter {iteration}: "
                            f"train_delta={report.overall_convergence_metric:.1f}% "
                            f"holdout_delta={holdout_metric:.1f}%. "
                            "Collect more real sessions before trusting these offsets."
                        ),
                        "run_id": run_id,
                        "train_delta": report.overall_convergence_metric,
                        "holdout_delta": holdout_metric,
                    },
                )

            # Check convergence
            converged = report.overall_convergence_metric < threshold

            # Determine effective mode for this iteration
            if effective_mode == "auto":
                if iteration <= 2:
                    iteration_mode = "proportional"
                else:
                    iteration_mode = "epoch"
            else:
                iteration_mode = effective_mode

            # Compute new params — skip update if batches are inconsistent (noisy signal).
            # Threshold: consistency < 0.5 means batches disagree too much to trust the delta.
            _CONSISTENCY_THRESHOLD = 0.5
            new_params = current_params
            if not converged and iteration < max_iter:
                if batch_consistency < _CONSISTENCY_THRESHOLD:
                    logger.warning(
                        "Skipping param update at iter %d: batch_consistency=%.2f < %.2f. "
                        "Batches disagree — carrying forward existing params.",
                        iteration, batch_consistency, _CONSISTENCY_THRESHOLD,
                    )

                elif _ga_population is not None:
                    # ── Genetic escape in progress ─────────────────────────────
                    # Record fitness for the genome whose params ran this iteration.
                    genome_being_evaluated = _ga_population[_ga_current_idx]
                    genome_being_evaluated.fitness = -report.overall_convergence_metric
                    genome_being_evaluated.evaluated_at_iteration = iteration
                    _ga_current_idx += 1

                    if _ga_current_idx < len(_ga_population):
                        # More genomes to test — activate the next one
                        next_genome = _ga_population[_ga_current_idx]
                        new_params = _genetic_calibrator.genome_to_params(next_genome, _ga_base_params)
                        logger.info(
                            "GA escape: evaluating genome %d/%d (genome_id=%s)",
                            _ga_current_idx + 1, len(_ga_population), next_genome.genome_id,
                        )
                    else:
                        # All genomes evaluated — pick the best and exit GA mode
                        evaluated = [g for g in _ga_population if g.fitness is not None]
                        best = _genetic_calibrator.best_genome(evaluated)
                        new_params = _genetic_calibrator.genome_to_params(best, _ga_base_params)
                        logger.info(
                            "GA escape complete at iter %d: best genome convergence=%.1f%% "
                            "(entry was %.1f%%)",
                            iteration, -best.fitness,
                            -(_ga_population[0].fitness or float("inf")),
                        )
                        yield CalibrationProgressEvent(
                            type="ga_generation_complete",
                            iteration=iteration,
                            data={
                                "status": "escape_complete",
                                "best_convergence_metric": round(-best.fitness, 2),
                                "entry_convergence_metric": round(
                                    -(_ga_population[0].fitness or 0), 2
                                ),
                                "improved": best.fitness > (_ga_population[0].fitness or float("-inf")),
                                "genome_results": [
                                    {
                                        "genome_id": g.genome_id,
                                        "convergence_metric": round(-(g.fitness or 0), 2),
                                        "evaluated_at_iteration": g.evaluated_at_iteration,
                                    }
                                    for g in evaluated
                                ],
                            },
                        )
                        # Reset GA state; also reset epoch calibrator (params jumped)
                        _ga_population = None
                        _ga_current_idx = 0
                        _ga_base_params = None
                        _consecutive_plateaus = 0
                        epoch_calibrator.reset()

                elif iteration_mode == "epoch":
                    new_params, epoch_record = epoch_calibrator.step(
                        report=report,
                        current_params=current_params,
                        epoch=iteration,
                        total_epochs=max_iter,
                        dag_node_order=dag_node_order or None,
                    )

                    if epoch_record.plateau_detected:
                        _consecutive_plateaus += 1
                    else:
                        _consecutive_plateaus = 0

                    if epoch_record.plateau_detected and effective_mode == "auto" and _consecutive_plateaus >= 2:
                        # ── Initiate genetic escape ────────────────────────────
                        # Epoch has stalled twice — explore via a small population.
                        # Genome 0 (current params) is already evaluated this iteration.
                        logger.info(
                            "Epoch plateau ×%d at iter %d — initiating genetic escape "
                            "(pop_size=%d, %d extra iterations)",
                            _consecutive_plateaus, iteration,
                            _GA_INLINE_POP_SIZE, _GA_INLINE_POP_SIZE - 1,
                        )
                        full_population = _genetic_calibrator.initialize_population(
                            current_params,
                            report,
                            generation=iteration,
                            emotion_signals=(
                                {k: v for k, v in emotion_signals.items()}
                                if emotion_signals else None
                            ),
                        )
                        # Take first _GA_INLINE_POP_SIZE genomes: current + proportional + 1 random
                        _ga_population = full_population[:_GA_INLINE_POP_SIZE]
                        _ga_base_params = current_params
                        # Genome 0 = current_params — evaluate already done this iteration
                        _ga_population[0].fitness = -report.overall_convergence_metric
                        _ga_population[0].evaluated_at_iteration = iteration
                        # Activate genome 1 for next iteration
                        _ga_current_idx = 1
                        new_params = _genetic_calibrator.genome_to_params(
                            _ga_population[1], _ga_base_params
                        )
                        yield CalibrationProgressEvent(
                            type="ga_generation_complete",
                            iteration=iteration,
                            data={
                                "status": "escape_started",
                                "consecutive_plateaus": _consecutive_plateaus,
                                "population_size": _GA_INLINE_POP_SIZE,
                                "genome_0_convergence": report.overall_convergence_metric,
                            },
                        )

                    elif epoch_record.plateau_detected:
                        # Plateau in explicit epoch mode (not auto) — fall back to proportional
                        logger.info("Epoch plateau at iter %d — falling back to proportional", iteration)
                        new_params = parameter_adjuster.compute_new_params(
                            report, current_params,
                            tribe_scores=tribe_scores or None,
                            emotion_signals=emotion_signals or None,
                            dag_node_order=dag_node_order or None,
                            iteration=iteration,
                        )

                    yield CalibrationProgressEvent(
                        type="epoch_step",
                        iteration=iteration,
                        data={
                            "epoch": epoch_record.epoch,
                            "loss": epoch_record.loss,
                            "delta_loss": epoch_record.delta_loss,
                            "learning_rate": epoch_record.learning_rate,
                            "plateau_detected": epoch_record.plateau_detected,
                            "consecutive_plateaus": _consecutive_plateaus,
                            "node_sensitivities": epoch_record.node_sensitivities,
                        },
                    )

                elif iteration_mode == "pareto":
                    # NSGA-II multi-objective calibration: balances drop-off MSE,
                    # choice TVD, and time-on-screen MAE simultaneously.
                    # Returns the knee point (minimum Euclidean distance to ideal).
                    new_params, pareto_report = _pareto_calibrator.step(
                        report=report,
                        current_params=current_params,
                        iteration=iteration,
                        dag_node_order=dag_node_order or None,
                    )
                    yield CalibrationProgressEvent(
                        type="params_updated",
                        iteration=iteration,
                        data={
                            "mode": "pareto",
                            "pareto_frontier_size": pareto_report.frontier_size,
                            "best_drop_off_mse": pareto_report.best_drop_off_mse,
                            "best_choice_tvd": pareto_report.best_choice_tvd,
                            "best_time_mae": pareto_report.best_time_mae,
                        },
                    )

                elif iteration_mode == "bayesian":
                    # Gaussian Process Bayesian Optimization: uses EI acquisition
                    # to propose the next offset vector with fewest evaluations.
                    if _bayesian_calibrator is None:
                        _bayesian_calibrator = BayesianCalibrator(node_ids=dag_node_order or list(report.node_deltas.keys()))
                    # Record current observation
                    _bayesian_calibrator.observe(current_params, report.overall_convergence_metric, iteration)
                    # Suggest next
                    new_params = _bayesian_calibrator.suggest_next(current_params)
                    yield CalibrationProgressEvent(
                        type="params_updated",
                        iteration=iteration,
                        data={
                            "mode": "bayesian",
                            "n_observations": len(_bayesian_calibrator._observations),
                            "convergence_trend": _bayesian_calibrator.convergence_trend()[-5:],
                        },
                    )

                else:  # proportional
                    new_params = parameter_adjuster.compute_new_params(
                        report, current_params,
                        tribe_scores=tribe_scores or None,
                        emotion_signals=emotion_signals or None,
                        dag_node_order=dag_node_order or None,
                        iteration=iteration,
                    )

            # Build and save full observation
            num_completions = sum(1 for jr in journey_results if jr.get("completed_flow"))
            sim_completion_pct = (num_completions / len(journey_results) * 100.0) if journey_results else 0.0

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
                params_applied=current_params.model_dump(),
                params_after=new_params.model_dump(),
                mapping_report=mapping_report,
                num_journeys=len(journey_results),
                num_completions=num_completions,
                sim_completion_rate_pct=round(sim_completion_pct, 1),
                calibration_mode=effective_mode,
                batch_consistency=round(batch_consistency, 3) if batch_consistency is not None else None,
                mean_mechanism_overlap=round(mean_overlap, 3) if mean_overlap is not None else None,
                stability=stability,
                coherence=coherence_report.to_dict(),
                behavioral_fidelity=fidelity_report.to_dict(),
                emotion_profiles={
                    nid: p.model_dump() for nid, p in emotion_profiles.items()
                },
                emotion_signals={
                    nid: s.model_dump() for nid, s in emotion_signals.items()
                },
            )
            self._run_store.save_observation(
                observation, journey_results, real_metrics, sim_metrics, report
            )

            # Also append lightweight record to JSONL (backward compat)
            legacy_run = CalibrationRun(
                run_id=run_id,
                flow_id=config.flow_id,
                iteration=iteration,
                pre_delta=report,
                params_applied=current_params,
                converged=converged,
                convergence_metric=report.overall_convergence_metric,
            )
            self._config_store.save_run_result(dag_config_path, legacy_run)

            if converged:
                # Record converged offsets to the prior library for cross-flow transfer.
                # Future calibration runs on similar flows will start with these as warm priors.
                calibration_prior_library.record(
                    dag_flow,
                    config.flow_id,
                    current_params,
                    report.overall_convergence_metric,
                )
                yield CalibrationProgressEvent(
                    type="converged",
                    iteration=iteration,
                    data={
                        "convergence_metric": report.overall_convergence_metric,
                        "threshold_pct": threshold,
                        "final_params": current_params.model_dump(),
                        "run_id": run_id,
                        "recorded_to_prior_library": True,
                    },
                )
                return

            if iteration == max_iter:
                yield CalibrationProgressEvent(
                    type="max_iterations_reached",
                    iteration=iteration,
                    data={
                        "convergence_metric": report.overall_convergence_metric,
                        "threshold_pct": threshold,
                        "final_params": current_params.model_dump(),
                        "run_id": run_id,
                    },
                )
                return

            # Stagnation check: if a node's offset hasn't changed for _STAGNATION_LIMIT
            # consecutive iterations, its real behaviour may have stabilised — or the
            # real data doesn't have enough coverage to push it further.
            stagnated_nodes = []
            old_offsets = current_params.scoring_anchor_offsets
            new_offsets = new_params.scoring_anchor_offsets
            for nid in set(list(old_offsets.keys()) + list(new_offsets.keys())):
                old_t = old_offsets.get(nid, {}).get("trust_offset", 0.0)
                new_t = new_offsets.get(nid, {}).get("trust_offset", 0.0)
                if abs(new_t - old_t) < 0.01:
                    _stagnation_counter[nid] = _stagnation_counter.get(nid, 0) + 1
                else:
                    _stagnation_counter[nid] = 0
                if _stagnation_counter.get(nid, 0) >= _STAGNATION_LIMIT:
                    stagnated_nodes.append(nid)

            if stagnated_nodes:
                logger.warning(
                    "Stagnated offsets at iter %d for nodes %s — "
                    "no improvement in %d consecutive iterations. "
                    "Real data coverage may be insufficient for these nodes.",
                    iteration, stagnated_nodes, _STAGNATION_LIMIT,
                )

            # Save new params for next iteration — stamp content hashes so stale
            # offsets are auto-zeroed if the screen changes before next simulation.
            new_params = self._stamp_content_hashes(new_params, dag_flow)
            config.calibration_params = new_params
            config.last_calibrated_at = datetime.utcnow()
            self._config_store.save(dag_config_path, config)

            yield CalibrationProgressEvent(
                type="params_updated",
                iteration=iteration,
                data={
                    "updated_nodes": list(new_params.scoring_anchor_offsets.keys()),
                    "emotion_hint_nodes": list(new_params.emotion_context_hints.keys()),
                    "completion_rate_target": new_params.completion_rate_target,
                    "persona_mix_hint": new_params.persona_mix_hint,
                    "mode_used": iteration_mode,
                    "run_id": run_id,
                },
            )

    # -------------------------------------------------------------------------
    # Single-shot delta computation (no re-simulation)
    # -------------------------------------------------------------------------

    async def compute_current_delta(
        self,
        dag_config_path: str,
        dag_flow: DAGFlow,
        simulation_orchestrator,
        target_group: str,
        num_personas: int = 20,
        product_domain: str = "fintech",
        country: str = "IN",
    ) -> Optional[DeltaReport]:
        """
        Run one simulation pass and return the current delta report.
        Does NOT update calibration params or save observations.
        """
        config = self._config_store.load(dag_config_path)
        if config is None:
            return None

        events = await self._fetch_all_analytics(config)
        node_bins, _ = self._event_mapper.map_events_to_nodes(
            events, config.event_node_mapping, dag_flow
        )
        session_funnels = self._event_mapper.build_session_funnels(
            events, config.event_node_mapping, dag_flow
        )
        real_metrics = self._real_extractor.extract_node_metrics(session_funnels, node_bins, dag_flow)

        journey_results = await self._run_simulation(
            simulation_orchestrator,
            dag_flow,
            target_group,
            num_personas,
            product_domain,
            country,
            config.calibration_params,
        )

        sim_metrics = self._sim_extractor.extract(journey_results)
        node_deltas = compute_node_deltas(real_metrics, sim_metrics, config.min_sample_size)
        return build_delta_report(node_deltas)

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    async def _fetch_all_analytics(
        self,
        config: CalibrationConfig,
    ) -> List[RawAnalyticsEvent]:
        """Fetch events from all configured analytics sources in parallel."""
        tasks = []
        for source_config in config.analytics_sources:
            connector_cls = _CONNECTOR_MAP.get(source_config.source_type)
            if connector_cls is None:
                logger.warning("Unknown analytics source type: %s", source_config.source_type)
                continue
            connector = connector_cls()
            start, end = date_range_from_config(source_config)
            tasks.append(connector.fetch_events(source_config, start, end))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        event_lists: List[List[RawAnalyticsEvent]] = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error("Analytics source %d failed: %s", i, result)
            else:
                event_lists.append(result)

        return merge_events(event_lists)

    async def _run_simulation(
        self,
        simulation_orchestrator,
        dag_flow: DAGFlow,
        target_group: str,
        num_personas: int,
        product_domain: str,
        country: str,
        calibration_params: CalibrationParams,
    ) -> List[Dict[str, Any]]:
        """Run the simulation and return raw journey_results list."""
        from src.core.langgraph_orchestrator import SimulationOrchestrator

        orch = simulation_orchestrator if simulation_orchestrator else SimulationOrchestrator()

        target = target_group
        if calibration_params.persona_mix_hint:
            target = f"{target_group} {calibration_params.persona_mix_hint}"

        # Use run_state() to get full state including journey_results.
        # orchestrator expects calibration_params as a plain dict (model_dump),
        # not a CalibrationParams object, because _make_step_decision uses dict .get()
        state = await orch.run_state(
            simulation_id=uuid.uuid4().hex,
            flow=dag_flow,
            target_group=target,
            num_personas=num_personas,
            product_domain=product_domain,
            country=country,
            expected_completion_rate_pct=calibration_params.completion_rate_target,
            calibration_params=calibration_params.model_dump(),
        )
        journey_results = state.get("journey_results", [])

        # Apply TRIBE score clamps post-hoc if overrides are set
        if calibration_params.tribe_score_overrides:
            journey_results = self._apply_tribe_clamps(
                journey_results, calibration_params.tribe_score_overrides
            )

        return journey_results

    async def _run_simulation_batched(
        self,
        simulation_orchestrator,
        dag_flow: DAGFlow,
        target_group: str,
        num_personas: int,
        product_domain: str,
        country: str,
        calibration_params: "CalibrationParams",
        n_batches: int = 3,
    ):
        """Run N independent simulation batches and return averaged metrics.

        Each batch uses a different random persona seed (injected via persona_mix_hint
        suffix so the sub-segmentation LLM draws a different slice). Averaging across
        batches gives a stable expected-value estimate rather than a single
        deterministic fixed point.

        Returns:
            (all_journey_results, averaged_sim_metrics, consistency_score)
            consistency_score: 1.0 = perfect agreement across batches,
                               0.0 = high variance (noisy signal, be sceptical of update).
        """
        import statistics as _stats

        all_journeys: List[Dict[str, Any]] = []
        batch_metrics_list = []

        for batch_i in range(n_batches):
            # Vary persona_mix_hint seed suffix so each batch draws different personas
            seeded_params = calibration_params.model_copy(deep=True)
            seed_suffix = f" [batch_seed:{batch_i}]"
            if seeded_params.persona_mix_hint:
                seeded_params.persona_mix_hint = seeded_params.persona_mix_hint + seed_suffix
            else:
                seeded_params.persona_mix_hint = seed_suffix

            batch_results = await self._run_simulation(
                simulation_orchestrator,
                dag_flow,
                target_group,
                num_personas,
                product_domain,
                country,
                seeded_params,
            )
            all_journeys.extend(batch_results)
            batch_metrics_list.append(self._sim_extractor.extract(batch_results))

        # Average drop-off rates across batches; keep all other fields from the
        # full merged extraction (trust/clarity/value scores pooled across all journeys)
        merged_metrics = self._sim_extractor.extract(all_journeys)

        # Consistency score: mean coefficient of variation across calibrated nodes.
        # Low CoV = batches agree → high consistency. High CoV → noisy, apply discount.
        covs = []
        for node_id, m in merged_metrics.items():
            rates = [bm[node_id].drop_off_rate_pct for bm in batch_metrics_list if node_id in bm]
            if len(rates) >= 2:
                mean_r = _stats.mean(rates)
                std_r = _stats.stdev(rates)
                cov = (std_r / mean_r) if mean_r > 1.0 else 0.0
                covs.append(cov)

        # Consistency: 1 - mean_CoV, clamped [0, 1]
        mean_cov = _stats.mean(covs) if covs else 0.0
        consistency = max(0.0, min(1.0, 1.0 - mean_cov))

        if consistency < 0.6:
            logger.warning(
                "Low batch consistency (%.2f) at this iteration — batches disagree on "
                "drop-off rates. Param update will be attenuated. "
                "This may indicate insufficient personas per batch or high LLM temperature.",
                consistency,
            )

        # Variance-bounded stability: express completion rate as μ ± σ (95% CI)
        # Blok's 'inter-run stability with bounded variance' requirement.
        batch_completion_rates = [
            sum(1 for jr in batch_results if jr.get("completed_flow")) / max(len(batch_results), 1) * 100.0
            for batch_results in [
                all_journeys[i * num_personas:(i + 1) * num_personas]
                for i in range(n_batches)
            ]
        ]
        completion_mean = _stats.mean(batch_completion_rates) if batch_completion_rates else 0.0
        completion_std = _stats.stdev(batch_completion_rates) if len(batch_completion_rates) >= 2 else 0.0
        # 95% CI half-width using t-distribution approximation (t ≈ 2.0 for small N)
        ci_95_halfwidth = 2.0 * completion_std / (len(batch_completion_rates) ** 0.5)

        stability = {
            "completion_rate_mean_pct": round(completion_mean, 1),
            "completion_rate_std_pct": round(completion_std, 2),
            "completion_rate_ci95_halfwidth_pct": round(ci_95_halfwidth, 2),
            "ci95_lower": round(max(0.0, completion_mean - ci_95_halfwidth), 1),
            "ci95_upper": round(min(100.0, completion_mean + ci_95_halfwidth), 1),
            "n_batches": n_batches,
        }

        return all_journeys, merged_metrics, consistency, stability

    def _stamp_content_hashes(
        self,
        params: "CalibrationParams",
        dag_flow: "DAGFlow",
    ) -> "CalibrationParams":
        """Stamp content fingerprints (SHA-256) and semantic embeddings for every
        node with an active offset.

        SHA-256 hashes are kept for backwards compatibility and as a fast fallback.
        Semantic embeddings (paraphrase-MiniLM-L6-v2, 384-dim) are stored in
        content_embeddings and used by SemanticContentGuard for soft cosine-similarity
        decay — minor copy changes survive calibration, full rewrites invalidate.
        """
        from src.calibration.semantic_content_guard import embed_node, sha256_node

        hashes: dict = {}
        embeddings: dict = {}

        node_ids_to_stamp = set(params.scoring_anchor_offsets) | set(params.emotion_context_hints)
        for node_id in node_ids_to_stamp:
            node = dag_flow.nodes.get(node_id)
            if node is None:
                continue
            hashes[node_id] = sha256_node(node)
            emb = embed_node(node)
            if emb is not None:
                embeddings[node_id] = emb

        params.content_hashes = hashes
        params.content_embeddings = embeddings
        if embeddings:
            logger.info(
                "_stamp_content_hashes: stored semantic embeddings for %d/%d nodes",
                len(embeddings), len(node_ids_to_stamp),
            )
        return params

    @staticmethod
    def _split_sessions(
        session_funnels: List[Any],
        train_ratio: float = 0.8,
        min_sessions_for_split: int = 10,
    ):
        """Split session funnels into train/holdout sets deterministically.

        Only splits if there are at least `min_sessions_for_split` sessions.
        With fewer sessions the holdout would be too small (1-2 users) to produce
        reliable delta estimates, and stripping 20% of an already tiny dataset
        would destabilise the train metrics more than it helps detect overfitting.
        """
        n = len(session_funnels)
        if n < min_sessions_for_split:
            logger.debug(
                "Holdout split skipped: only %d sessions (minimum %d required). "
                "Using all sessions for training. Collect more real data to enable "
                "overfitting detection.", n, min_sessions_for_split,
            )
            return session_funnels, []
        train_n = max(1, int(n * train_ratio))
        return session_funnels[:train_n], session_funnels[train_n:]

    @staticmethod
    def _bootstrap_holdout_ci(
        holdout_timed: List[Any],
        node_bins: dict,
        dag_flow: "DAGFlow",
        sim_metrics: dict,
        real_extractor: "RealMetricsExtractor",
        min_sample_size: int = 50,
        n_bootstrap: int = 5,
    ) -> dict:
        """
        Run bootstrapped holdout validation to produce confidence intervals.

        The naive single-split holdout (n=18) has CI ±11pp at 95% confidence —
        too wide to be statistically defensible.  Bootstrapping re-samples the
        holdout set with replacement n_bootstrap times, computes holdout_delta
        for each resample, and reports the percentile-based CI.

        Returns a dict with:
          holdout_delta_mean     — mean holdout convergence metric across bootstrap runs
          holdout_delta_ci95_lo  — 2.5th percentile
          holdout_delta_ci95_hi  — 97.5th percentile
          holdout_ci_halfwidth   — (hi - lo) / 2
          n_bootstrap            — number of resamples used
          n_holdout_sessions     — size of the holdout pool being resampled
        """
        import random
        import statistics as _stats

        if not holdout_timed or len(holdout_timed) < 5:
            return {
                "holdout_delta_mean": None,
                "holdout_delta_ci95_lo": None,
                "holdout_delta_ci95_hi": None,
                "holdout_ci_halfwidth": None,
                "n_bootstrap": 0,
                "n_holdout_sessions": len(holdout_timed) if holdout_timed else 0,
            }

        n = len(holdout_timed)
        bootstrap_deltas: List[float] = []

        for seed in range(n_bootstrap):
            rng = random.Random(seed * 7919 + 42)  # deterministic seeds
            resample = [rng.choice(holdout_timed) for _ in range(n)]

            try:
                ho_metrics = real_extractor.extract_node_metrics_timed(
                    resample, node_bins, dag_flow
                )
                from src.calibration.delta_computer import compute_node_deltas, build_delta_report
                ho_deltas = compute_node_deltas(ho_metrics, sim_metrics, min_sample_size)
                ho_report = build_delta_report(ho_deltas)
                bootstrap_deltas.append(ho_report.overall_convergence_metric)
            except Exception as e:
                logger.debug("Bootstrap holdout resample %d failed: %s", seed, e)

        if len(bootstrap_deltas) < 2:
            return {
                "holdout_delta_mean": bootstrap_deltas[0] if bootstrap_deltas else None,
                "holdout_delta_ci95_lo": None,
                "holdout_delta_ci95_hi": None,
                "holdout_ci_halfwidth": None,
                "n_bootstrap": len(bootstrap_deltas),
                "n_holdout_sessions": n,
            }

        sorted_deltas = sorted(bootstrap_deltas)
        lo_idx = max(0, int(0.025 * len(sorted_deltas)))
        hi_idx = min(len(sorted_deltas) - 1, int(0.975 * len(sorted_deltas)))

        lo = sorted_deltas[lo_idx]
        hi = sorted_deltas[hi_idx]
        mean = _stats.mean(bootstrap_deltas)
        halfwidth = (hi - lo) / 2.0

        logger.info(
            "Bootstrap holdout CI (%dx resamples, n=%d sessions): "
            "mean=%.1f%% CI=[%.1f%%, %.1f%%] halfwidth=±%.1f%%",
            n_bootstrap, n, mean, lo, hi, halfwidth,
        )

        return {
            "holdout_delta_mean": round(mean, 2),
            "holdout_delta_ci95_lo": round(lo, 2),
            "holdout_delta_ci95_hi": round(hi, 2),
            "holdout_ci_halfwidth": round(halfwidth, 2),
            "n_bootstrap": n_bootstrap,
            "n_holdout_sessions": n,
        }

    def _apply_tribe_clamps(
        self,
        journey_results: List[Dict[str, Any]],
        tribe_overrides: Dict[str, Dict[str, float]],
    ) -> List[Dict[str, Any]]:
        """Post-hoc clamp LLM-generated scores against TRIBE brain activation bounds."""
        for jr in journey_results:
            for d in jr.get("decisions", []):
                node_id = d.get("node_id", "")
                if node_id not in tribe_overrides:
                    continue
                bounds = tribe_overrides[node_id]
                if "trust_ceiling" in bounds:
                    d["trust_score"] = min(float(d.get("trust_score", 5)), bounds["trust_ceiling"])
                if "trust_floor" in bounds:
                    d["trust_score"] = max(float(d.get("trust_score", 5)), bounds["trust_floor"])
                if "clarity_ceiling" in bounds:
                    d["clarity_score"] = min(float(d.get("clarity_score", 5)), bounds["clarity_ceiling"])
                if "value_ceiling" in bounds:
                    d["value_perception_score"] = min(
                        float(d.get("value_perception_score", 5)), bounds["value_ceiling"]
                    )
        return journey_results


# Module-level singleton
calibration_engine = CalibrationEngine()
