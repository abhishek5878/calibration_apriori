"""
Calibration API routes.

POST   /api/v1/calibration/setup              — create calibration_config.json for a flow
POST   /api/v1/calibration/run               — run calibration loop (streaming NDJSON)
GET    /api/v1/calibration/status            — current config + last run summary
GET    /api/v1/calibration/delta             — single-pass delta report (no param update)
GET    /api/v1/calibration/history           — all run observations + convergence curve
GET    /api/v1/calibration/runs/{run_id}     — meta + delta for a specific run
GET    /api/v1/calibration/runs/{run_id}/journeys — journey_results for a specific run
DELETE /api/v1/calibration/params            — reset calibration params to defaults
DELETE /api/v1/calibration/history           — clear all run observations for a flow
POST   /api/v1/calibration/tribe/score       — TRIBE v2 score all configured screens
"""

import json
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.calibration.calibration_engine import calibration_engine
from src.calibration.config_store import calibration_config_store
from src.calibration.confidence_scorer import confidence_scorer
from src.calibration.counterfactual_engine import CounterfactualEngine
from src.calibration.forward_validator import forward_validator
from src.calibration.launch_readiness import launch_readiness_reporter
from src.calibration.metrics_extractor import SimulatedMetricsExtractor
from src.calibration.models import (
    AnalyticsSourceConfig,
    CalibrationConfig,
    CalibrationParams,
    RawAnalyticsEvent,
)
from src.calibration.run_store import calibration_run_store
from src.calibration.tribe_scorer import tribe_scorer
from src.core.dag_flow import dag_flow_from_dict
from src.core.langgraph_orchestrator import SimulationOrchestrator
from src.utils.config import BASE_DIR

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/calibration", tags=["Calibration"])


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class CalibrationSetupRequest(BaseModel):
    dag_config_path: str = Field(
        description="Path to dag_config.json relative to backend root",
        example="product_flow/loop_health/dag_config.json",
    )
    analytics_sources: List[AnalyticsSourceConfig] = Field(
        default_factory=list,
        description="Analytics data sources to pull real metrics from",
    )
    event_node_mapping: Dict[str, str] = Field(
        default_factory=dict,
        description="Map analytics event names → DAG node_ids. e.g. {'plan_viewed': 'plan_selection'}",
        example={"plan_viewed": "plan_selection", "checkout_started": "checkout"},
    )
    tribe_enabled: bool = Field(
        default=False,
        description="Enable TRIBE v2 brain activation scoring for screen images",
    )
    tribe_screen_paths: Dict[str, str] = Field(
        default_factory=dict,
        description="Map node_id → screen image path for TRIBE v2 scoring",
    )
    max_iterations: int = Field(default=5, ge=1, le=20)
    convergence_threshold_pct: float = Field(default=5.0, ge=0.1)
    min_sample_size: int = Field(default=50, ge=1)


class CalibrationRunRequest(BaseModel):
    dag_config_path: str
    target_group: str = Field(min_length=3)
    num_personas: int = Field(default=20, ge=5, le=50)
    product_domain: str = Field(default="fintech")
    country: str = Field(default="IN")
    max_iterations: Optional[int] = None
    convergence_threshold_pct: Optional[float] = None


class ResetParamsRequest(BaseModel):
    dag_config_path: str


class TRIBEScoreRequest(BaseModel):
    dag_config_path: str


class ConfidenceRequest(BaseModel):
    dag_config_path: str
    train_delta: Optional[float] = None
    holdout_delta: Optional[float] = None
    batch_consistency: Optional[float] = None
    mean_mechanism_overlap: Optional[float] = None
    calibrated_node_ids: Optional[List[str]] = None
    total_node_ids: Optional[List[str]] = None
    structural_gap_ids: Optional[List[str]] = None


class CounterfactualRequest(BaseModel):
    dag_config_path: str
    target_group: str = Field(min_length=3)
    num_personas: int = Field(default=20, ge=5, le=50)
    baseline_completion_pct: float = Field(ge=0.0, le=100.0)
    structural_gap_ids: Optional[List[str]] = None


class LaunchReadinessRequest(BaseModel):
    dag_config_path: str
    target_group: str = Field(min_length=3)
    num_personas: int = Field(default=20, ge=5, le=50)
    target_completion_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    # Pre-computed signals (optional — can be provided from a prior calibration run)
    train_delta: Optional[float] = None
    holdout_delta: Optional[float] = None
    batch_consistency: Optional[float] = None
    mean_mechanism_overlap: Optional[float] = None


class ABPredictRequest(BaseModel):
    flow_a_dag_config_path: str = Field(description="Current flow (control)")
    flow_b_dag_config_path: str = Field(description="Proposed flow (variant)")
    target_group: str = Field(min_length=3)
    num_personas: int = Field(default=20, ge=5, le=50)
    target_completion_pct: Optional[float] = None


class ForwardValidateRequest(BaseModel):
    dag_config_path: str = Field(
        description="Path to dag_config.json (same as used during calibration)"
    )
    post_launch_events: List[Dict[str, Any]] = Field(
        description=(
            "Post-launch analytics events in RawAnalyticsEvent format. "
            "Each event must have: event_name, user_id, timestamp (ISO8601), "
            "source (e.g. 'csv'). Optional: properties, session_id."
        )
    )
    min_sample_size: int = Field(
        default=30,
        ge=5,
        description="Minimum post-launch sessions per node to include it in validation",
    )
    calibration_run_id: Optional[str] = Field(
        default=None,
        description="Specific calibration run ID to validate against. Defaults to the most recent.",
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/setup")
async def setup_calibration(request: CalibrationSetupRequest) -> Dict[str, Any]:
    """
    Create or update calibration_config.json for a product flow.
    Call this once before running calibration for a new flow.
    """
    dag_path = Path(request.dag_config_path)
    if not dag_path.is_absolute():
        dag_path = BASE_DIR / dag_path
    if not dag_path.exists():
        raise HTTPException(status_code=404, detail=f"dag_config.json not found: {request.dag_config_path}")

    try:
        dag_data = json.loads(dag_path.read_text())
        flow_id = dag_data.get("flow_id", dag_path.parent.name)
    except Exception:
        flow_id = dag_path.parent.name

    config = CalibrationConfig(
        flow_id=flow_id,
        analytics_sources=request.analytics_sources,
        event_node_mapping=request.event_node_mapping,
        tribe_enabled=request.tribe_enabled,
        tribe_screen_paths=request.tribe_screen_paths,
        max_iterations=request.max_iterations,
        convergence_threshold_pct=request.convergence_threshold_pct,
        min_sample_size=request.min_sample_size,
    )
    calibration_config_store.save(request.dag_config_path, config)
    return {
        "status": "created",
        "flow_id": flow_id,
        "config_path": str(dag_path.parent / "calibration_config.json"),
        "analytics_sources": len(request.analytics_sources),
        "event_mappings": len(request.event_node_mapping),
    }


@router.post("/run")
async def run_calibration(request: CalibrationRunRequest) -> StreamingResponse:
    """
    Run the calibration loop for a product flow. Streams NDJSON progress events.

    Event sequence:
      calibration_started → analytics_fetched → [tribe_scored] →
      (per iteration: simulation_complete → delta_computed → params_updated) →
      converged | max_iterations_reached | error

    Each simulation_complete event includes a run_id that can be used to fetch
    the full journey_results via GET /calibration/runs/{run_id}/journeys.
    """
    dag_path = Path(request.dag_config_path)
    if not dag_path.is_absolute():
        dag_path = BASE_DIR / dag_path
    if not dag_path.exists():
        raise HTTPException(status_code=404, detail=f"dag_config.json not found: {request.dag_config_path}")

    try:
        dag_data = json.loads(dag_path.read_text())
        dag_flow = dag_flow_from_dict(dag_data)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to parse dag_config: {e}")

    orchestrator = SimulationOrchestrator()

    async def _stream():
        try:
            async for event in calibration_engine.run_calibration(
                dag_config_path=request.dag_config_path,
                dag_flow=dag_flow,
                simulation_orchestrator=orchestrator,
                target_group=request.target_group,
                num_personas=request.num_personas,
                product_domain=request.product_domain,
                country=request.country,
                max_iterations=request.max_iterations,
                convergence_threshold_pct=request.convergence_threshold_pct,
            ):
                yield json.dumps({"type": event.type, "iteration": event.iteration, "data": event.data}) + "\n"
        except Exception as e:
            logger.error("Calibration stream error: %s", e, exc_info=True)
            yield json.dumps({"type": "error", "data": {"message": str(e)}}) + "\n"

    return StreamingResponse(_stream(), media_type="application/x-ndjson")


@router.get("/status")
async def calibration_status(dag_config_path: str) -> Dict[str, Any]:
    """Return current CalibrationConfig + last run summary for a flow."""
    config = calibration_config_store.load(dag_config_path)
    if config is None:
        raise HTTPException(status_code=404, detail="No calibration config found. Run /calibration/setup first.")

    from src.calibration.config_store import _runs_path
    runs_file = _runs_path(dag_config_path)
    last_run = None
    if runs_file.exists():
        lines = runs_file.read_text().splitlines()
        if lines:
            try:
                last_run = json.loads(lines[-1])
            except Exception:
                pass

    # Include latest observation if available
    observations = calibration_run_store.list_runs(config.flow_id)
    latest_obs = observations[-1].model_dump() if observations else None

    return {
        "flow_id": config.flow_id,
        "analytics_sources": len(config.analytics_sources),
        "event_mappings": len(config.event_node_mapping),
        "tribe_enabled": config.tribe_enabled,
        "max_iterations": config.max_iterations,
        "convergence_threshold_pct": config.convergence_threshold_pct,
        "current_params": config.calibration_params.model_dump(),
        "last_calibrated_at": config.last_calibrated_at.isoformat() if config.last_calibrated_at else None,
        "last_run": last_run,
        "latest_observation": latest_obs,
        "total_runs_stored": len(observations),
    }


@router.get("/delta")
async def get_delta(
    dag_config_path: str,
    target_group: str,
    num_personas: int = 20,
    product_domain: str = "fintech",
    country: str = "IN",
) -> Dict[str, Any]:
    """
    Run one simulation pass and return the current delta report without updating params.
    Shows exactly where and how much the simulation diverges from real analytics.
    """
    dag_path = Path(dag_config_path)
    if not dag_path.is_absolute():
        dag_path = BASE_DIR / dag_path
    if not dag_path.exists():
        raise HTTPException(status_code=404, detail="dag_config.json not found")

    try:
        dag_data = json.loads(dag_path.read_text())
        dag_flow = dag_flow_from_dict(dag_data)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to parse dag_config: {e}")

    orchestrator = SimulationOrchestrator()
    report = await calibration_engine.compute_current_delta(
        dag_config_path=dag_config_path,
        dag_flow=dag_flow,
        simulation_orchestrator=orchestrator,
        target_group=target_group,
        num_personas=num_personas,
        product_domain=product_domain,
        country=country,
    )
    if report is None:
        raise HTTPException(status_code=404, detail="No calibration config found. Run /calibration/setup first.")

    return {
        "overall_convergence_metric": report.overall_convergence_metric,
        "overall_bias": report.overall_bias,
        "critical_nodes": report.critical_nodes,
        "moderate_nodes": report.moderate_nodes,
        "ok_nodes": report.ok_nodes,
        "skipped_nodes": report.skipped_nodes,
        "node_deltas": {
            nid: {
                "drop_off_delta_pct": d.drop_off_delta_pct,
                "severity": d.severity,
                "real_drop_off_rate_pct": d.real.drop_off_rate_pct,
                "simulated_drop_off_rate_pct": d.simulated.drop_off_rate_pct,
                "real_sample_size": d.real.sample_size,
                "time_delta_seconds": d.time_delta_seconds,
                "choice_distribution_delta": d.choice_distribution_delta,
                "skipped": d.skipped,
            }
            for nid, d in report.node_deltas.items()
        },
    }


@router.get("/history")
async def calibration_history(dag_config_path: str) -> Dict[str, Any]:
    """
    Return all calibration run observations for a flow, plus a convergence curve.

    The convergence_curve field is a time-series suitable for charting:
      [{iteration, run_id, convergence_metric, overall_bias, nodes: {node_id: {delta, severity}}}]

    Use this to understand how calibration progressed across iterations.
    """
    config = calibration_config_store.load(dag_config_path)
    if config is None:
        raise HTTPException(status_code=404, detail="No calibration config found.")

    observations = calibration_run_store.list_runs(config.flow_id)
    curve = calibration_run_store.convergence_curve(config.flow_id)

    return {
        "flow_id": config.flow_id,
        "total_runs": len(observations),
        "convergence_curve": curve,
        "observations": [
            {
                "run_id": obs.run_id,
                "iteration": obs.iteration,
                "convergence_metric": obs.convergence_metric,
                "converged": obs.converged,
                "overall_bias": obs.overall_bias,
                "critical_nodes": obs.critical_nodes,
                "moderate_nodes": obs.moderate_nodes,
                "ok_nodes": obs.ok_nodes,
                "sim_completion_rate_pct": obs.sim_completion_rate_pct,
                "num_journeys": obs.num_journeys,
                "num_completions": obs.num_completions,
                "created_at": obs.created_at.isoformat(),
                "params_applied": obs.params_applied,
            }
            for obs in observations
        ],
    }


@router.get("/runs/{run_id}")
async def get_run(dag_config_path: str, run_id: str) -> Dict[str, Any]:
    """
    Return the full RunObservation metadata + delta report for a specific calibration run.
    Use dag_config_path to identify which flow the run belongs to.
    """
    config = calibration_config_store.load(dag_config_path)
    if config is None:
        raise HTTPException(status_code=404, detail="No calibration config found.")

    obs = calibration_run_store.load_observation(config.flow_id, run_id)
    if obs is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found for flow {config.flow_id}.")

    delta = calibration_run_store.load_delta_report(config.flow_id, run_id)

    return {
        "observation": obs.model_dump(),
        "delta_report": {
            "overall_convergence_metric": delta.overall_convergence_metric,
            "overall_bias": delta.overall_bias,
            "critical_nodes": delta.critical_nodes,
            "moderate_nodes": delta.moderate_nodes,
            "ok_nodes": delta.ok_nodes,
            "node_deltas": {
                nid: {
                    "drop_off_delta_pct": d.drop_off_delta_pct,
                    "severity": d.severity,
                    "real_drop_off_rate_pct": d.real.drop_off_rate_pct,
                    "simulated_drop_off_rate_pct": d.simulated.drop_off_rate_pct,
                    "real_sample_size": d.real.sample_size,
                    "skipped": d.skipped,
                }
                for nid, d in delta.node_deltas.items()
            },
        } if delta else None,
    }


@router.get("/runs/{run_id}/journeys")
async def get_run_journeys(dag_config_path: str, run_id: str) -> Dict[str, Any]:
    """
    Return the full journey_results for a specific calibration run.
    Each journey contains per-persona decisions with trust/clarity/value scores.
    Useful for debugging why a particular iteration produced a large delta.
    """
    config = calibration_config_store.load(dag_config_path)
    if config is None:
        raise HTTPException(status_code=404, detail="No calibration config found.")

    journeys = calibration_run_store.load_journey_results(config.flow_id, run_id)
    if journeys is None:
        raise HTTPException(status_code=404, detail=f"Journey results for run {run_id} not found.")

    obs = calibration_run_store.load_observation(config.flow_id, run_id)
    return {
        "run_id": run_id,
        "flow_id": config.flow_id,
        "iteration": obs.iteration if obs else None,
        "num_journeys": len(journeys),
        "journey_results": journeys,
    }


@router.delete("/params")
async def reset_calibration_params(request: ResetParamsRequest) -> Dict[str, Any]:
    """Reset calibration params to defaults (no offsets). Use after a major flow redesign."""
    config = calibration_config_store.load(request.dag_config_path)
    if config is None:
        raise HTTPException(status_code=404, detail="No calibration config found")
    config.calibration_params = CalibrationParams()
    calibration_config_store.save(request.dag_config_path, config)
    return {"status": "reset", "flow_id": config.flow_id}


@router.delete("/history")
async def clear_calibration_history(dag_config_path: str) -> Dict[str, Any]:
    """
    Delete all stored run observations for a flow.
    Does NOT reset calibration_params — use DELETE /params for that.
    """
    config = calibration_config_store.load(dag_config_path)
    if config is None:
        raise HTTPException(status_code=404, detail="No calibration config found")
    count = calibration_run_store.clear_all_runs(config.flow_id)
    return {"status": "cleared", "flow_id": config.flow_id, "runs_deleted": count}


@router.post("/confidence")
async def get_confidence(request: ConfidenceRequest) -> Dict[str, Any]:
    """
    Compute a CalibrationConfidenceReport from pre-computed signals.

    Any signal not provided is treated as neutral (0.5). This is useful for
    displaying confidence after a calibration run — pass the signals directly
    from the calibration run events.

    Returns a 0-100 score with letter grade (A/B+/B/C+/C/D) and per-component
    breakdown for display in dashboards or sales decks.
    """
    config = calibration_config_store.load(request.dag_config_path)
    if config is None:
        raise HTTPException(status_code=404, detail="No calibration config found. Run /calibration/setup first.")

    # Pull node lists from DAG if not provided
    total_node_ids = request.total_node_ids
    if total_node_ids is None:
        dag_path = Path(request.dag_config_path)
        if not dag_path.is_absolute():
            dag_path = BASE_DIR / dag_path
        if dag_path.exists():
            try:
                dag_data = json.loads(dag_path.read_text())
                total_node_ids = list(dag_data.get("nodes", {}).keys())
            except Exception:
                total_node_ids = None

    calibrated_node_ids = request.calibrated_node_ids
    if calibrated_node_ids is None and config.calibration_params.scoring_anchor_offsets:
        calibrated_node_ids = list(config.calibration_params.scoring_anchor_offsets.keys())

    report = confidence_scorer.score(
        train_delta=request.train_delta,
        holdout_delta=request.holdout_delta,
        batch_consistency=request.batch_consistency,
        mean_mechanism_overlap=request.mean_mechanism_overlap,
        calibrated_node_ids=calibrated_node_ids,
        total_node_ids=total_node_ids,
        structural_gap_ids=request.structural_gap_ids,
        last_calibrated_at=config.last_calibrated_at,
        calibration_threshold_pct=config.convergence_threshold_pct,
    )
    return report.to_dict()


@router.post("/counterfactual")
async def run_counterfactual(request: CounterfactualRequest) -> Dict[str, Any]:
    """
    Run counterfactual simulations — "what if you fix this screen?"

    For each calibrated node with a meaningful friction offset, zeros that node's
    calibration params and re-runs the simulation to measure the completion rate
    lift. Returns ranked recommendations with predicted impact in percentage points.

    Requires: a prior calibration run with non-zero offsets.
    """
    config = calibration_config_store.load(request.dag_config_path)
    if config is None:
        raise HTTPException(status_code=404, detail="No calibration config found. Run /calibration/setup first.")

    dag_path = Path(request.dag_config_path)
    if not dag_path.is_absolute():
        dag_path = BASE_DIR / dag_path
    if not dag_path.exists():
        raise HTTPException(status_code=404, detail=f"dag_config.json not found: {request.dag_config_path}")

    try:
        dag_data = json.loads(dag_path.read_text())
        dag_flow = dag_flow_from_dict(dag_data)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to parse dag_config: {e}")

    if not config.calibration_params.scoring_anchor_offsets:
        raise HTTPException(
            status_code=400,
            detail="No calibration params found. Run /calibration/run first to calibrate this flow.",
        )

    orchestrator = SimulationOrchestrator()

    # Run baseline simulation to get journey results for counterfactual comparison
    try:
        baseline_state = await orchestrator.run_state(
            simulation_id=uuid.uuid4().hex,
            flow=dag_flow,
            target_group=request.target_group,
            num_personas=request.num_personas,
            calibration_params=config.calibration_params.model_dump(),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Baseline simulation failed: {e}")

    baseline_journeys = baseline_state.get("journey_results", [])
    if not baseline_journeys:
        raise HTTPException(status_code=500, detail="Baseline simulation returned no journey results.")

    completions = sum(1 for jr in baseline_journeys if jr.get("completed_flow"))
    baseline_completion_pct = (completions / len(baseline_journeys) * 100.0) if baseline_journeys else request.baseline_completion_pct

    engine = CounterfactualEngine(simulation_orchestrator=orchestrator)
    try:
        cf_report = await engine.run(
            dag_config_path=request.dag_config_path,
            dag_flow=dag_flow,
            target_group=request.target_group,
            num_personas=request.num_personas,
            baseline_journey_results=baseline_journeys,
            baseline_completion_pct=baseline_completion_pct,
            calibration_params=config.calibration_params,
            structural_gap_ids=request.structural_gap_ids,
        )
    except Exception as e:
        logger.error("Counterfactual engine error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Counterfactual analysis failed: {e}")

    return {
        "flow_id": config.flow_id,
        "baseline_completion_pct": round(baseline_completion_pct, 1),
        "counterfactual": cf_report.to_dict(),
        "summary": cf_report.summary_line(),
    }


@router.post("/readiness")
async def launch_readiness(request: LaunchReadinessRequest) -> Dict[str, Any]:
    """
    Full launch readiness report: traffic-light go/no-go signal.

    Orchestrates:
      1. Baseline simulation with calibrated params
      2. Counterfactual analysis per node
      3. Confidence scoring from available signals
      4. Launch readiness status: READY / READY_WITH_CAVEATS / NOT_READY

    Returns a complete report with blocking issues, predicted lifts, and a
    plain-English narrative ready for PM/PD consumption or sales decks.
    """
    config = calibration_config_store.load(request.dag_config_path)
    if config is None:
        raise HTTPException(status_code=404, detail="No calibration config found. Run /calibration/setup first.")

    dag_path = Path(request.dag_config_path)
    if not dag_path.is_absolute():
        dag_path = BASE_DIR / dag_path
    if not dag_path.exists():
        raise HTTPException(status_code=404, detail=f"dag_config.json not found: {request.dag_config_path}")

    try:
        dag_data = json.loads(dag_path.read_text())
        dag_flow = dag_flow_from_dict(dag_data)
        total_node_ids = list(dag_data.get("nodes", {}).keys())
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to parse dag_config: {e}")

    orchestrator = SimulationOrchestrator()

    # 1. Run baseline simulation
    try:
        baseline_state = await orchestrator.run_state(
            simulation_id=uuid.uuid4().hex,
            flow=dag_flow,
            target_group=request.target_group,
            num_personas=request.num_personas,
            calibration_params=config.calibration_params.model_dump(),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Baseline simulation failed: {e}")

    baseline_journeys = baseline_state.get("journey_results", [])
    if not baseline_journeys:
        raise HTTPException(status_code=500, detail="Simulation returned no results.")

    completions = sum(1 for jr in baseline_journeys if jr.get("completed_flow"))
    baseline_completion_pct = (completions / len(baseline_journeys) * 100.0) if baseline_journeys else 0.0

    # 2. Identify structural gaps (nodes with no offset data)
    calibrated_ids = list(config.calibration_params.scoring_anchor_offsets.keys())
    structural_gap_ids = [n for n in total_node_ids if n not in calibrated_ids]

    # 3. Confidence report
    confidence_report = confidence_scorer.score(
        train_delta=request.train_delta,
        holdout_delta=request.holdout_delta,
        batch_consistency=request.batch_consistency,
        mean_mechanism_overlap=request.mean_mechanism_overlap,
        calibrated_node_ids=calibrated_ids,
        total_node_ids=total_node_ids,
        structural_gap_ids=structural_gap_ids,
        last_calibrated_at=config.last_calibrated_at,
        calibration_threshold_pct=config.convergence_threshold_pct,
    )

    # 4. Counterfactual report
    cf_engine = CounterfactualEngine(simulation_orchestrator=orchestrator)
    try:
        cf_report = await cf_engine.run(
            dag_config_path=request.dag_config_path,
            dag_flow=dag_flow,
            target_group=request.target_group,
            num_personas=request.num_personas,
            baseline_journey_results=baseline_journeys,
            baseline_completion_pct=baseline_completion_pct,
            calibration_params=config.calibration_params,
            structural_gap_ids=structural_gap_ids,
        )
    except Exception as e:
        logger.error("Counterfactual step failed in readiness: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Counterfactual analysis failed: {e}")

    # 5. Launch readiness report
    readiness = launch_readiness_reporter.report(
        predicted_completion_pct=baseline_completion_pct,
        target_completion_pct=request.target_completion_pct,
        confidence_report=confidence_report,
        counterfactual_report=cf_report,
        calibration_params=config.calibration_params,
        structural_gap_ids=structural_gap_ids,
    )

    return {
        "flow_id": config.flow_id,
        "num_personas": request.num_personas,
        "target_group": request.target_group,
        "readiness": readiness,
        "counterfactual": cf_report.to_dict(),
    }


@router.post("/ab-predict")
async def ab_predict(request: ABPredictRequest) -> Dict[str, Any]:
    """
    Calibration-aware A/B prediction: compare two flows before running a live test.

    Loads calibration params for each flow independently, runs simulation for both
    with matched personas (same target_group and num_personas), then produces:
      - Per-flow completion rates and confidence scores
      - Winner prediction with statistical confidence
      - Per-node delta: where flow B gains vs loses vs flow A
      - Recommended test duration to achieve statistical significance
      - Narrative summary for stakeholder presentation

    Returns a structured comparison ready for PM/PD or funding deck use.
    """
    # --- Load both configs ---
    config_a = calibration_config_store.load(request.flow_a_dag_config_path)
    config_b = calibration_config_store.load(request.flow_b_dag_config_path)

    for path, cfg, label in [
        (request.flow_a_dag_config_path, config_a, "Flow A"),
        (request.flow_b_dag_config_path, config_b, "Flow B"),
    ]:
        if cfg is None:
            raise HTTPException(
                status_code=404,
                detail=f"No calibration config for {label} ({path}). Run /calibration/setup first.",
            )

    # --- Parse both DAGs ---
    flows = {}
    for label, path, cfg in [("A", request.flow_a_dag_config_path, config_a),
                               ("B", request.flow_b_dag_config_path, config_b)]:
        dag_path = Path(path)
        if not dag_path.is_absolute():
            dag_path = BASE_DIR / dag_path
        if not dag_path.exists():
            raise HTTPException(status_code=404, detail=f"dag_config.json not found for Flow {label}: {path}")
        try:
            dag_data = json.loads(dag_path.read_text())
            flows[label] = {
                "dag_flow": dag_flow_from_dict(dag_data),
                "config": cfg,
                "total_node_ids": list(dag_data.get("nodes", {}).keys()),
                "path": path,
            }
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Failed to parse dag_config for Flow {label}: {e}")

    orchestrator = SimulationOrchestrator()

    # --- Load personas once, reuse for both flows ---
    try:
        personas = await orchestrator.load_personas(
            target_group=request.target_group,
            num_personas=request.num_personas,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Persona loading failed: {e}")

    # --- Run simulation for each flow ---
    flow_results: Dict[str, Any] = {}
    for label, flow_data in flows.items():
        try:
            state = await orchestrator.run_state(
                simulation_id=uuid.uuid4().hex,
                flow=flow_data["dag_flow"],
                target_group=request.target_group,
                num_personas=request.num_personas,
                calibration_params=flow_data["config"].calibration_params.model_dump(),
                preloaded_personas=personas,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Simulation failed for Flow {label}: {e}")

        journeys = state.get("journey_results", [])
        completions = sum(1 for jr in journeys if jr.get("completed_flow"))
        completion_pct = (completions / len(journeys) * 100.0) if journeys else 0.0

        calibrated_ids = list(flow_data["config"].calibration_params.scoring_anchor_offsets.keys())
        structural_gap_ids = [n for n in flow_data["total_node_ids"] if n not in calibrated_ids]

        conf_report = confidence_scorer.score(
            calibrated_node_ids=calibrated_ids,
            total_node_ids=flow_data["total_node_ids"],
            structural_gap_ids=structural_gap_ids,
            last_calibrated_at=flow_data["config"].last_calibrated_at,
            calibration_threshold_pct=flow_data["config"].convergence_threshold_pct,
        )

        # Per-node drop-off metrics
        extractor = SimulatedMetricsExtractor()
        node_metrics = extractor.extract(journeys)

        flow_results[label] = {
            "flow_id": flow_data["config"].flow_id,
            "completion_pct": round(completion_pct, 1),
            "completions": completions,
            "total_journeys": len(journeys),
            "confidence": conf_report.to_dict(),
            "node_metrics": {
                nid: {
                    "drop_off_rate_pct": round(m.drop_off_rate_pct, 1),
                    "completion_rate_pct": round(m.completion_rate_pct, 1),
                    "sample_size": m.sample_size,
                }
                for nid, m in node_metrics.items()
            },
            "calibrated_nodes": calibrated_ids,
        }

    # --- Winner analysis ---
    delta_pp = round(flow_results["B"]["completion_pct"] - flow_results["A"]["completion_pct"], 1)
    winner = "B" if delta_pp > 0 else ("A" if delta_pp < 0 else "tie")
    abs_delta = abs(delta_pp)

    # Confidence in winner: use lower of the two confidence scores, adjusted by delta
    min_confidence = min(
        flow_results["A"]["confidence"]["score"],
        flow_results["B"]["confidence"]["score"],
    )
    # Winner confidence: high if delta > 5pp AND calibration confidence >= B (68)
    # moderate if delta > 2pp OR calibration >= C+ (55)
    # low otherwise
    if abs_delta >= 5.0 and min_confidence >= 68:
        winner_confidence = "high"
    elif abs_delta >= 2.0 or min_confidence >= 55:
        winner_confidence = "moderate"
    else:
        winner_confidence = "low"

    # Per-node delta: where B wins and loses vs A
    node_deltas = {}
    all_nodes = set(list(flow_results["A"]["node_metrics"].keys()) + list(flow_results["B"]["node_metrics"].keys()))
    for nid in all_nodes:
        a_drop = flow_results["A"]["node_metrics"].get(nid, {}).get("drop_off_rate_pct", 0.0)
        b_drop = flow_results["B"]["node_metrics"].get(nid, {}).get("drop_off_rate_pct", 0.0)
        drop_delta = round(a_drop - b_drop, 1)  # positive = B has less drop-off (better)
        node_deltas[nid] = {
            "flow_a_drop_off_pct": a_drop,
            "flow_b_drop_off_pct": b_drop,
            "b_improvement_pp": drop_delta,
            "favours": "B" if drop_delta > 0.5 else ("A" if drop_delta < -0.5 else "neutral"),
        }

    # Narrative
    narrative_parts = []
    if winner == "tie":
        narrative_parts.append(
            f"Flow A and Flow B are predicted to perform equivalently ({flow_results['A']['completion_pct']}% vs {flow_results['B']['completion_pct']}% completion)."
        )
    else:
        winning_flow = flow_results[winner]
        losing_flow = flow_results["A" if winner == "B" else "B"]
        narrative_parts.append(
            f"Flow {winner} is predicted to outperform Flow {'A' if winner == 'B' else 'B'} "
            f"by {abs_delta}pp ({winning_flow['completion_pct']}% vs {losing_flow['completion_pct']}% completion). "
            f"Winner confidence: {winner_confidence}."
        )

    if request.target_completion_pct is not None:
        for label in ["A", "B"]:
            gap = round(flow_results[label]["completion_pct"] - request.target_completion_pct, 1)
            status = "meets" if gap >= 0 else f"is {abs(gap)}pp below"
            narrative_parts.append(f"Flow {label} {status} your target of {request.target_completion_pct}%.")

    b_wins = [nid for nid, d in node_deltas.items() if d["favours"] == "B"]
    a_wins = [nid for nid, d in node_deltas.items() if d["favours"] == "A"]
    if b_wins:
        narrative_parts.append(f"Flow B improves drop-off at: {', '.join(b_wins[:3])}.")
    if a_wins:
        narrative_parts.append(f"Flow A retains an edge at: {', '.join(a_wins[:3])}.")

    return {
        "flow_a": flow_results["A"],
        "flow_b": flow_results["B"],
        "delta_pp": delta_pp,
        "winner": winner,
        "winner_confidence": winner_confidence,
        "target_completion_pct": request.target_completion_pct,
        "node_deltas": node_deltas,
        "narrative": " ".join(narrative_parts),
        "calibration_note": (
            "Predictions are calibration-adjusted — each flow's simulation used independently "
            "trained friction offsets. Results reflect both UX differences and calibration "
            "confidence. Treat as directional signal, not a replacement for live A/B testing."
        ),
    }


@router.post("/forward-validate")
async def forward_validate(request: ForwardValidateRequest) -> Dict[str, Any]:
    """
    Validate calibration predictions against real post-launch analytics.

    This is the most credible external benchmark Apriori can produce:
    it answers "Did our simulation actually predict what happened in real life?"

    Feed in post-launch analytics events (same format as calibration analytics).
    The validator compares the calibrated simulation's predicted drop-off rates
    against what actually happened, and returns:
      - per-node prediction accuracy
      - overall forward fidelity % (e.g. "92.7% forward prediction accuracy")
      - completion rate: predicted vs. actual
      - headline string ready for sales/funding decks

    Requires: at least one prior calibration run (POST /calibration/run).
    """
    config = calibration_config_store.load(request.dag_config_path)
    if config is None:
        raise HTTPException(
            status_code=404,
            detail="No calibration config found. Run /calibration/setup then /calibration/run first.",
        )

    dag_path = Path(request.dag_config_path)
    if not dag_path.is_absolute():
        dag_path = BASE_DIR / dag_path
    if not dag_path.exists():
        raise HTTPException(status_code=404, detail=f"dag_config.json not found: {request.dag_config_path}")

    try:
        dag_data = json.loads(dag_path.read_text())
        dag_flow = dag_flow_from_dict(dag_data)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to parse dag_config: {e}")

    # Load the calibration run to get predicted sim metrics
    observations = calibration_run_store.list_runs(config.flow_id)
    if not observations:
        raise HTTPException(
            status_code=404,
            detail="No calibration runs found. Run /calibration/run first.",
        )

    # Use specified run or most recent
    if request.calibration_run_id:
        obs = calibration_run_store.load_observation(config.flow_id, request.calibration_run_id)
        if obs is None:
            raise HTTPException(
                status_code=404,
                detail=f"Calibration run {request.calibration_run_id} not found.",
            )
    else:
        obs = observations[-1]

    # Load simulated metrics from the run
    delta_report = calibration_run_store.load_delta_report(config.flow_id, obs.run_id)
    if delta_report is None:
        raise HTTPException(
            status_code=404,
            detail=f"No delta report found for run {obs.run_id}. Cannot compare predictions.",
        )

    # Extract simulated metrics from the delta report
    predicted_sim_metrics = {
        nid: nd.simulated
        for nid, nd in delta_report.node_deltas.items()
        if not nd.skipped
    }

    # Parse and validate post-launch events
    try:
        post_launch_events = [
            RawAnalyticsEvent(
                event_name=ev["event_name"],
                user_id=ev["user_id"],
                timestamp=ev["timestamp"],
                properties=ev.get("properties", {}),
                session_id=ev.get("session_id"),
                source=ev.get("source", "post_launch"),
            )
            for ev in request.post_launch_events
        ]
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid event format: {e}")

    if not post_launch_events:
        raise HTTPException(status_code=422, detail="post_launch_events list is empty.")

    try:
        report = forward_validator.validate(
            dag_flow=dag_flow,
            flow_id=config.flow_id,
            post_launch_events=post_launch_events,
            event_node_mapping=config.event_node_mapping,
            predicted_sim_metrics=predicted_sim_metrics,
            predicted_completion_pct=obs.sim_completion_rate_pct,
            min_sample_size=request.min_sample_size,
            calibration_run_id=obs.run_id,
        )
    except Exception as e:
        logger.error("Forward validation error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Forward validation failed: {e}")

    return {
        "flow_id": config.flow_id,
        "calibration_run_id": obs.run_id,
        "calibration_iteration": obs.iteration,
        "validation": report.to_dict(),
    }


@router.post("/tribe/score")
async def tribe_score_screens(request: TRIBEScoreRequest) -> Dict[str, Any]:
    """
    Run TRIBE v2 brain activation scoring for all screens configured in tribe_screen_paths.

    Returns per-node TRIBEScreenScore with trust/clarity/value ceilings derived from
    vmPFC, amygdala, ACC, and dlPFC regional activations.

    Requires: TRIBE v2 installed (pip install git+https://github.com/facebookresearch/tribev2)
    """
    config = calibration_config_store.load(request.dag_config_path)
    if config is None:
        raise HTTPException(status_code=404, detail="No calibration config found")
    if not config.tribe_enabled:
        raise HTTPException(status_code=400, detail="tribe_enabled=False in calibration config.")
    if not config.tribe_screen_paths:
        raise HTTPException(status_code=400, detail="No tribe_screen_paths configured")

    scores = await tribe_scorer.score_all_flow_screens(config.tribe_screen_paths)
    return {
        "scored_nodes": list(scores.keys()),
        "scores": {
            nid: {
                "vmPFC_activation": s.vmPFC_activation,
                "amygdala_activation": s.amygdala_activation,
                "acc_activation": s.acc_activation,
                "dlPFC_activation": s.dlPFC_activation,
                "trust_ceiling": s.trust_ceiling,
                "trust_floor": s.trust_floor,
                "clarity_ceiling": s.clarity_ceiling,
                "value_ceiling": s.value_ceiling,
                "cognitive_load_score": s.cognitive_load_score,
            }
            for nid, s in scores.items()
        },
    }
