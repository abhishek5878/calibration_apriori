"""
CalibrationRunStore — persists full simulation observations per calibration iteration.

Directory layout (all under BASE_DIR):
  calibration_runs/
    {flow_slug}/
      {run_id}/
        meta.json            — RunObservation (lightweight metadata + per-node summary)
        journey_results.json — full LLM journey results from that iteration's simulation
        real_metrics.json    — RealNodeMetrics dict
        sim_metrics.json     — SimulatedNodeMetrics dict
        delta_report.json    — DeltaReport (real vs simulated comparison)

This lets us:
  - Replay any iteration's journeys for debugging
  - Plot convergence curves across iterations per node
  - Audit exactly what params were active when each simulation ran
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.calibration.models import (
    DeltaReport,
    RealNodeMetrics,
    RunObservation,
    SimulatedNodeMetrics,
)
from src.utils.config import BASE_DIR

logger = logging.getLogger(__name__)

_RUNS_ROOT = BASE_DIR / "calibration_runs"


def _flow_slug(flow_id: str) -> str:
    """Convert a flow_id to a filesystem-safe slug."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", flow_id)


def _run_dir(flow_id: str, run_id: str) -> Path:
    return _RUNS_ROOT / _flow_slug(flow_id) / run_id


class CalibrationRunStore:

    def save_observation(
        self,
        observation: RunObservation,
        journey_results: List[Dict[str, Any]],
        real_metrics: Dict[str, RealNodeMetrics],
        sim_metrics: Dict[str, SimulatedNodeMetrics],
        delta_report: DeltaReport,
    ) -> Path:
        """
        Persist one calibration iteration's full data to disk.
        Returns the run directory path.
        """
        run_dir = _run_dir(observation.flow_id, observation.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        # meta.json — always small, human-readable
        (run_dir / "meta.json").write_text(
            observation.model_dump_json(indent=2)
        )

        # journey_results.json — can be large (one entry per persona)
        (run_dir / "journey_results.json").write_text(
            json.dumps(journey_results, indent=2, default=str)
        )

        # real_metrics.json
        (run_dir / "real_metrics.json").write_text(
            json.dumps(
                {k: v.model_dump() for k, v in real_metrics.items()},
                indent=2,
                default=str,
            )
        )

        # sim_metrics.json
        (run_dir / "sim_metrics.json").write_text(
            json.dumps(
                {k: v.model_dump() for k, v in sim_metrics.items()},
                indent=2,
                default=str,
            )
        )

        # delta_report.json
        (run_dir / "delta_report.json").write_text(
            delta_report.model_dump_json(indent=2)
        )

        logger.info("Saved calibration observation %s → %s", observation.run_id, run_dir)
        return run_dir

    def list_runs(self, flow_id: str) -> List[RunObservation]:
        """
        Return all RunObservation records for a flow, ordered by iteration.
        Missing or corrupt meta files are skipped with a warning.
        """
        flow_dir = _RUNS_ROOT / _flow_slug(flow_id)
        if not flow_dir.exists():
            return []

        observations: List[RunObservation] = []
        for run_dir in sorted(flow_dir.iterdir()):
            meta_file = run_dir / "meta.json"
            if not meta_file.exists():
                continue
            try:
                obs = RunObservation.model_validate_json(meta_file.read_text())
                observations.append(obs)
            except Exception as e:
                logger.warning("Skipping corrupt run meta at %s: %s", meta_file, e)

        return sorted(observations, key=lambda o: o.iteration)

    def load_observation(self, flow_id: str, run_id: str) -> Optional[RunObservation]:
        """Load RunObservation meta for a specific run."""
        meta_file = _run_dir(flow_id, run_id) / "meta.json"
        if not meta_file.exists():
            return None
        try:
            return RunObservation.model_validate_json(meta_file.read_text())
        except Exception as e:
            logger.warning("Failed to load run meta %s: %s", run_id, e)
            return None

    def load_journey_results(
        self, flow_id: str, run_id: str
    ) -> Optional[List[Dict[str, Any]]]:
        """Load the full journey_results list for a specific run."""
        jf = _run_dir(flow_id, run_id) / "journey_results.json"
        if not jf.exists():
            return None
        try:
            return json.loads(jf.read_text())
        except Exception as e:
            logger.warning("Failed to load journey_results for run %s: %s", run_id, e)
            return None

    def load_delta_report(self, flow_id: str, run_id: str) -> Optional[DeltaReport]:
        """Load the DeltaReport for a specific run."""
        df = _run_dir(flow_id, run_id) / "delta_report.json"
        if not df.exists():
            return None
        try:
            return DeltaReport.model_validate_json(df.read_text())
        except Exception as e:
            logger.warning("Failed to load delta_report for run %s: %s", run_id, e)
            return None

    def convergence_curve(self, flow_id: str) -> List[Dict[str, Any]]:
        """
        Return a time-series of convergence metrics across all iterations for a flow.

        Format:
          [
            {
              "iteration": 1,
              "run_id": "abc12345",
              "convergence_metric": 24.4,
              "overall_bias": "mixed",
              "created_at": "2026-04-02T10:00:00",
              "nodes": {
                "welcome": {"drop_off_delta_pct": -10.0, "severity": "moderate"},
                "features": {"drop_off_delta_pct": 22.2, "severity": "critical"},
                ...
              }
            },
            ...
          ]
        """
        curve = []
        for obs in self.list_runs(flow_id):
            delta = self.load_delta_report(flow_id, obs.run_id)
            node_summary: Dict[str, Any] = {}
            if delta:
                for nid, nd in delta.node_deltas.items():
                    node_summary[nid] = {
                        "drop_off_delta_pct": nd.drop_off_delta_pct,
                        "severity": nd.severity,
                        "skipped": nd.skipped,
                    }
            curve.append({
                "iteration": obs.iteration,
                "run_id": obs.run_id,
                "convergence_metric": obs.convergence_metric,
                "overall_bias": obs.overall_bias,
                "converged": obs.converged,
                "sim_completion_rate_pct": obs.sim_completion_rate_pct,
                "num_journeys": obs.num_journeys,
                "created_at": obs.created_at.isoformat(),
                "nodes": node_summary,
            })
        return curve

    def delete_run(self, flow_id: str, run_id: str) -> bool:
        """Delete a specific run directory. Returns True if deleted."""
        import shutil
        run_dir = _run_dir(flow_id, run_id)
        if not run_dir.exists():
            return False
        shutil.rmtree(run_dir)
        logger.info("Deleted calibration run %s/%s", flow_id, run_id)
        return True

    def clear_all_runs(self, flow_id: str) -> int:
        """Delete all runs for a flow. Returns count deleted."""
        import shutil
        flow_dir = _RUNS_ROOT / _flow_slug(flow_id)
        if not flow_dir.exists():
            return 0
        count = sum(1 for p in flow_dir.iterdir() if p.is_dir())
        shutil.rmtree(flow_dir)
        logger.info("Cleared %d calibration runs for flow %s", count, flow_id)
        return count


# Module-level singleton
calibration_run_store = CalibrationRunStore()
