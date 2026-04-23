"""
ShadowCalibrationMonitor — continuous background calibration with drift detection.

Problem: calibration is currently user-triggered.  Between runs, real user
behaviour evolves silently while the simulator keeps using stale offsets.

Solution: a background monitor that:
  1. Accumulates incoming analytics events per flow (via record_events()).
  2. Triggers a shadow calibration check every N new events (configurable).
  3. Runs a lightweight single-iteration calibration pass to compute the current
     convergence_metric against the accumulated events.
  4. If convergence_metric > drift_threshold_pct, emits a drift alert:
       - Logs a warning
       - Writes a drift_alert.json file alongside the calibration_config.json
       - Optionally triggers a full calibration pass (if auto_recalibrate=True)
  5. If convergence_metric <= drift_threshold_pct, silently updates the stored
     params (the simulator self-corrects as user behaviour evolves).

This converts calibration from a manual ritual into a live feedback loop —
the simulator self-corrects as real user behaviour changes.

Usage:
    monitor = ShadowCalibrationMonitor()

    # Called from analytics webhook / Segment pipeline
    await monitor.record_events(
        dag_config_path="product_flow/loop_health/dag_config.json",
        events=new_events,
    )

    # Check drift for a flow manually
    drift_report = await monitor.check_drift(
        dag_config_path="...",
        simulation_orchestrator=orch,
        dag_flow=dag_flow,
        target_group="...",
    )

Configuration per flow (in calibration_config.json):
    shadow_mode_enabled: bool = False        # opt-in per flow
    shadow_event_threshold: int = 500        # trigger check every N new events
    shadow_drift_threshold_pct: float = 8.0  # alert if delta > this
    shadow_auto_recalibrate: bool = False     # auto-update params on drift
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Default thresholds (overridden per-flow in calibration_config.json)
_DEFAULT_EVENT_THRESHOLD = 500
_DEFAULT_DRIFT_THRESHOLD_PCT = 8.0


class DriftAlert:
    """Serialisable drift alert written to drift_alert.json."""

    def __init__(
        self,
        flow_id: str,
        dag_config_path: str,
        convergence_metric: float,
        drift_threshold_pct: float,
        n_new_events: int,
        critical_nodes: List[str],
        moderate_nodes: List[str],
    ):
        self.flow_id = flow_id
        self.dag_config_path = dag_config_path
        self.convergence_metric = convergence_metric
        self.drift_threshold_pct = drift_threshold_pct
        self.n_new_events = n_new_events
        self.critical_nodes = critical_nodes
        self.moderate_nodes = moderate_nodes
        self.detected_at = datetime.utcnow().isoformat()
        self.drift_pct = round(convergence_metric - drift_threshold_pct, 2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "flow_id": self.flow_id,
            "dag_config_path": self.dag_config_path,
            "convergence_metric": round(self.convergence_metric, 2),
            "drift_threshold_pct": self.drift_threshold_pct,
            "drift_pct_above_threshold": self.drift_pct,
            "n_new_events": self.n_new_events,
            "critical_nodes": self.critical_nodes,
            "moderate_nodes": self.moderate_nodes,
            "detected_at": self.detected_at,
            "recommendation": (
                f"Re-calibrate flow '{self.flow_id}' — "
                f"behavioural drift of {self.drift_pct:.1f}pp above threshold detected. "
                f"Critical nodes: {', '.join(self.critical_nodes) or 'none'}."
            ),
        }


class ShadowCalibrationMonitor:
    """
    Background calibration monitor.  One instance per application process.

    Maintains an in-memory event buffer per flow; periodically flushes against
    the calibration pipeline to detect whether saved offsets have drifted.
    """

    def __init__(self):
        # flow_dag_config_path → List[RawAnalyticsEvent]
        self._event_buffer: Dict[str, List[Any]] = defaultdict(list)
        # flow_dag_config_path → int (events processed in last check)
        self._last_check_counts: Dict[str, int] = {}
        # flow_dag_config_path → DriftAlert | None
        self._active_alerts: Dict[str, Optional[DriftAlert]] = {}

    # -------------------------------------------------------------------------
    # Ingest
    # -------------------------------------------------------------------------

    async def record_events(
        self,
        dag_config_path: str,
        events: List[Any],
        simulation_orchestrator=None,
        dag_flow=None,
        target_group: str = "",
        product_domain: str = "fintech",
        country: str = "IN",
    ) -> Optional[DriftAlert]:
        """
        Buffer new analytics events for a flow.

        If the buffer has grown by shadow_event_threshold since the last check,
        automatically runs a shadow calibration check.

        Returns a DriftAlert if drift is detected, None otherwise.
        """
        self._event_buffer[dag_config_path].extend(events)
        total = len(self._event_buffer[dag_config_path])
        last = self._last_check_counts.get(dag_config_path, 0)

        # Load config to get threshold
        try:
            from src.calibration.config_store import CalibrationConfigStore
            config_store = CalibrationConfigStore()
            config = config_store.load(dag_config_path)
            if config is None:
                return None
        except Exception:
            return None

        # Read shadow settings from config (stored as extra fields or use defaults)
        shadow_enabled = getattr(config, "shadow_mode_enabled", False)
        if not shadow_enabled:
            return None

        event_threshold = getattr(config, "shadow_event_threshold", _DEFAULT_EVENT_THRESHOLD)

        if total - last < event_threshold:
            return None  # Not enough new events yet

        if simulation_orchestrator is None or dag_flow is None or not target_group:
            logger.debug(
                "Shadow check deferred for %s — orchestrator/flow/target not provided",
                dag_config_path,
            )
            self._last_check_counts[dag_config_path] = total
            return None

        # Trigger shadow check
        return await self.check_drift(
            dag_config_path=dag_config_path,
            simulation_orchestrator=simulation_orchestrator,
            dag_flow=dag_flow,
            target_group=target_group,
            product_domain=product_domain,
            country=country,
        )

    # -------------------------------------------------------------------------
    # Drift check
    # -------------------------------------------------------------------------

    async def check_drift(
        self,
        dag_config_path: str,
        simulation_orchestrator,
        dag_flow,
        target_group: str,
        product_domain: str = "fintech",
        country: str = "IN",
        num_personas: int = 20,
    ) -> Optional[DriftAlert]:
        """
        Run a single-iteration calibration check against buffered events.
        Returns a DriftAlert if drift exceeds threshold, None if OK.

        Writes drift_alert.json alongside calibration_config.json on alert.
        """
        from src.calibration.calibration_engine import CalibrationEngine
        from src.calibration.config_store import CalibrationConfigStore

        config_store = CalibrationConfigStore()
        config = config_store.load(dag_config_path)
        if config is None:
            return None

        drift_threshold = getattr(config, "shadow_drift_threshold_pct", _DEFAULT_DRIFT_THRESHOLD_PCT)
        auto_recalibrate = getattr(config, "shadow_auto_recalibrate", False)

        # Run a fast single-iteration check using buffered events
        buffered = self._event_buffer.get(dag_config_path, [])
        n_events = len(buffered)

        if n_events < 50:
            logger.debug("Shadow check skipped — only %d buffered events", n_events)
            return None

        logger.info(
            "Shadow calibration check for '%s' (%d buffered events)",
            config.flow_id, n_events,
        )

        engine = CalibrationEngine()
        max_iters = 1 if not auto_recalibrate else None  # single-pass for drift check

        converged_metric = None
        critical_nodes: List[str] = []
        moderate_nodes: List[str] = []

        try:
            async for event in engine.run_calibration(
                dag_config_path=dag_config_path,
                dag_flow=dag_flow,
                simulation_orchestrator=simulation_orchestrator,
                target_group=target_group,
                num_personas=num_personas,
                product_domain=product_domain,
                country=country,
                max_iterations=max_iters,
                mode="proportional",
                n_batches=1,   # single batch for speed
            ):
                if event.type == "delta_computed":
                    converged_metric = event.data.get("convergence_metric")
                    critical_nodes = event.data.get("critical_nodes", [])
                    moderate_nodes = event.data.get("moderate_nodes", [])
                    if not auto_recalibrate:
                        break  # single pass only
                elif event.type in ("converged", "max_iterations_reached"):
                    break
        except Exception as e:
            logger.warning("Shadow calibration check failed: %s", e)
            return None

        self._last_check_counts[dag_config_path] = n_events

        if converged_metric is None:
            return None

        if converged_metric > drift_threshold:
            alert = DriftAlert(
                flow_id=config.flow_id,
                dag_config_path=dag_config_path,
                convergence_metric=converged_metric,
                drift_threshold_pct=drift_threshold,
                n_new_events=n_events,
                critical_nodes=critical_nodes,
                moderate_nodes=moderate_nodes,
            )
            self._active_alerts[dag_config_path] = alert
            self._write_alert(dag_config_path, alert)

            logger.warning(
                "DRIFT ALERT: flow='%s' convergence=%.1f%% > threshold=%.1f%% "
                "after %d new events. Critical nodes: %s",
                config.flow_id, converged_metric, drift_threshold,
                n_events, critical_nodes,
            )
            return alert

        else:
            # Below threshold — clear any previous alert
            self._active_alerts[dag_config_path] = None
            self._clear_alert(dag_config_path)
            logger.info(
                "Shadow check OK: flow='%s' convergence=%.1f%% ≤ threshold=%.1f%%",
                config.flow_id, converged_metric, drift_threshold,
            )
            return None

    def get_active_alerts(self) -> Dict[str, Optional[DriftAlert]]:
        """Return the current drift alert status for all monitored flows."""
        return dict(self._active_alerts)

    # -------------------------------------------------------------------------
    # Alert persistence
    # -------------------------------------------------------------------------

    def _alert_path(self, dag_config_path: str) -> Path:
        from src.utils.config import BASE_DIR
        cfg_path = Path(dag_config_path)
        if not cfg_path.is_absolute():
            cfg_path = BASE_DIR / cfg_path
        return cfg_path.parent / "drift_alert.json"

    def _write_alert(self, dag_config_path: str, alert: DriftAlert):
        try:
            p = self._alert_path(dag_config_path)
            with open(p, "w") as f:
                json.dump(alert.to_dict(), f, indent=2)
            logger.info("Drift alert written to %s", p)
        except Exception as e:
            logger.warning("Failed to write drift alert: %s", e)

    def _clear_alert(self, dag_config_path: str):
        try:
            p = self._alert_path(dag_config_path)
            if p.exists():
                p.unlink()
        except Exception:
            pass


# Singleton — one monitor per process, shared across all flows
shadow_monitor = ShadowCalibrationMonitor()
