"""
CalibrationConfigStore — reads and writes calibration_config.json per product flow.

The config file lives alongside dag_config.json so version control naturally
tracks calibration history with flow changes.
"""

import json
import logging
import os
from pathlib import Path
from typing import Optional

from src.calibration.models import CalibrationConfig, CalibrationParams, CalibrationRun
from src.utils.config import BASE_DIR

logger = logging.getLogger(__name__)

MAX_RUNS_KEPT = 20


def _config_path(dag_config_path: str) -> Path:
    dag = Path(dag_config_path)
    if not dag.is_absolute():
        dag = BASE_DIR / dag
    return dag.parent / "calibration_config.json"


def _runs_path(dag_config_path: str) -> Path:
    dag = Path(dag_config_path)
    if not dag.is_absolute():
        dag = BASE_DIR / dag
    return dag.parent / "calibration_runs.jsonl"


class CalibrationConfigStore:

    def load(self, dag_config_path: str) -> Optional[CalibrationConfig]:
        """Return CalibrationConfig if calibration_config.json exists, else None."""
        p = _config_path(dag_config_path)
        if not p.exists():
            return None
        try:
            return CalibrationConfig.model_validate_json(p.read_text())
        except Exception as e:
            logger.warning("Failed to load calibration config from %s: %s", p, e)
            return None

    def save(self, dag_config_path: str, config: CalibrationConfig) -> None:
        """Write CalibrationConfig atomically."""
        p = _config_path(dag_config_path)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(config.model_dump_json(indent=2))
        tmp.replace(p)
        logger.info("Saved calibration config to %s", p)

    def save_run_result(self, dag_config_path: str, run: CalibrationRun) -> None:
        """Append one CalibrationRun to the JSONL log; keeps at most MAX_RUNS_KEPT lines."""
        p = _runs_path(dag_config_path)
        lines: list[str] = []
        if p.exists():
            lines = p.read_text().splitlines()
        lines.append(run.model_dump_json())
        # Trim to MAX_RUNS_KEPT
        if len(lines) > MAX_RUNS_KEPT:
            lines = lines[-MAX_RUNS_KEPT:]
        p.write_text("\n".join(lines) + "\n")

    def get_active_params(self, dag_config_path: str) -> Optional[CalibrationParams]:
        """Shortcut: load config and return calibration_params, or None."""
        config = self.load(dag_config_path)
        if config is None:
            return None
        if config.calibration_params.is_empty():
            return None
        return config.calibration_params

    def initialize(self, dag_config_path: str, flow_id: str) -> CalibrationConfig:
        """Create a blank CalibrationConfig if none exists."""
        existing = self.load(dag_config_path)
        if existing:
            return existing
        config = CalibrationConfig(flow_id=flow_id)
        self.save(dag_config_path, config)
        return config


calibration_config_store = CalibrationConfigStore()
