"""
CalibrationPriorLibrary — cross-flow transfer learning for calibration parameters.

Problem: each new flow starts calibration from CalibrationParams() — all zeros.
The first 2 iterations are essentially blind, wasting LLM calls on corrections
the system would have known if it had memory of similar flows.

Insight: if you've previously calibrated a "plan selection" screen for one product
and now calibrate a similar "pricing tier" screen for another, the converged offsets
should be good initial guesses.  The key is matching screens by behavioral content,
not by name.

Solution:
  After each successful calibration, record:
    (semantic_embedding_of_node_text, node_id, flow_id) → converged_offsets

  When starting a new calibration run:
    For each node in the new flow, find the k=3 most similar historical entries
    by cosine similarity of embeddings. Initialize offsets as their weighted mean
    (similarity-weighted), clipped to ±MAX_TRANSFER_OFFSET to avoid large
    over-confident priors.

Storage: calibration_runs/prior_library.json  (one JSON file per repo)
  Each entry: {
    "node_text_hash": "sha256[:16]",   # for exact-match fast path
    "embedding": [float×384],          # for semantic similarity
    "flow_id": "loop_health",
    "node_id": "plan_selection",
    "offsets": {"trust_offset": -1.2, "value_offset": -0.8, "clarity_offset": -0.3},
    "convergence_metric": 3.8,         # only store well-converged entries
    "recorded_at": "2026-04-11T...",
  }

Usage:
    lib = CalibrationPriorLibrary(base_dir)
    # At calibration start: get warm priors
    priors = lib.get_priors(dag_flow, threshold=0.80)
    # → {node_id: {"trust_offset": -1.1, ...}}

    # At calibration end (converged): store for future use
    lib.record(dag_flow, flow_id, converged_params, convergence_metric)
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Only transfer entries with convergence_metric below this threshold
_MAX_CONVERGENCE_TO_STORE = 8.0   # pp — well-converged entries only

# Hard cap on transferred offsets — prevents runaway priors from bad historical data
_MAX_TRANSFER_OFFSET = 1.5

# Cosine similarity threshold for a historical entry to be eligible as a prior
_MIN_SIMILARITY_FOR_PRIOR = 0.72

# Number of nearest historical entries to blend
_K_NEAREST = 3

# Weight decay with rank: position 1 gets weight 1.0, position 2: 0.6, position 3: 0.3
_RANK_WEIGHTS = [1.0, 0.6, 0.3]

_LIBRARY_FILENAME = "prior_library.json"


def _cosine_sim(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


class CalibrationPriorLibrary:
    """
    Persistent cross-flow calibration prior library.

    Thread-safe for concurrent read; single-writer (calibration runs are
    already serialized per flow so no write lock is needed in practice).
    """

    def __init__(self, base_dir: Optional[Path] = None):
        if base_dir is None:
            from src.utils.config import BASE_DIR
            base_dir = BASE_DIR / "calibration_runs"
        self._path = Path(base_dir) / _LIBRARY_FILENAME
        self._entries: List[Dict[str, Any]] = []
        self._loaded = False

    # -------------------------------------------------------------------------
    # Load / save
    # -------------------------------------------------------------------------

    def _ensure_loaded(self):
        if self._loaded:
            return
        self._loaded = True
        if not self._path.exists():
            return
        try:
            with open(self._path, "r") as f:
                data = json.load(f)
            self._entries = data.get("entries", [])
            logger.info(
                "CalibrationPriorLibrary: loaded %d entries from %s",
                len(self._entries), self._path,
            )
        except Exception as e:
            logger.warning("CalibrationPriorLibrary: failed to load %s: %s", self._path, e)

    def _save(self):
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "w") as f:
                json.dump({"entries": self._entries}, f, indent=2)
        except Exception as e:
            logger.warning("CalibrationPriorLibrary: failed to save: %s", e)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def get_priors(
        self,
        dag_flow,
        min_similarity: float = _MIN_SIMILARITY_FOR_PRIOR,
    ) -> Dict[str, Dict[str, float]]:
        """
        For each node in dag_flow, retrieve a warm prior offset from historical
        calibrations of semantically similar screens.

        Returns {node_id: {trust_offset, value_offset, clarity_offset}} for nodes
        that have a reliable historical match.  Nodes with no match above
        min_similarity are omitted (caller should treat them as zero-offset).
        """
        self._ensure_loaded()
        if not self._entries:
            return {}

        from src.calibration.semantic_content_guard import embed_node

        priors: Dict[str, Dict[str, float]] = {}

        for node_id, node in dag_flow.nodes.items():
            emb = embed_node(node)
            if emb is None:
                continue

            # Score all library entries by cosine similarity
            scored = []
            for entry in self._entries:
                stored_emb = entry.get("embedding")
                if not stored_emb:
                    continue
                sim = _cosine_sim(emb, stored_emb)
                if sim >= min_similarity:
                    scored.append((sim, entry))

            if not scored:
                continue

            # Sort by similarity descending, take top K
            scored.sort(key=lambda x: x[0], reverse=True)
            top_k = scored[:_K_NEAREST]

            # Weighted blend of offsets
            total_weight = 0.0
            trust_acc = 0.0
            value_acc = 0.0
            clarity_acc = 0.0

            for rank, (sim, entry) in enumerate(top_k):
                w = _RANK_WEIGHTS[rank] * sim   # rank weight × similarity
                offsets = entry.get("offsets", {})
                trust_acc   += w * offsets.get("trust_offset", 0.0)
                value_acc   += w * offsets.get("value_offset", 0.0)
                clarity_acc += w * offsets.get("clarity_offset", 0.0)
                total_weight += w

            if total_weight > 0:
                def _clip(v: float) -> float:
                    return max(-_MAX_TRANSFER_OFFSET, min(_MAX_TRANSFER_OFFSET, v / total_weight))

                prior_offsets = {
                    "trust_offset":   round(_clip(trust_acc), 2),
                    "value_offset":   round(_clip(value_acc), 2),
                    "clarity_offset": round(_clip(clarity_acc), 2),
                }
                # Only store if any offset is meaningfully non-zero
                if any(abs(v) >= 0.05 for v in prior_offsets.values()):
                    priors[node_id] = prior_offsets
                    logger.debug(
                        "Prior transfer for %s/%s: %s (top match sim=%.3f, source=%s/%s)",
                        dag_flow.nodes.get(node_id, node_id),
                        node_id,
                        prior_offsets,
                        top_k[0][0],
                        top_k[0][1].get("flow_id", "?"),
                        top_k[0][1].get("node_id", "?"),
                    )

        if priors:
            logger.info(
                "CalibrationPriorLibrary: warm priors for %d/%d nodes",
                len(priors), len(dag_flow.nodes),
            )
        return priors

    def record(
        self,
        dag_flow,
        flow_id: str,
        converged_params,
        convergence_metric: float,
    ):
        """
        Record the converged offsets for all nodes in this flow to the library.

        Only stores entries with convergence_metric < _MAX_CONVERGENCE_TO_STORE
        (well-calibrated entries).  Deduplicates by (flow_id, node_id) — newer
        calibration of the same node replaces the old entry.
        """
        self._ensure_loaded()

        if convergence_metric >= _MAX_CONVERGENCE_TO_STORE:
            logger.debug(
                "CalibrationPriorLibrary: skipping record — convergence_metric=%.1f >= threshold=%.1f",
                convergence_metric, _MAX_CONVERGENCE_TO_STORE,
            )
            return

        from src.calibration.semantic_content_guard import embed_node, sha256_node

        added = 0
        for node_id, offsets in converged_params.scoring_anchor_offsets.items():
            node = dag_flow.nodes.get(node_id)
            if node is None:
                continue

            emb = embed_node(node)
            h = sha256_node(node)
            now = datetime.utcnow().isoformat()

            entry = {
                "node_text_hash": h,
                "embedding": emb,
                "flow_id": flow_id,
                "node_id": node_id,
                "offsets": {
                    "trust_offset":   round(offsets.get("trust_offset", 0.0), 3),
                    "value_offset":   round(offsets.get("value_offset", 0.0), 3),
                    "clarity_offset": round(offsets.get("clarity_offset", 0.0), 3),
                },
                "convergence_metric": round(convergence_metric, 2),
                "recorded_at": now,
            }

            # Deduplicate: remove old entry for same (flow_id, node_id)
            self._entries = [
                e for e in self._entries
                if not (e.get("flow_id") == flow_id and e.get("node_id") == node_id)
            ]
            self._entries.append(entry)
            added += 1

        if added > 0:
            self._save()
            logger.info(
                "CalibrationPriorLibrary: recorded %d entries for flow '%s' "
                "(convergence=%.1f%%, library size=%d)",
                added, flow_id, convergence_metric, len(self._entries),
            )

    def stats(self) -> Dict[str, Any]:
        """Return library statistics for logging/monitoring."""
        self._ensure_loaded()
        flows = list({e.get("flow_id", "?") for e in self._entries})
        return {
            "total_entries": len(self._entries),
            "unique_flows": len(flows),
            "flows": flows,
            "library_path": str(self._path),
        }


# Singleton
calibration_prior_library = CalibrationPriorLibrary()
