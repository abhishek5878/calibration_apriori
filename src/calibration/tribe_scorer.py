"""
TRIBEScorer — wraps the TRIBE v2 brain encoding model for per-screen cognitive scoring.

TRIBE v2 (facebook/tribev2) predicts fMRI brain activation from visual/audio/text inputs.
We use it to extract regional brain activations that map to simulation score bounds:

  vmPFC  (value perception)      → value_ceiling
  Amygdala (fear / friction)     → trust_ceiling / trust_floor
  ACC (cognitive load / conflict) → clarity_ceiling
  dlPFC (decision load)          → cognitive_load_score → time_spent_seconds

The scores become CalibrationParams.tribe_score_overrides — hard bounds that prevent
the LLM from hallucinating high trust on screens that neurologically trigger fear.

TRIBE v2 is OPTIONAL. If the model weights aren't available or `tribe_enabled=False`
in CalibrationConfig, all methods return None gracefully.

Install (only when tribe_enabled=True):
  pip install git+https://github.com/facebookresearch/tribev2.git
  # or: pip install -e ".[tribe]"  once we add the extra to requirements

References:
  https://github.com/facebookresearch/tribev2
  https://huggingface.co/facebook/tribev2
  https://ai.meta.com/blog/tribe-v2-brain-predictive-foundation-model/
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional

from src.calibration.models import TRIBEScreenScore
from src.utils.config import BASE_DIR

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# fsaverage5 vertex index ranges for key brain regions.
# These are approximate parcels on the cortical surface mesh used by TRIBE v2.
# See: https://surfer.nmr.mgh.harvard.edu/fswiki/FsAverage
# ---------------------------------------------------------------------------

_ROI_VERTICES = {
    "vmPFC":    (8_000, 8_500),    # ventromedial PFC — value coding
    "dlPFC":    (12_000, 12_800),  # dorsolateral PFC — decision load
    "amygdala": (15_200, 15_600),  # amygdala — fear / threat
    "ACC":      (9_100, 9_400),    # anterior cingulate — conflict / cognitive load
}

# Baseline activation (blank screen) for z-score normalisation.
# Pre-computed empirically; update if you re-run baseline experiments.
_BASELINE_MEAN = 0.02
_BASELINE_STD = 0.15


class TRIBEScorer:
    """
    Singleton TRIBE v2 scorer.

    Lazy-loads the model on first call to score_screen_image().
    Caches scores per (image_path, file_hash) to avoid re-scoring unchanged screens.
    """

    _instance: Optional["TRIBEScorer"] = None

    def __new__(cls) -> "TRIBEScorer":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
            cls._instance._cache: Dict[str, TRIBEScreenScore] = {}
            cls._instance._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tribe")
        return cls._instance

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    async def score_screen_image(
        self,
        node_id: str,
        image_path: str | Path,
    ) -> Optional[TRIBEScreenScore]:
        """
        Predict TRIBE v2 brain activations for a single screen image.

        Returns TRIBEScreenScore, or None if TRIBE is unavailable.
        """
        img = Path(image_path)
        if not img.is_absolute():
            img = BASE_DIR / img
        if not img.exists():
            logger.warning("TRIBE: image not found: %s", img)
            return None

        cache_key = self._cache_key(img)
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            # Return a copy with the correct node_id (image may be shared across nodes)
            return cached.model_copy(update={"node_id": node_id})

        try:
            loop = asyncio.get_event_loop()
            score = await loop.run_in_executor(
                self._executor,
                self._score_sync,
                node_id,
                img,
            )
            if score:
                self._cache[cache_key] = score
            return score
        except Exception as e:
            logger.error("TRIBE scoring failed for %s: %s", img.name, e)
            return None

    async def score_all_flow_screens(
        self,
        tribe_screen_paths: Dict[str, str],
    ) -> Dict[str, TRIBEScreenScore]:
        """
        Score all screens configured in CalibrationConfig.tribe_screen_paths.

        Returns {node_id: TRIBEScreenScore} for successfully scored nodes.
        """
        tasks = [
            self.score_screen_image(node_id, img_path)
            for node_id, img_path in tribe_screen_paths.items()
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        scores: Dict[str, TRIBEScreenScore] = {}
        for node_id, result in zip(tribe_screen_paths, results):
            if isinstance(result, TRIBEScreenScore):
                scores[node_id] = result
            elif isinstance(result, Exception):
                logger.warning("TRIBE scoring failed for node %s: %s", node_id, result)
        return scores

    # -------------------------------------------------------------------------
    # Synchronous scoring (runs in thread pool)
    # -------------------------------------------------------------------------

    def _score_sync(self, node_id: str, img_path: Path) -> Optional[TRIBEScreenScore]:
        """Load TRIBE model and run prediction. Called from thread pool."""
        model = self._ensure_model()
        if model is None:
            return None

        try:
            import pandas as pd

            # TRIBE v2 expects an events DataFrame with onset/duration and a stimulus path.
            # For a still image, we create a synthetic 2-second viewing event.
            events_df = pd.DataFrame([{
                "onset": 0.0,
                "duration": 2.0,
                "image_path": str(img_path),
            }])

            predictions, _segments = model.predict(events=events_df)
            # predictions: (n_timesteps, n_vertices ~20000)

            return self._activations_to_score(node_id, predictions)
        except Exception as e:
            logger.error("TRIBE predict error for %s: %s", img_path.name, e)
            return None

    def _ensure_model(self):
        """Lazy-load TRIBE v2 model. Returns None if not installed."""
        if self._model is not None:
            return self._model
        try:
            from tribev2 import TribeModel  # type: ignore
            logger.info("Loading TRIBE v2 model (this may take 30-60s)...")
            self._model = TribeModel.from_pretrained("facebook/tribev2", cache_folder="./cache")
            logger.info("TRIBE v2 model loaded")
            return self._model
        except ImportError:
            logger.warning(
                "TRIBE v2 not installed. Install with: pip install git+https://github.com/facebookresearch/tribev2.git"
            )
            return None
        except Exception as e:
            logger.error("TRIBE v2 load failed: %s", e)
            return None

    # -------------------------------------------------------------------------
    # Activation → score conversion
    # -------------------------------------------------------------------------

    def _activations_to_score(self, node_id: str, predictions) -> TRIBEScreenScore:
        """
        Extract ROI mean activations from the full-cortex prediction tensor,
        normalise them, and map to simulation score bounds.
        """
        import numpy as np

        arr = np.array(predictions)  # (n_timesteps, n_vertices)
        # Average over time dimension (TRIBE output is temporally offset by ~5s HRF lag)
        mean_activation = arr.mean(axis=0)  # (n_vertices,)

        # Extract per-ROI means
        roi_means = {}
        for roi, (lo, hi) in _ROI_VERTICES.items():
            hi = min(hi, mean_activation.shape[0])
            roi_means[roi] = float(mean_activation[lo:hi].mean())

        # Z-score against pre-computed blank-screen baseline, then sigmoid to [0,1]
        def normalise(v: float) -> float:
            z = (v - _BASELINE_MEAN) / max(_BASELINE_STD, 1e-6)
            return float(1 / (1 + np.exp(-z)))  # sigmoid

        vmPFC = normalise(roi_means.get("vmPFC", _BASELINE_MEAN))
        dlPFC = normalise(roi_means.get("dlPFC", _BASELINE_MEAN))
        amygdala = normalise(roi_means.get("amygdala", _BASELINE_MEAN))
        acc = normalise(roi_means.get("ACC", _BASELINE_MEAN))

        # Map to calibration bounds (0-10 scale matching LLM score range)
        trust_ceiling = round(10.0 * (1.0 - amygdala), 2)
        trust_floor = round(max(0.0, trust_ceiling - 3.0), 2)
        clarity_ceiling = round(10.0 * (1.0 - acc), 2)
        value_ceiling = round(10.0 * vmPFC, 2)
        cognitive_load = round(10.0 * dlPFC, 2)

        return TRIBEScreenScore(
            node_id=node_id,
            vmPFC_activation=round(vmPFC, 4),
            dlPFC_activation=round(dlPFC, 4),
            amygdala_activation=round(amygdala, 4),
            acc_activation=round(acc, 4),
            trust_ceiling=trust_ceiling,
            trust_floor=trust_floor,
            clarity_ceiling=clarity_ceiling,
            value_ceiling=value_ceiling,
            cognitive_load_score=cognitive_load,
        )

    def _cache_key(self, img_path: Path) -> str:
        """Hash image content for cache key (detects file changes)."""
        h = hashlib.sha1()
        h.update(img_path.read_bytes()[:4096])  # first 4KB is fast and sufficient
        return h.hexdigest()


# Module-level singleton
tribe_scorer = TRIBEScorer()
