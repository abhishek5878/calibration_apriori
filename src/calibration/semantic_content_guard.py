"""
SemanticContentGuard — replaces the binary SHA-256 content hash with a
cosine-similarity-based soft decay.

Problem with SHA-256: "₹499/month" → "₹599/month" produces a completely
different hash, invalidating a perfectly good calibration offset.  A complete
value-prop rewrite that only changes 15 characters also looks the same — both
return _content_stale=True regardless of behavioural impact.

Fix: embed the node's decision-relevant text with sentence-transformers.
Compare cosine similarity between the stored embedding and the current node.

  similarity ≥ FULL_WEIGHT_THRESHOLD  → offset factor = 1.0 (full strength)
  ZERO_WEIGHT_THRESHOLD < sim < FULL  → linear decay between 1.0 and 0.0
  similarity ≤ ZERO_WEIGHT_THRESHOLD  → offset factor = 0.0 (fully invalidated)

The offset_factor is then applied as a scalar multiplier on all numeric offsets
before they are injected into the prompt, so a 0.6-similarity node gets 60% of
its calibration correction rather than the binary all-or-nothing.

Model: paraphrase-MiniLM-L6-v2 (80MB, already a transitive dep via persona
embeddings).  Falls back to SHA-256 binary check if the model is unavailable.

Usage:
    guard = SemanticContentGuard()
    factor = guard.offset_factor(stored_embedding, current_node)
    # factor ∈ [0.0, 1.0]
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Similarity thresholds (cosine similarity [0, 1])
FULL_WEIGHT_THRESHOLD = 0.92   # ≥ this → full offset weight
ZERO_WEIGHT_THRESHOLD = 0.70   # ≤ this → zero offset weight

# How many floats to store per embedding (reduces storage vs full 384-dim)
# We store the full vector for accuracy; JSON serialises fine for < 50 nodes.
_EMBEDDING_DIM = 384

_model = None
_model_load_attempted = False


def _get_model():
    """Lazy-load sentence-transformer model. Returns None if unavailable."""
    global _model, _model_load_attempted
    if _model_load_attempted:
        return _model
    _model_load_attempted = True
    try:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("paraphrase-MiniLM-L6-v2")
        logger.info("SemanticContentGuard: loaded paraphrase-MiniLM-L6-v2")
    except Exception as e:
        logger.warning("SemanticContentGuard: sentence-transformers unavailable (%s) — falling back to SHA-256", e)
        _model = None
    return _model


def _node_text(node) -> str:
    """Build the canonical text representation of a node's decision-relevant content."""
    parts = [node.view_name or ""]
    if node.context_hint:
        parts.append(node.context_hint)
    for c in sorted(node.choices, key=lambda c: c.label):
        choice_text = c.label
        if c.description:
            choice_text += f": {c.description}"
        parts.append(choice_text)
    return " | ".join(p for p in parts if p)


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Fast cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def embed_node(node) -> Optional[List[float]]:
    """
    Compute the semantic embedding of a node's decision-relevant content.
    Returns None if the sentence-transformer model is unavailable.
    """
    model = _get_model()
    if model is None:
        return None
    text = _node_text(node)
    try:
        vec = model.encode(text, normalize_embeddings=True)
        return [round(float(v), 6) for v in vec.tolist()]
    except Exception as e:
        logger.warning("embed_node failed for %s: %s", getattr(node, "node_id", "?"), e)
        return None


def sha256_node(node) -> str:
    """Fallback: SHA-256 fingerprint of the node (unchanged from original)."""
    canonical = json.dumps({
        "view_name": getattr(node, "view_name", ""),
        "context_hint": getattr(node, "context_hint", ""),
        "choices": [
            {"label": c.label, "description": c.description}
            for c in sorted(node.choices, key=lambda c: c.label)
        ],
    }, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


class SemanticContentGuard:
    """
    Determines how much of a stored calibration offset to apply for a given
    node, based on how semantically similar the node's current content is to
    the content at calibration time.

    Returns offset_factor ∈ [0.0, 1.0]:
      1.0  → node unchanged or near-identical copy (full offset applied)
      0.6  → moderate semantic drift (60% of offset applied)
      0.0  → content fully rewritten (offset zeroed — stale correction)
    """

    def offset_factor(
        self,
        stored_embedding: Optional[List[float]],
        stored_hash: Optional[str],
        current_node,
    ) -> float:
        """
        Compute the offset factor [0, 1] for this node.

        Priority:
          1. If stored_embedding is available → semantic cosine similarity with decay.
          2. If only stored_hash → binary SHA-256 check (factor = 1.0 or 0.0).
          3. If neither → assume unchanged, return 1.0.
        """
        if stored_embedding is not None:
            current_emb = embed_node(current_node)
            if current_emb is not None:
                sim = _cosine_similarity(stored_embedding, current_emb)
                return self._sim_to_factor(sim)
            # Embedding model failed → fall through to hash check

        if stored_hash is not None:
            current_hash = sha256_node(current_node)
            return 1.0 if stored_hash == current_hash else 0.0

        return 1.0  # No guard stored → assume valid

    def _sim_to_factor(self, similarity: float) -> float:
        """Map cosine similarity → offset factor with linear decay in the middle band."""
        if similarity >= FULL_WEIGHT_THRESHOLD:
            return 1.0
        if similarity <= ZERO_WEIGHT_THRESHOLD:
            return 0.0
        # Linear interpolation in the decay band
        span = FULL_WEIGHT_THRESHOLD - ZERO_WEIGHT_THRESHOLD
        return round((similarity - ZERO_WEIGHT_THRESHOLD) / span, 4)

    def is_fully_stale(self, factor: float) -> bool:
        return factor == 0.0

    def is_fully_valid(self, factor: float) -> bool:
        return factor >= 1.0


# Singleton
semantic_content_guard = SemanticContentGuard()
