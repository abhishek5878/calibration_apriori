"""
MMR (Maximum Marginal Relevance) persona diversity selector.

Problem: cosine-similarity search retrieves personas ranked by relevance to the
query, but the top-N results cluster around the query centroid — you end up with
40 personas who are all slight variants of the same archetype (e.g., 40 male
28-year-old salaried tech workers from Bengaluru).

Fix: MMR iteratively selects candidates that maximise both relevance to the query
AND diversity from already-selected candidates.

  score_i = λ · sim(query, p_i) - (1-λ) · max_j(sim(p_j, p_i))
             relevance term         diversity penalty

  λ=0.7: prefer relevance over diversity (good for targeted simulations)
  λ=0.5: equal weight (good for broad market research)
  λ=0.3: prefer diversity (good when exploring edge-case user behavior)

The result is a set of personas that spans the behavioral distribution of the
target group, rather than concentrating at the modal archetype.

API:
    from src.data.mmr_selector import mmr_select

    # candidates: List of (uuid, relevance_score, embedding_vector)
    selected_uuids = mmr_select(candidates, n=20, lambda_=0.7)
"""

from __future__ import annotations

import logging
from typing import List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Default MMR lambda: 70% relevance, 30% diversity penalty.
# Biased toward relevance because the target_group query is already quite specific
# for Indian consumer simulations; we want the right behavioral segment, just varied.
_DEFAULT_LAMBDA = 0.70


def mmr_select(
    candidates: List[Tuple[str, float, np.ndarray]],
    n: int,
    lambda_: float = _DEFAULT_LAMBDA,
    excluded_uuids: Optional[Set[str]] = None,
) -> List[str]:
    """
    MMR selection over a pre-ranked candidate list.

    Parameters
    ----------
    candidates : list of (uuid, relevance_score, embedding_vector)
        Candidate personas, typically from PersonaEmbeddingIndex.search_with_vectors().
        Should already be filtered by demographic constraints.
    n : int
        Number of personas to select.
    lambda_ : float
        Trade-off between relevance (1.0) and diversity (0.0).
    excluded_uuids : set | None
        UUIDs already selected in prior sub-segments; skip these.

    Returns
    -------
    List[str]
        UUIDs of the selected n personas, in selection order
        (most relevant first, then progressively more diverse).
    """
    if not candidates:
        return []

    excluded = excluded_uuids or set()
    # Filter already-selected
    pool = [(uid, rel, vec) for uid, rel, vec in candidates if uid not in excluded]
    if not pool:
        return []

    n = min(n, len(pool))

    selected_uuids: List[str] = []
    selected_vecs: List[np.ndarray] = []

    remaining = list(range(len(pool)))

    for _ in range(n):
        if not remaining:
            break

        best_idx = None
        best_score = -np.inf

        for idx in remaining:
            uid, rel, vec = pool[idx]
            relevance = rel  # already a cosine similarity ∈ [-1, 1]

            if not selected_vecs:
                # First pick: pure relevance
                mmr_score = relevance
            else:
                # Diversity penalty: max cosine sim to any already-selected persona
                sel_matrix = np.stack(selected_vecs)  # (k, D)
                sims_to_selected = sel_matrix @ vec    # (k,)
                max_sim = float(sims_to_selected.max())
                mmr_score = lambda_ * relevance - (1.0 - lambda_) * max_sim

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        if best_idx is None:
            break

        uid, _, vec = pool[best_idx]
        selected_uuids.append(uid)
        selected_vecs.append(vec)
        remaining.remove(best_idx)

    logger.debug(
        "MMR selected %d/%d personas (λ=%.2f, pool=%d)",
        len(selected_uuids), n, lambda_, len(pool),
    )
    return selected_uuids
