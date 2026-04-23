"""Persona embedding index for semantic cosine-similarity search."""

import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class PersonaEmbeddingIndex:
    """
    In-memory index of pre-computed persona embeddings.

    Load once at startup with load(); then call search() at query time.
    The embeddings are L2-normalized, so cosine similarity = dot product.
    """

    def __init__(self, embeddings_path: Path, uuid_index_path: Path):
        self.embeddings_path = embeddings_path
        self.uuid_index_path = uuid_index_path
        self.embeddings: np.ndarray | None = None  # shape: (N, 384)
        self.uuids: np.ndarray | None = None        # shape: (N,)
        self.ready = False

    def load(self) -> bool:
        """
        Load embeddings from disk. Call from FastAPI lifespan (runs in executor).
        Returns True on success, False if files are missing (index not built yet).
        """
        if not self.embeddings_path.exists() or not self.uuid_index_path.exists():
            logger.warning(
                "Embedding files not found — run `python3 build_embeddings.py` first. "
                "Falling back to keyword search."
            )
            return False

        embeddings = np.load(self.embeddings_path)          # float32, (N, D)
        uuids = np.load(self.uuid_index_path, allow_pickle=True)  # object array

        # Drop rows with NaN/Inf (caused by zero-norm vectors during build)
        valid_mask = np.isfinite(embeddings).all(axis=1)
        n_dropped = (~valid_mask).sum()
        if n_dropped:
            logger.warning("Dropping %d degenerate embedding rows (NaN/Inf)", n_dropped)
            embeddings = embeddings[valid_mask]
            uuids = uuids[valid_mask]

        # Re-normalize to unit vectors (guard against any drift from disk)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)  # avoid div-by-zero
        self.embeddings = (embeddings / norms).astype(np.float32)
        self.uuids = uuids
        self.ready = True
        logger.info("Loaded %s embeddings (shape=%s)", f"{len(self.uuids):,}", self.embeddings.shape)
        return True

    def search(self, query_text: str, top_k: int = 50) -> List[str]:
        """
        Return top_k UUIDs ranked by cosine similarity to query_text.
        Embeddings are pre-normalized, so similarity = matrix @ query_vec.
        """
        if not self.ready:
            return []

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            logger.error("sentence-transformers not installed — cannot search")
            return []

        model = _get_model()
        # Force CPU for query encoding — MPS has float32 precision issues with this model
        # (single-text encoding is fast on CPU; avoids NaN/Inf in query_vec entirely)
        query_vec = model.encode(query_text, normalize_embeddings=True, device="cpu")
        # Belt-and-suspenders: sanitize before matmul so numpy never raises RuntimeWarning
        query_vec = np.nan_to_num(query_vec.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        # Cosine similarity for all 50K rows — <5ms on CPU
        scores = self.embeddings @ query_vec  # (N,)

        # Partial sort: get top_k indices without full sort
        k = min(top_k, len(scores))
        top_indices = np.argpartition(scores, -k)[-k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]  # sort desc

        return [str(self.uuids[i]) for i in top_indices]

    def search_with_vectors(
        self,
        query_text: str,
        top_k: int = 200,
    ) -> List[Tuple[str, float, np.ndarray]]:
        """
        Return top_k (uuid, similarity_score, embedding_vector) triples.

        Used by MMR persona diversity selection: the embedding vectors allow
        MMR to measure pairwise similarity between candidates and iteratively
        select the most diverse subset that is still relevant to the query.

        Returns empty list if not ready.
        """
        if not self.ready:
            return []

        try:
            from sentence_transformers import SentenceTransformer  # noqa: F401
        except ImportError:
            logger.error("sentence-transformers not installed — cannot search")
            return []

        model = _get_model()
        query_vec = model.encode(query_text, normalize_embeddings=True, device="cpu")
        query_vec = np.nan_to_num(query_vec.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        scores = self.embeddings @ query_vec  # (N,)

        k = min(top_k, len(scores))
        top_indices = np.argpartition(scores, -k)[-k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        return [
            (str(self.uuids[i]), float(scores[i]), self.embeddings[i])
            for i in top_indices
        ]


# ---------------------------------------------------------------------------
# Model singleton (loaded lazily on first search call)
# ---------------------------------------------------------------------------

_model = None


def _get_model():
    global _model
    if _model is None:
        from src.utils.config import HF_TOKEN
        if HF_TOKEN:
            try:
                import huggingface_hub
                huggingface_hub.login(token=HF_TOKEN)
            except Exception:  # noqa: BLE001
                pass
        from sentence_transformers import SentenceTransformer
        logger.info("Loading sentence-transformer model...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Sentence-transformer model ready")
    return _model


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

from src.utils.config import DATA_DIR, EMBEDDINGS_PATH_US, UUID_INDEX_PATH_US  # noqa: E402

# India index (existing — backward compat)
persona_embedding_index = PersonaEmbeddingIndex(
    embeddings_path=DATA_DIR / "persona_embeddings.npy",
    uuid_index_path=DATA_DIR / "persona_uuid_index.npy",
)

# US index — initializes with ready=False if _us.npy files don't exist yet (safe, no crash)
persona_embedding_index_us = PersonaEmbeddingIndex(
    embeddings_path=EMBEDDINGS_PATH_US,
    uuid_index_path=UUID_INDEX_PATH_US,
)


def get_embedding_index(country: str = "IN") -> PersonaEmbeddingIndex:
    """Return the appropriate embedding index for the given country code."""
    return persona_embedding_index_us if country == "US" else persona_embedding_index
