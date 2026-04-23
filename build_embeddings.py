"""
One-time script: build persona embedding index from DuckDB.

Usage:
    python3 build_embeddings.py

Output:
    data/persona_embeddings.npy   (200K×384 float32)
    data/persona_uuid_index.npy   (200K string UUIDs)
"""

import sys
import time

import duckdb
import numpy as np

from src.utils.config import DATA_DIR, DB_PATH, HF_TOKEN


SAMPLE_SIZE = 200_000
BATCH_SIZE = 512
EMBEDDINGS_PATH = DATA_DIR / "persona_embeddings.npy"
UUID_INDEX_PATH = DATA_DIR / "persona_uuid_index.npy"


def main():
    print("[build_embeddings] Starting...")

    # 1. Load sentence-transformers
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("ERROR: sentence-transformers not installed. Run: pip install sentence-transformers")
        sys.exit(1)

    # 2. Sample 50K diverse personas from DuckDB
    print(f"[build_embeddings] Connecting to {DB_PATH}")
    conn = duckdb.connect(DB_PATH, read_only=True)

    print(f"[build_embeddings] Sampling {SAMPLE_SIZE:,} personas (reservoir, seed=42)...")  # ~15-20 min, ~307MB
    t0 = time.time()
    df = conn.execute(
        f"""
        SELECT uuid, occupation, state, zone, education_level,
               professional_persona, skills_and_expertise
        FROM personas
        USING SAMPLE reservoir({SAMPLE_SIZE} ROWS) REPEATABLE (42)
        """
    ).df()
    conn.close()
    print(f"[build_embeddings] Sampled {len(df):,} rows in {time.time()-t0:.1f}s")

    # 3. Compose text per persona — include education + zone for financial-behavior signal
    def compose_text(row):
        parts = [
            str(row["occupation"] or ""),
            str(row["state"] or ""),
            str(row.get("zone") or ""),
            str(row.get("education_level") or ""),
            str(row["professional_persona"] or "")[:300],
            str(row["skills_and_expertise"] or "")[:200],
        ]
        return ". ".join(p.strip() for p in parts if p.strip())

    print("[build_embeddings] Composing text representations...")
    texts = df.apply(compose_text, axis=1).tolist()
    uuids = df["uuid"].astype(str).tolist()

    # 4. Encode in batches
    if HF_TOKEN:
        try:
            import huggingface_hub
            huggingface_hub.login(token=HF_TOKEN)
        except Exception:
            pass
    print("[build_embeddings] Loading sentence-transformer model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print(f"[build_embeddings] Encoding {len(texts):,} texts in batches of {BATCH_SIZE}...")
    t0 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,  # L2-normalize → cosine similarity = dot product
        convert_to_numpy=True,
    )
    print(f"[build_embeddings] Encoded in {time.time()-t0:.1f}s | shape={embeddings.shape}")

    # 4b. Drop degenerate rows (NaN/Inf from zero-norm vectors on MPS or empty text)
    valid_mask = np.isfinite(embeddings).all(axis=1)
    n_dropped = (~valid_mask).sum()
    if n_dropped:
        print(f"[build_embeddings] Dropping {n_dropped} degenerate rows (NaN/Inf)")
        embeddings = embeddings[valid_mask]
        uuids = [u for u, v in zip(uuids, valid_mask) if v]
    print(f"[build_embeddings] Clean rows: {len(uuids):,}")

    # 5. Save
    DATA_DIR.mkdir(exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings.astype(np.float32))
    np.save(UUID_INDEX_PATH, np.array(uuids, dtype=object))

    size_mb = EMBEDDINGS_PATH.stat().st_size / 1024 / 1024
    print(f"[build_embeddings] Saved embeddings → {EMBEDDINGS_PATH} ({size_mb:.1f} MB)")
    print(f"[build_embeddings] Saved UUID index → {UUID_INDEX_PATH}")
    print("[build_embeddings] Done. Run `uvicorn app:app --reload --port 8000` to start API.")


if __name__ == "__main__":
    main()
