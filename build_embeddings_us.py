"""
One-time script: download NVIDIA Nemotron-Personas-USA from HuggingFace,
insert into DuckDB personas table with country='US', then build embedding index.

Usage:
    pip install datasets  # if not installed
    python3 build_embeddings_us.py

Output:
    data/persona_embeddings_us.npy   (~200K×384 float32)
    data/persona_uuid_index_us.npy   (~200K string UUIDs)

Expected runtime: 15-25 min. Expected output size: ~290 MB.
"""

import sys
import time
import uuid as uuid_lib

import duckdb
import numpy as np

from src.utils.config import DATA_DIR, DB_PATH, HF_TOKEN


SAMPLE_SIZE = 200_000
BATCH_SIZE = 512
EMBEDDINGS_PATH = DATA_DIR / "persona_embeddings_us.npy"
UUID_INDEX_PATH = DATA_DIR / "persona_uuid_index_us.npy"


# ---------------------------------------------------------------------------
# Field mapping helper
# ---------------------------------------------------------------------------

def _map_nemotron_row(row: dict) -> dict:
    """
    Map a Nemotron-USA row to the Apriori personas table schema.

    IMPORTANT: Nemotron field names are detected dynamically at runtime.
    Print row.keys() on first run and adjust if the dataset schema changes.
    """
    # UUID: prefer dataset-provided ID, else generate deterministic UUID from row hash
    uid = (
        str(row.get("persona_id") or row.get("id") or "")
        or str(uuid_lib.uuid5(uuid_lib.NAMESPACE_DNS, repr(sorted(row.items()))))
    )

    # Age
    age = int(row.get("age") or 30)
    age = max(18, min(85, age))  # clamp to realistic range

    # Sex / gender
    raw_sex = str(row.get("gender") or row.get("sex") or "").strip().lower()
    if raw_sex.startswith("f"):
        sex = "F"
    elif raw_sex.startswith("m"):
        sex = "M"
    else:
        sex = "Other"

    # Occupation
    occupation = str(
        row.get("occupation") or row.get("job_title") or row.get("profession") or "Professional"
    ).strip()

    # Marital status
    marital_status = str(row.get("marital_status") or "Single").strip()

    # Education
    education_level = str(row.get("education_level") or row.get("education") or "Graduate").strip()

    # Geographic
    location = row.get("location") or {}
    if isinstance(location, dict):
        state = str(location.get("state") or location.get("region") or "")
        district = str(location.get("city") or location.get("district") or "")
    else:
        state = ""
        district = ""

    state = state or str(row.get("state") or row.get("location_state") or "California").strip()
    district = district or str(row.get("city") or row.get("location_city") or "Los Angeles").strip()

    # Urban/Rural zone
    area_type = str(row.get("area_type") or row.get("urban_rural") or "").lower()
    if "rural" in area_type:
        zone = "Rural"
    else:
        zone = "Urban"  # default to Urban for US (most US personas are urban/suburban)

    # Rich narrative fields
    professional_persona = str(
        row.get("professional_background") or row.get("bio") or row.get("background") or ""
    )[:2000]

    hobbies = row.get("interests") or row.get("hobbies") or row.get("hobbies_and_interests") or ""
    if isinstance(hobbies, list):
        hobbies = ", ".join(str(h) for h in hobbies)
    hobbies = str(hobbies)[:1000]

    cultural_background = str(
        row.get("background") or row.get("cultural_background") or row.get("personality") or ""
    )[:1000]

    skills = row.get("skills") or row.get("expertise") or row.get("skills_and_expertise") or ""
    if isinstance(skills, list):
        skills = ", ".join(str(s) for s in skills)
    skills = str(skills)[:1000]

    return {
        "uuid": uid,
        "occupation": occupation,
        "sex": sex,
        "age": age,
        "marital_status": marital_status,
        "education_level": education_level,
        "state": state,
        "district": district,
        "zone": zone,
        "country": "US",
        "first_language": "English",
        "professional_persona": professional_persona or None,
        "hobbies_and_interests": hobbies or None,
        "cultural_background": cultural_background or None,
        "skills_and_expertise": skills or None,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("[build_embeddings_us] Starting...")

    # 1. Load datasets library
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' not installed. Run: pip install datasets")
        sys.exit(1)

    # 2. Load sentence-transformers
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("ERROR: sentence-transformers not installed. Run: pip install sentence-transformers")
        sys.exit(1)

    # 3. Optional HuggingFace auth (for higher rate limits)
    if HF_TOKEN:
        try:
            import huggingface_hub
            huggingface_hub.login(token=HF_TOKEN)
            print("[build_embeddings_us] HuggingFace auth OK")
        except Exception as e:
            print(f"[build_embeddings_us] HuggingFace auth warning: {e}")

    # 4. Load Nemotron-Personas-USA dataset
    print("[build_embeddings_us] Loading nvidia/Nemotron-Personas-USA from HuggingFace...")
    print("  (This may take several minutes on first run — dataset is ~4-8 GB)")
    t0 = time.time()
    try:
        ds = load_dataset("nvidia/Nemotron-Personas-USA", split="train")
    except Exception as e:
        print(f"ERROR: Failed to load dataset: {e}")
        sys.exit(1)
    print(f"  Loaded {len(ds):,} rows in {time.time() - t0:.1f}s")

    # Print first row for field verification
    print("\n[build_embeddings_us] First row field names (for schema verification):")
    first_row = ds[0]
    print("  Keys:", list(first_row.keys()))
    print("  Sample values:", {k: str(v)[:80] for k, v in list(first_row.items())[:8]})

    # 5. Connect to DuckDB and ensure personas table exists
    print(f"\n[build_embeddings_us] Connecting to {DB_PATH}")
    conn = duckdb.connect(DB_PATH)

    # Ensure personas table has required columns (add country, US-specific fields if missing)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS personas (
                uuid VARCHAR PRIMARY KEY,
                occupation VARCHAR,
                sex VARCHAR,
                age INTEGER,
                marital_status VARCHAR,
                education_level VARCHAR,
                state VARCHAR,
                district VARCHAR,
                zone VARCHAR,
                country VARCHAR DEFAULT 'India',
                first_language VARCHAR DEFAULT 'Hindi',
                professional_persona TEXT,
                hobbies_and_interests TEXT,
                cultural_background TEXT,
                skills_and_expertise TEXT
            )
        """)
        # Add country column if it doesn't exist (for backward compat with existing schema)
        try:
            conn.execute("ALTER TABLE personas ADD COLUMN IF NOT EXISTS country VARCHAR DEFAULT 'India'")
        except Exception:
            pass  # Column already exists
    except Exception as e:
        print(f"Warning: could not ensure table schema: {e}")

    # 6. Map and insert rows (with dedup by uuid)
    print(f"\n[build_embeddings_us] Mapping and inserting up to {SAMPLE_SIZE:,} US personas...")
    t0 = time.time()

    # Reservoir sampling: take first SAMPLE_SIZE rows (dataset is pre-shuffled by NVIDIA)
    # For true reservoir sampling, we'd need a full pass — but first SAMPLE_SIZE is sufficient
    sample_size = min(SAMPLE_SIZE, len(ds))
    sample_indices = list(range(sample_size))

    insert_sql = """
        INSERT OR IGNORE INTO personas
            (uuid, occupation, sex, age, marital_status, education_level,
             state, district, zone, country, first_language,
             professional_persona, hobbies_and_interests, cultural_background, skills_and_expertise)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    inserted = 0
    skipped = 0
    chunk_size = 1000
    for i in range(0, sample_size, chunk_size):
        chunk_indices = sample_indices[i : i + chunk_size]
        chunk = ds.select(chunk_indices)
        rows = []
        for row in chunk:
            try:
                mapped = _map_nemotron_row(dict(row))
                rows.append((
                    mapped["uuid"], mapped["occupation"], mapped["sex"], mapped["age"],
                    mapped["marital_status"], mapped["education_level"],
                    mapped["state"], mapped["district"], mapped["zone"],
                    mapped["country"], mapped["first_language"],
                    mapped["professional_persona"], mapped["hobbies_and_interests"],
                    mapped["cultural_background"], mapped["skills_and_expertise"],
                ))
            except Exception as e:
                skipped += 1
                continue
        try:
            conn.executemany(insert_sql, rows)
            inserted += len(rows)
        except Exception as e:
            skipped += len(rows)

        if (i // chunk_size) % 20 == 0:
            print(f"  Inserted {inserted:,} / {sample_size:,} ({skipped} skipped)...")

    print(f"[build_embeddings_us] Insertion complete: {inserted:,} inserted, {skipped} skipped in {time.time() - t0:.1f}s")

    # 7. Sample rows for embedding
    print(f"\n[build_embeddings_us] Sampling {SAMPLE_SIZE:,} US personas for embedding...")
    t0 = time.time()
    df = conn.execute(
        f"""
        SELECT uuid, occupation, state, zone, education_level,
               professional_persona, skills_and_expertise
        FROM personas
        WHERE country = 'US'
        USING SAMPLE reservoir({SAMPLE_SIZE} ROWS) REPEATABLE (42)
        """
    ).df()
    conn.close()
    print(f"  Got {len(df):,} rows in {time.time() - t0:.1f}s")

    if len(df) == 0:
        print("ERROR: No US personas found in DB after insertion. Check the insertion step.")
        sys.exit(1)

    # 8. Compose embedding texts
    def _compose_text(row) -> str:
        parts = [
            row.get("occupation", ""),
            row.get("state", ""),
            row.get("zone", ""),
            row.get("education_level", ""),
            (row.get("professional_persona") or "")[:300],
            (row.get("skills_and_expertise") or "")[:200],
        ]
        return " ".join(str(p) for p in parts if p).strip()

    texts = [_compose_text(row) for _, row in df.iterrows()]
    uuids = df["uuid"].values

    # 9. Load model
    print(f"\n[build_embeddings_us] Loading sentence-transformer model (all-MiniLM-L6-v2)...")
    t0 = time.time()
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print(f"  Model loaded in {time.time() - t0:.1f}s")

    # 10. Encode in batches (force CPU to avoid MPS float32 precision issues on Apple Silicon)
    print(f"\n[build_embeddings_us] Encoding {len(texts):,} texts (batch_size={BATCH_SIZE})...")
    print("  Expected time: ~15-25 min on CPU")
    t0 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
        device="cpu",
    )
    print(f"  Encoded {len(embeddings):,} embeddings in {time.time() - t0:.1f}s")
    print(f"  Shape: {embeddings.shape}, dtype: {embeddings.dtype}")

    # 11. Sanitize (guard against any NaN/Inf from zero-norm vectors)
    embeddings = np.nan_to_num(embeddings.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    embeddings = (embeddings / norms).astype(np.float32)

    # 12. Save
    print(f"\n[build_embeddings_us] Saving to {EMBEDDINGS_PATH} and {UUID_INDEX_PATH}...")
    np.save(EMBEDDINGS_PATH, embeddings)
    np.save(UUID_INDEX_PATH, uuids)

    embed_mb = EMBEDDINGS_PATH.stat().st_size / 1024 / 1024
    uuid_kb = UUID_INDEX_PATH.stat().st_size / 1024
    print(f"  persona_embeddings_us.npy: {embed_mb:.1f} MB")
    print(f"  persona_uuid_index_us.npy: {uuid_kb:.1f} KB")
    print(f"\n[build_embeddings_us] Done! US embedding index ready.")
    print("  To use: the app loads it automatically at startup if the files exist.")


if __name__ == "__main__":
    main()
