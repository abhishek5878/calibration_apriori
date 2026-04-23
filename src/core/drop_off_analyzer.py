"""
Drop-off clustering analysis pipeline.

Extracts structured decision logs from persona journeys, finds top-N drop-off
hotspot screens, embeds natural-language reasoning with sentence-transformers,
and clusters them with HDBSCAN.

Usage:
    from src.core.drop_off_analyzer import analyze_drop_offs
    result = analyze_drop_offs(journey_results, top_n=3)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 1: Extract decision log
# ---------------------------------------------------------------------------

def extract_decision_log(journey_results: List[Dict]) -> pd.DataFrame:
    """
    Flatten journey_results into a per-decision DataFrame.

    Columns: persona_id, screen_id, decision, reasoning
    decision_outcome mapping: "DROP_OFF" → "drop_off", everything else → "proceed"
    """
    rows = []
    for journey in journey_results:
        pid = journey.get("persona_uuid", "unknown")
        for d in journey.get("decisions", []):
            outcome = d.get("decision_outcome", "")
            decision = "drop_off" if outcome == "DROP_OFF" else "proceed"
            rows.append({
                "persona_id": pid,
                "screen_id":  d.get("node_id", "unknown"),
                "decision":   decision,
                "reasoning":  d.get("reasoning", "") or d.get("drop_off_reason", "") or "",
            })
    return pd.DataFrame(rows, columns=["persona_id", "screen_id", "decision", "reasoning"])


# ---------------------------------------------------------------------------
# Step 2: Find top-N drop-off hotspot screens
# ---------------------------------------------------------------------------

def find_drop_off_hotspots(df: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    """Filter to drop-off decisions, count by screen, return top N sorted desc."""
    dropped = df[df["decision"] == "drop_off"]
    if dropped.empty:
        return pd.DataFrame(columns=["screen_id", "drop_off_count"])
    counts = (
        dropped.groupby("screen_id")
        .size()
        .reset_index(name="drop_off_count")
        .sort_values("drop_off_count", ascending=False)
        .head(top_n)
    )
    return counts.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 3: Embed reasonings
# ---------------------------------------------------------------------------

def embed_reasonings(texts: List[str]) -> np.ndarray:
    """Encode texts with SentenceTransformer all-MiniLM-L6-v2."""
    from src.utils.config import HF_TOKEN
    if HF_TOKEN:
        try:
            import huggingface_hub
            huggingface_hub.login(token=HF_TOKEN)
        except Exception:  # noqa: BLE001
            pass
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model.encode(texts, show_progress_bar=False)


# ---------------------------------------------------------------------------
# Step 4: Cluster embeddings
# ---------------------------------------------------------------------------

def cluster_reasonings(embeddings: np.ndarray) -> np.ndarray:
    """
    HDBSCAN clustering on embeddings.

    Returns array of cluster labels (int). Label -1 = noise / outlier.
    Falls back to all-zeros (single cluster) if < 2 points or HDBSCAN unavailable.
    """
    if len(embeddings) < 2:
        return np.zeros(len(embeddings), dtype=int)

    try:
        import hdbscan
        labels = hdbscan.HDBSCAN(min_cluster_size=2, metric="euclidean").fit_predict(embeddings)
        return labels
    except ImportError:
        logger.warning("hdbscan not installed, skipping clustering")
        return np.zeros(len(embeddings), dtype=int)
    except Exception as e:
        logger.warning("HDBSCAN failed: %s — falling back to single cluster", e)
        return np.zeros(len(embeddings), dtype=int)


# ---------------------------------------------------------------------------
# Step 5: Generate cluster label
# ---------------------------------------------------------------------------

def generate_cluster_label(samples: List[str]) -> str:
    """
    Produce a human-readable label for a cluster from sample reasonings.

    NOTE: Replace with gemini_client.generate_flash() call for LLM-generated labels.
    Current implementation: join first 3 samples with " | " (mock).
    """
    return " | ".join(s[:80] for s in samples[:3] if s)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def analyze_drop_offs(journey_results: List[Dict], top_n: int = 3) -> Dict[str, Any]:
    """
    Full drop-off clustering pipeline.

    Returns:
    {
      "top_n_screens": <int>,
      "total_drop_offs_analyzed": <int>,
      "screens": {
        "<screen_id>": {
          "total_drop_offs": <int>,
          "clusters": [
            {
              "cluster_id": <int>,
              "label": "<str>",
              "persona_count": <int>,
              "sample_reasonings": ["...", ...]
            }
          ]
        }
      }
    }
    """
    if not journey_results:
        return {"top_n_screens": top_n, "total_drop_offs_analyzed": 0, "screens": {}}

    df = extract_decision_log(journey_results)
    hotspots = find_drop_off_hotspots(df, top_n=top_n)

    if hotspots.empty:
        return {"top_n_screens": top_n, "total_drop_offs_analyzed": 0, "screens": {}}

    screens_out: Dict[str, Any] = {}
    total_analyzed = 0

    for _, row in hotspots.iterrows():
        screen_id = row["screen_id"]
        count = int(row["drop_off_count"])
        total_analyzed += count

        # All drop-off reasonings for this screen
        screen_df = df[(df["screen_id"] == screen_id) & (df["decision"] == "drop_off")]
        reasonings = screen_df["reasoning"].tolist()

        # Filter to non-empty reasonings for embedding
        valid = [(i, r) for i, r in enumerate(reasonings) if r and r.strip()]

        if not valid:
            # No reasonings to cluster
            screens_out[screen_id] = {
                "total_drop_offs": count,
                "clusters": [
                    {
                        "cluster_id": 0,
                        "label": "No reasoning recorded",
                        "persona_count": count,
                        "sample_reasonings": [],
                    }
                ],
            }
            continue

        valid_indices, valid_texts = zip(*valid)

        try:
            embeddings = embed_reasonings(list(valid_texts))
            labels = cluster_reasonings(embeddings)
        except Exception as e:
            logger.error("Embedding/clustering failed for %s: %s", screen_id, e, exc_info=True)
            labels = np.zeros(len(valid_texts), dtype=int)

        # Group by cluster label
        cluster_map: Dict[int, List[str]] = {}
        for label, text in zip(labels, valid_texts):
            cluster_map.setdefault(int(label), []).append(text)

        clusters_out = []
        for cid, samples in sorted(cluster_map.items()):
            label_str = "Noise / outliers" if cid == -1 else generate_cluster_label(samples)
            clusters_out.append({
                "cluster_id": cid,
                "label": label_str,
                "persona_count": len(samples),
                "sample_reasonings": samples[:3],
            })

        screens_out[screen_id] = {
            "total_drop_offs": count,
            "clusters": clusters_out,
        }

    return {
        "top_n_screens": top_n,
        "total_drop_offs_analyzed": total_analyzed,
        "screens": screens_out,
    }


# ---------------------------------------------------------------------------
# Completion analysis pipeline (mirrors drop-off pipeline for completers)
# ---------------------------------------------------------------------------

def analyze_completions(journey_results: List[Dict], top_n: int = 5) -> Dict[str, Any]:
    """
    Analyze why personas who COMPLETED the flow converted.

    Filters to completed journeys, focuses on high-signal screens
    (BRANCH, OPTIONAL_JUNCTION, TERMINAL), embeds reasonings, and clusters.

    Returns:
    {
      "total_completers": <int>,
      "completion_rate_pct": <float>,
      "conversion_drivers": {
        "<screen_id>": {
          "total_completers_through": <int>,
          "clusters": [
            {
              "cluster_id": <int>,
              "label": "<str>",
              "persona_count": <int>,
              "governing_theme": "<str>",
              "sample_reasonings": ["...", ...]
            }
          ]
        }
      },
      "dominant_completion_themes": [<str>, ...]
    }
    """
    total = len(journey_results)
    completers = [jr for jr in journey_results if jr.get("completed_flow")]
    completion_rate = round(len(completers) / total * 100, 1) if total > 0 else 0.0

    if not completers:
        return {
            "total_completers": 0,
            "completion_rate_pct": completion_rate,
            "conversion_drivers": {},
            "dominant_completion_themes": [],
        }

    # Extract decisions from high-signal screens only
    _HIGH_SIGNAL_TYPES = {"BRANCH", "OPTIONAL_JUNCTION", "TERMINAL"}
    rows = []
    for jr in completers:
        pid = jr.get("persona_uuid", "unknown")
        for d in jr.get("decisions", []):
            if d.get("node_type", "") not in _HIGH_SIGNAL_TYPES:
                continue
            if d.get("decision_outcome") == "DROP_OFF":
                continue
            rows.append({
                "persona_id": pid,
                "screen_id": d.get("node_id", "unknown"),
                "reasoning": d.get("reasoning", "") or "",
                "emotional_state": d.get("emotional_state", ""),
                "trust_score": d.get("trust_score"),
                "clarity_score": d.get("clarity_score"),
                "value_perception_score": d.get("value_perception_score"),
                "key_selection": d.get("selected_choice", ""),
            })

    if not rows:
        return {
            "total_completers": len(completers),
            "completion_rate_pct": completion_rate,
            "conversion_drivers": {},
            "dominant_completion_themes": [],
        }

    df = pd.DataFrame(rows)

    # Top-N screens by completer count
    screen_counts = (
        df.groupby("screen_id")
        .size()
        .reset_index(name="completer_count")
        .sort_values("completer_count", ascending=False)
        .head(top_n)
    )

    from collections import Counter
    conversion_drivers: Dict[str, Any] = {}
    all_themes: List[str] = []

    for _, row in screen_counts.iterrows():
        screen_id = row["screen_id"]
        count = int(row["completer_count"])
        screen_df = df[df["screen_id"] == screen_id]
        reasonings = screen_df["reasoning"].tolist()

        valid = [(i, r) for i, r in enumerate(reasonings) if r and r.strip()]
        if not valid:
            conversion_drivers[screen_id] = {
                "total_completers_through": count,
                "clusters": [
                    {
                        "cluster_id": 0,
                        "label": "No reasoning recorded",
                        "persona_count": count,
                        "governing_theme": "Unknown",
                        "sample_reasonings": [],
                    }
                ],
            }
            continue

        _, valid_texts = zip(*valid)
        try:
            embeddings = embed_reasonings(list(valid_texts))
            labels = cluster_reasonings(embeddings)
        except Exception as e:
            logger.error("Embedding/clustering failed for completion screen %s: %s", screen_id, e, exc_info=True)
            labels = np.zeros(len(valid_texts), dtype=int)

        cluster_map: Dict[int, List[str]] = {}
        for label, text in zip(labels, valid_texts):
            cluster_map.setdefault(int(label), []).append(text)

        clusters_out = []
        for cid, samples in sorted(cluster_map.items()):
            label_str = "Noise / outliers" if cid == -1 else generate_cluster_label(samples)
            governing_theme = samples[0][:60] if samples else "Unknown"
            clusters_out.append({
                "cluster_id": cid,
                "label": label_str,
                "persona_count": len(samples),
                "governing_theme": governing_theme,
                "sample_reasonings": samples[:3],
            })
            if cid != -1:
                all_themes.append(governing_theme)

        conversion_drivers[screen_id] = {
            "total_completers_through": count,
            "clusters": clusters_out,
        }

    theme_counts = Counter(all_themes)
    dominant_themes = [t for t, _ in theme_counts.most_common(5)]

    return {
        "total_completers": len(completers),
        "completion_rate_pct": completion_rate,
        "conversion_drivers": conversion_drivers,
        "dominant_completion_themes": dominant_themes,
    }


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json

    dummy_results = [
        {
            "persona_uuid": "p1",
            "completed_flow": False,
            "decisions": [
                {
                    "node_id": "plan_selection",
                    "decision_outcome": "DROP_OFF",
                    "reasoning": "The Gold plan at ₹19,894/year feels way too expensive for my budget.",
                    "drop_off_reason": "",
                },
                {
                    "node_id": "welcome",
                    "decision_outcome": "CONTINUE",
                    "reasoning": "Looks straightforward.",
                    "drop_off_reason": "",
                },
            ],
        },
        {
            "persona_uuid": "p2",
            "completed_flow": False,
            "decisions": [
                {
                    "node_id": "plan_selection",
                    "decision_outcome": "DROP_OFF",
                    "reasoning": "Monthly EMI of ₹1,500+ is uncomfortable given my current commitments.",
                    "drop_off_reason": "",
                },
            ],
        },
        {
            "persona_uuid": "p3",
            "completed_flow": False,
            "decisions": [
                {
                    "node_id": "plan_selection",
                    "decision_outcome": "DROP_OFF",
                    "reasoning": "Can't afford the premium tier right now.",
                    "drop_off_reason": "",
                },
                {
                    "node_id": "welcome",
                    "decision_outcome": "CONTINUE",
                    "reasoning": "Seems fine.",
                    "drop_off_reason": "",
                },
            ],
        },
        {
            "persona_uuid": "p4",
            "completed_flow": True,
            "decisions": [
                {
                    "node_id": "plan_selection",
                    "decision_outcome": "CONTINUE",
                    "reasoning": "Gold plan looks great value.",
                    "drop_off_reason": "",
                },
            ],
        },
        {
            "persona_uuid": "p5",
            "completed_flow": False,
            "decisions": [
                {
                    "node_id": "kyc_screen",
                    "decision_outcome": "DROP_OFF",
                    "reasoning": "I'm not comfortable sharing my Aadhaar number here. Seems risky.",
                    "drop_off_reason": "",
                },
            ],
        },
    ]

    result = analyze_drop_offs(dummy_results, top_n=3)
    print("=== DROP-OFF ANALYSIS ===")
    print(json.dumps(result, indent=2))

    completion_result = analyze_completions(dummy_results, top_n=5)
    print("\n=== COMPLETION ANALYSIS ===")
    print(json.dumps(completion_result, indent=2))
