#!/usr/bin/env python3
"""
Generate realistic analytics CSV for SuperAstro calibration.

Based on real funnel data from the SuperAstro demo (apriori.work/demo/superastro):
  100 users, 62 completions (62% completion rate)
  Funnel: mobile_number(94) → otp_verify(86) → name_input(85) → gender_select(83)
          → marital_status(82) → dob_picker(80) → time_of_birth(77) → place_of_birth(75)
          → journey_purpose(72) → ai_chat(68) → complete(62)

Realism improvements over naive version:
  - Drop assignment is probabilistic per user (not block-assigned) — any user can drop
    at any node, matching the real stochastic nature of user behaviour
  - Time-on-screen uses log-normal distribution (heavier right tail) — matches
    actual app session time distributions from analytics research
  - Session timestamps spread across a 30-day window with realistic hour-of-day
    weighting (peak usage 9am-10pm IST, low usage 1am-6am)
  - Per-user "patience" factor — naturally faster/slower users affect all nodes
  - Completion event timestamped correctly at end of journey
"""

import csv
import math
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

OUTPUT_PATH = Path(__file__).parent.parent / "data" / "superastro_analytics.csv"

# Node definitions: (event_name, node_id, median_time_seconds, log_sigma)
# Log-normal params: median = exp(mu), sigma set so P95 ≈ 3x median
NODES = [
    ("mobile_number_viewed",  "mobile_number",    8,  0.55),
    ("otp_viewed",            "otp_verify",        6,  0.45),
    ("name_viewed",           "name_input",        5,  0.45),
    ("gender_viewed",         "gender_select",     3,  0.40),
    ("marital_viewed",        "marital_status",    4,  0.40),
    ("dob_viewed",            "dob_picker",       14,  0.65),  # high variance — some need to look up DOB
    ("time_viewed",           "time_of_birth",    12,  0.70),  # high variance — many don't know birth time
    ("place_viewed",          "place_of_birth",   10,  0.55),
    ("purpose_viewed",        "journey_purpose",   8,  0.50),
    ("chat_started",          "ai_chat",          22,  0.80),  # highest variance — some read deeply
]

# Real drop-off counts from the actual SuperAstro funnel
# Total: 94 reach app (100 - 6 who bounce on the pre-app video ad)
# Drops: 8 + 1 + 2 + 1 + 2 + 3 + 2 + 3 + 4 + 6 = 32 drops → 62 completions
REAL_DROPS = {
    "mobile_number":   8,
    "otp_verify":      1,
    "name_input":      2,
    "gender_select":   1,
    "marital_status":  2,
    "dob_picker":      3,
    "time_of_birth":   2,
    "place_of_birth":  3,
    "journey_purpose": 4,
    "ai_chat":         6,
}

TOTAL_USERS = 94

# Hour-of-day weights for session start time (IST) — realistic app usage pattern
# Peak: 9-11am, 7-10pm; Low: 2-5am
HOUR_WEIGHTS = [
    0.5, 0.3, 0.2, 0.15, 0.15, 0.2,   # 0-5am
    0.4, 0.6, 0.8, 1.2, 1.3, 1.1,     # 6-11am
    0.9, 0.8, 0.7, 0.7, 0.8, 1.0,     # noon-5pm
    1.1, 1.3, 1.4, 1.3, 1.1, 0.8,     # 6-11pm
]


def _lognormal_time(median_seconds: float, sigma: float, patience: float) -> int:
    """
    Sample time-on-screen from a log-normal distribution.
    patience: per-user multiplier (0.7 = fast user, 1.4 = slow/thorough user)
    """
    mu = math.log(median_seconds * patience)
    t = random.lognormvariate(mu, sigma)
    return max(1, int(t))


def _weighted_hour() -> int:
    """Sample hour of day using realistic usage weights."""
    return random.choices(range(24), weights=HOUR_WEIGHTS, k=1)[0]


def generate_sessions():
    random.seed(42)
    rows = []
    base_date = datetime(2026, 3, 1)

    # Build stochastic drop assignment:
    # Assign each user a drop node probabilistically, matching REAL_DROPS counts exactly.
    # Shuffle so drop assignments are spread across users (not front-loaded).
    node_order = [n[1] for n in NODES]
    drop_assignments: dict[int, str] = {}

    pool = []
    for node_id, count in REAL_DROPS.items():
        pool.extend([node_id] * count)
    # Remaining users complete
    completers_count = TOTAL_USERS - len(pool)
    pool.extend([None] * completers_count)
    random.shuffle(pool)

    for uid, drop_node in enumerate(pool):
        drop_assignments[uid] = drop_node  # None = completes

    for uid in range(TOTAL_USERS):
        session_id = f"sess_{uid:04d}"
        user_id = f"sa_user_{uid:04d}"
        drop_node = drop_assignments[uid]

        # Per-user patience factor — affects time on every screen
        patience = random.lognormvariate(0, 0.25)  # median=1, ~80% in [0.7, 1.45]
        patience = max(0.5, min(2.5, patience))

        # Session start: random day in March 2026, realistic hour
        day_offset = random.randint(0, 29)
        hour = _weighted_hour()
        minute = random.randint(0, 59)
        second = random.randint(0, 59)
        t = base_date + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)

        for event_name, node_id, median_t, sigma in NODES:
            time_spent = _lognormal_time(median_t, sigma, patience)

            rows.append({
                "event":              event_name,
                "distinct_id":        user_id,
                "time":               t.strftime("%Y-%m-%d %H:%M:%S"),
                "session_id":         session_id,
                "time_spent_seconds": time_spent,
            })
            t += timedelta(seconds=time_spent)

            if drop_node == node_id:
                break  # user dropped here

        # Completion event
        if drop_node is None:
            rows.append({
                "event":              "onboarding_complete",
                "distinct_id":        user_id,
                "time":               t.strftime("%Y-%m-%d %H:%M:%S"),
                "session_id":         session_id,
                "time_spent_seconds": 0,
            })

    return rows


def main():
    rows = generate_sessions()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["event", "distinct_id", "time", "session_id", "time_spent_seconds"]
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    from collections import Counter
    event_counts = Counter(r["event"] for r in rows)

    print(f"Written {len(rows)} events for {TOTAL_USERS} users → {OUTPUT_PATH}")
    print()
    print(f"{'Event':<30}  {'Count':>5}  {'Funnel %':>8}")
    print("-" * 50)
    first_count = None
    for event_name, node_id, _, _ in NODES:
        count = event_counts[event_name]
        if first_count is None:
            first_count = count
        print(f"  {event_name:<28}  {count:>5}  {count / TOTAL_USERS * 100:>7.1f}%")
    compl = event_counts["onboarding_complete"]
    print(f"  {'onboarding_complete':<28}  {compl:>5}  {compl / TOTAL_USERS * 100:>7.1f}%")
    print()
    print(f"Expected completions: 62 (65.9%)  →  Actual: {compl} ({compl / TOTAL_USERS * 100:.1f}%)")

    # Verify time-on-screen distributions
    import statistics
    from collections import defaultdict
    times_by_node: dict = defaultdict(list)
    for r in rows:
        if r["event"] != "onboarding_complete" and r["time_spent_seconds"] > 0:
            times_by_node[r["event"]].append(int(r["time_spent_seconds"]))

    print()
    print(f"{'Node':<30}  {'Median':>6}  {'p25':>4}  {'p75':>4}  {'p95':>4}  {'Max':>5}")
    print("-" * 62)
    for event_name, node_id, target_median, _ in NODES:
        ts = sorted(times_by_node[event_name])
        if not ts:
            continue
        n = len(ts)
        p25  = ts[int(n * 0.25)]
        med  = ts[int(n * 0.50)]
        p75  = ts[int(n * 0.75)]
        p95  = ts[int(n * 0.95)]
        print(f"  {event_name:<28}  {med:>6}  {p25:>4}  {p75:>4}  {p95:>4}  {max(ts):>5}")


if __name__ == "__main__":
    main()
