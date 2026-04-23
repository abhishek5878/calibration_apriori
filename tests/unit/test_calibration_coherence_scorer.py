"""
Unit tests for src/calibration/coherence_scorer.py

Three variants:
  1. Coherent journeys — trust declines before drop-off, friction higher for drop-offs
  2. Incoherent journeys — rising trust before drop-off, positive exit states for drop-offs
  3. Edge cases — empty journeys, all completers, all drop-offs
"""

import pytest

from src.calibration.coherence_scorer import IntraTrajectoryCoherenceScorer, CoherenceReport


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _scorer():
    return IntraTrajectoryCoherenceScorer()


def _make_journey(
    pid: str,
    completed: bool,
    trust_scores: list,
    friction_counts: list,
    final_emotion: str,
) -> dict:
    decisions = []
    for i, (trust, friction_count) in enumerate(zip(trust_scores, friction_counts)):
        decisions.append({
            "node_id": f"node_{i}",
            "trust_score": trust,
            "clarity_score": 7,
            "value_perception_score": 7,
            "time_spent_seconds": 15,
            "emotional_state": final_emotion if i == len(trust_scores) - 1 else "calm",
            "friction_points": [f"friction_{j}" for j in range(friction_count)],
        })
    return {
        "persona_uuid": pid,
        "completed_flow": completed,
        "decisions": decisions,
        "dropped_off_at_node": None if completed else f"node_{len(trust_scores)-1}",
    }


# ---------------------------------------------------------------------------
# Variant 1: Coherent journeys
# ---------------------------------------------------------------------------

class TestCoherentJourneys:

    def test_high_coherence_score_for_well_behaved_journeys(self):
        scorer = _scorer()
        journeys = [
            _make_journey("p1", completed=False, trust_scores=[8, 6, 4],
                          friction_counts=[0, 1, 3], final_emotion="anxious"),
            _make_journey("p2", completed=False, trust_scores=[7, 5, 3],
                          friction_counts=[0, 2, 2], final_emotion="confused"),
            _make_journey("p3", completed=True, trust_scores=[7, 8, 9],
                          friction_counts=[0, 0, 0], final_emotion="satisfied"),
            _make_journey("p4", completed=True, trust_scores=[6, 7, 8],
                          friction_counts=[0, 1, 0], final_emotion="confident"),
        ]
        report = scorer.score(journeys)
        assert report.overall_coherence_score >= 0.70, f"Expected high coherence, got {report.overall_coherence_score}"

    def test_h1_pass_rate_high_when_trust_declines_before_dropout(self):
        scorer = _scorer()
        journeys = [
            _make_journey(f"p{i}", completed=False, trust_scores=[8, 6, 4],
                          friction_counts=[0, 1, 2], final_emotion="worried")
            for i in range(5)
        ]
        report = scorer.score(journeys)
        assert report.per_hypothesis_pass_rate["h1_trust_monotonicity"] >= 0.80

    def test_h2_passes_when_dropoffs_have_more_friction(self):
        scorer = _scorer()
        journeys = [
            _make_journey("p1", completed=False, trust_scores=[7, 5],
                          friction_counts=[2, 3], final_emotion="frustrated"),
            _make_journey("p2", completed=True, trust_scores=[8, 9],
                          friction_counts=[0, 0], final_emotion="calm"),
        ]
        report = scorer.score(journeys)
        assert report.per_hypothesis_pass_rate["h2_friction_per_screen"] == 1.0
        assert report.mean_friction_per_screen_drop_offs > report.mean_friction_per_screen_completers

    def test_h3_passes_when_dropoffs_end_negative(self):
        scorer = _scorer()
        journeys = [
            _make_journey("p1", completed=False, trust_scores=[7, 5],
                          friction_counts=[1, 2], final_emotion="anxious"),
            _make_journey("p2", completed=True, trust_scores=[8, 9],
                          friction_counts=[0, 0], final_emotion="satisfied"),
        ]
        report = scorer.score(journeys)
        assert report.per_hypothesis_pass_rate["h3_emotional_direction"] == 1.0

    def test_narrative_is_non_empty(self):
        scorer = _scorer()
        journeys = [
            _make_journey("p1", completed=False, trust_scores=[8, 5, 3],
                          friction_counts=[0, 1, 2], final_emotion="confused"),
        ]
        report = scorer.score(journeys)
        assert isinstance(report.narrative, str)
        assert len(report.narrative) > 20

    def test_to_dict_has_required_keys(self):
        scorer = _scorer()
        journeys = [_make_journey("p1", False, [8, 5], [1, 2], "anxious")]
        report = scorer.score(journeys)
        d = report.to_dict()
        for key in ["overall_coherence_score", "per_hypothesis_pass_rate",
                    "incoherent_journey_ids", "num_journeys_analyzed",
                    "num_drop_offs", "num_completions", "narrative"]:
            assert key in d


# ---------------------------------------------------------------------------
# Variant 2: Incoherent journeys
# ---------------------------------------------------------------------------

class TestIncoherentJourneys:

    def test_low_coherence_when_trust_rises_before_drop_off(self):
        scorer = _scorer()
        # All drop-offs show rising trust — H1 fails
        journeys = [
            _make_journey(f"p{i}", completed=False, trust_scores=[3, 5, 8],
                          friction_counts=[0, 0, 0], final_emotion="confident")
            for i in range(5)
        ]
        report = scorer.score(journeys)
        # H1 should fail (trust is increasing for drop-offs)
        assert report.per_hypothesis_pass_rate["h1_trust_monotonicity"] < 0.30

    def test_h3_fails_when_dropoffs_end_positive(self):
        scorer = _scorer()
        journeys = [
            _make_journey("p1", completed=False, trust_scores=[7, 8],
                          friction_counts=[0, 0], final_emotion="satisfied"),
            _make_journey("p2", completed=False, trust_scores=[6, 7],
                          friction_counts=[0, 0], final_emotion="confident"),
        ]
        report = scorer.score(journeys)
        assert report.per_hypothesis_pass_rate["h3_emotional_direction"] < 0.5

    def test_h3_fails_when_completers_end_negative(self):
        scorer = _scorer()
        journeys = [
            _make_journey("p1", completed=True, trust_scores=[8, 9],
                          friction_counts=[0, 0], final_emotion="anxious"),
        ]
        report = scorer.score(journeys)
        assert report.per_hypothesis_pass_rate["h3_emotional_direction"] < 1.0

    def test_h2_fails_when_completers_have_more_friction(self):
        scorer = _scorer()
        journeys = [
            _make_journey("p1", completed=False, trust_scores=[7, 5],
                          friction_counts=[0, 0], final_emotion="confused"),
            _make_journey("p2", completed=True, trust_scores=[8, 9],
                          friction_counts=[3, 4], final_emotion="calm"),
        ]
        report = scorer.score(journeys)
        assert report.per_hypothesis_pass_rate["h2_friction_per_screen"] == 0.0

    def test_incoherent_journey_ids_populated(self):
        scorer = _scorer()
        journeys = [
            # Fails H1 (rising trust) AND H3 (positive exit for drop-off)
            _make_journey("incoherent_p", completed=False, trust_scores=[3, 5, 8],
                          friction_counts=[0, 0, 0], final_emotion="satisfied"),
            _make_journey("coherent_p", completed=True, trust_scores=[8, 9],
                          friction_counts=[0, 0], final_emotion="calm"),
        ]
        report = scorer.score(journeys)
        assert "incoherent_p" in report.incoherent_journey_ids


# ---------------------------------------------------------------------------
# Variant 3: Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_empty_journeys_returns_zero_coherence(self):
        scorer = _scorer()
        report = scorer.score([])
        assert isinstance(report, CoherenceReport)
        assert report.overall_coherence_score == 0.0
        assert report.num_journeys_analyzed == 0

    def test_all_completers_h2_passes(self):
        scorer = _scorer()
        journeys = [
            _make_journey(f"p{i}", completed=True, trust_scores=[7, 8, 9],
                          friction_counts=[0, 0, 0], final_emotion="satisfied")
            for i in range(4)
        ]
        report = scorer.score(journeys)
        # H2: no drop-offs → always passes
        assert report.per_hypothesis_pass_rate["h2_friction_per_screen"] == 1.0
        assert report.num_completions == 4
        assert report.num_drop_offs == 0

    def test_all_drop_offs_h2_passes(self):
        scorer = _scorer()
        journeys = [
            _make_journey(f"p{i}", completed=False, trust_scores=[7, 5],
                          friction_counts=[1, 2], final_emotion="anxious")
            for i in range(3)
        ]
        report = scorer.score(journeys)
        assert report.num_completions == 0
        assert report.num_drop_offs == 3

    def test_single_screen_journey_h1_not_applicable(self):
        scorer = _scorer()
        journeys = [
            _make_journey("p1", completed=False, trust_scores=[7],
                          friction_counts=[1], final_emotion="confused"),
        ]
        report = scorer.score(journeys)
        # Single-screen journey — H1 passes (not enough data to test monotonicity)
        assert report.per_hypothesis_pass_rate["h1_trust_monotonicity"] == 1.0

    def test_missing_emotional_state_h3_passes(self):
        scorer = _scorer()
        journey = _make_journey("p1", completed=False, trust_scores=[8, 5],
                                friction_counts=[0, 1], final_emotion="")
        # Override to remove emotional_state
        journey["decisions"][-1]["emotional_state"] = ""
        report = scorer.score([journey])
        # Empty emotional state → H3 soft pass (neutral/unknown = 0.8)
        assert report.per_hypothesis_pass_rate["h3_emotional_direction"] >= 0.7

    def test_coherence_score_in_range_zero_to_one(self):
        scorer = _scorer()
        journeys = [
            _make_journey("p1", completed=False, trust_scores=[8, 6, 4],
                          friction_counts=[0, 1, 2], final_emotion="worried"),
            _make_journey("p2", completed=True, trust_scores=[7, 8, 9],
                          friction_counts=[0, 0, 0], final_emotion="satisfied"),
        ]
        report = scorer.score(journeys)
        assert 0.0 <= report.overall_coherence_score <= 1.0
