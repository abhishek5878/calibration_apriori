"""
Unit tests for dispatch_simulations (LangGraph fan-out edge).

Node: dispatch_simulations
Role: Pure function — converts SimulationState.personas into List[Send],
      one Send per persona pointing at the "simulate_persona" node.

Input shape:
    state["personas"]           — list of EnrichedPersona dicts
    state["flow"]               — DAGFlow
    state["simulation_id"]      — str
    state["simulation_intent"]  — Optional[Dict]
    state["calibration_params"] — Optional[Dict]  # forwarded unchanged to each Send

Output shape:
    List[Send], each with:
        node = "simulate_persona"
        data = {
            "persona": <dict>,
            "flow": <DAGFlow>,
            "simulation_id": <str>,
            "simulation_intent": <Optional[Dict]>,
            "calibration_params": <Optional[Dict]>,
        }

Test variants:
    1. Empty persona list → 0 Sends
    2. Single persona, no simulation_intent → 1 Send, intent=None, calibration_params=None
    3. Three personas with simulation_intent → 3 Sends, intent propagated to all
    4. calibration_params set → forwarded to all Sends unchanged
"""

import pytest
from langgraph.types import Send

from src.core.langgraph_orchestrator import dispatch_simulations
from tests.conftest import (
    make_linear_dag_flow,
    make_persona_dict,
    PERSONA_HIGH_LITERACY,
    PERSONA_LOW_LITERACY,
    PERSONA_MID_TIER,
)


# ---------------------------------------------------------------------------
# Variant 1: Empty persona list
# ---------------------------------------------------------------------------

def test_dispatch_empty_personas():
    """Zero personas → zero Sends; graph fan-out produces nothing."""
    flow = make_linear_dag_flow()
    state = {
        "simulation_id": "sim-empty",
        "flow": flow,
        "target_group": "test group",
        "num_personas": 0,
        "max_concurrent": 3,
        "expected_completion_rate_pct": None,
        "simulation_intent": None,
        "personas": [],
        "journey_results": [],
        "drop_off_analysis": {},
        "insights": {},
    }

    sends = dispatch_simulations(state)

    assert sends == []
    assert isinstance(sends, list)


# ---------------------------------------------------------------------------
# Variant 2: Single persona, no simulation_intent
# ---------------------------------------------------------------------------

def test_dispatch_single_persona_no_intent():
    """One persona → one Send with correct node + data structure, intent=None."""
    flow = make_linear_dag_flow()
    persona = PERSONA_HIGH_LITERACY
    state = {
        "simulation_id": "sim-001",
        "flow": flow,
        "target_group": "urban tech worker",
        "num_personas": 1,
        "max_concurrent": 3,
        "expected_completion_rate_pct": None,
        "simulation_intent": None,
        "personas": [persona],
        "journey_results": [],
        "drop_off_analysis": {},
        "insights": {},
    }

    sends = dispatch_simulations(state)

    # Shape
    assert len(sends) == 1
    s = sends[0]
    assert isinstance(s, Send)

    # Node target
    assert s.node == "simulate_persona"

    # Data payload matches PersonaSimState shape
    assert s.arg["persona"] is persona
    assert s.arg["flow"] is flow
    assert s.arg["simulation_id"] == "sim-001"
    assert s.arg["simulation_intent"] is None
    assert s.arg["calibration_params"] is None


# ---------------------------------------------------------------------------
# Variant 3: Three diverse personas with simulation_intent
# ---------------------------------------------------------------------------

def test_dispatch_three_personas_with_intent():
    """Three personas → three Sends; simulation_intent propagated to each."""
    flow = make_linear_dag_flow()
    personas = [PERSONA_HIGH_LITERACY, PERSONA_LOW_LITERACY, PERSONA_MID_TIER]
    intent = {
        "intent_narrative": "Test Gold plan conversion for HR enrollment",
        "channel": "direct",
        "urgency_level": "high",
    }
    state = {
        "simulation_id": "sim-003",
        "flow": flow,
        "target_group": "mixed target group",
        "num_personas": 3,
        "max_concurrent": 2,
        "expected_completion_rate_pct": 45.0,
        "simulation_intent": intent,
        "personas": personas,
        "journey_results": [],
        "drop_off_analysis": {},
        "insights": {},
    }

    sends = dispatch_simulations(state)

    assert len(sends) == 3

    for i, s in enumerate(sends):
        assert isinstance(s, Send)
        assert s.node == "simulate_persona"

        # Each Send gets its own persona but shared flow + intent
        assert s.arg["persona"] is personas[i]
        assert s.arg["flow"] is flow
        assert s.arg["simulation_id"] == "sim-003"
        assert s.arg["simulation_intent"] is intent
        assert s.arg["calibration_params"] is None

    # Personas are distinct objects
    uuids = [s.arg["persona"]["uuid"] for s in sends]
    assert len(set(uuids)) == 3, "All three personas should be distinct"


# ---------------------------------------------------------------------------
# Variant 4: calibration_params forwarded to all Sends
# ---------------------------------------------------------------------------

def test_dispatch_forwards_calibration_params_to_all_sends():
    """calibration_params in SimulationState is forwarded unchanged to every Send."""
    flow = make_linear_dag_flow()
    personas = [PERSONA_HIGH_LITERACY, PERSONA_MID_TIER]
    calib = {
        "scoring_anchor_offsets": {
            "plan_selection": {"trust_offset": -1.2, "value_offset": -0.8, "clarity_offset": -0.3}
        },
        "emotion_context_hints": {},
        "completion_rate_target": 40.0,
        "persona_mix_hint": "skew pragmatic",
        "tribe_score_overrides": {},
    }
    state = {
        "simulation_id": "sim-calib",
        "flow": flow,
        "target_group": "urban fintech users",
        "num_personas": 2,
        "max_concurrent": 2,
        "expected_completion_rate_pct": 40.0,
        "simulation_intent": None,
        "calibration_params": calib,
        "personas": personas,
        "journey_results": [],
        "drop_off_analysis": {},
        "insights": {},
    }

    sends = dispatch_simulations(state)

    assert len(sends) == 2
    for s in sends:
        # Every Send should carry the same calibration_params reference
        assert s.arg["calibration_params"] is calib
        # Node target is unchanged
        assert s.node == "simulate_persona"
