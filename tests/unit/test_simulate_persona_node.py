"""
Unit tests for simulate_persona LangGraph node.

Node: simulate_persona
Role: Run one persona through the full DAG via DAGFlowSimulator.simulate_journey().
      Attach lightweight persona summary. Return single-item journey_results list.

Input shape (PersonaSimState):
    {
        "persona": <EnrichedPersona dict>,
        "flow": <DAGFlow>,
        "simulation_id": str,
        "simulation_intent": Optional[Dict],
        "calibration_params": Optional[Dict],  # scoring_anchor_offsets etc.
    }

Output shape:
    {
        "journey_results": [
            {
                "persona_uuid": str,
                "flow_id": str,
                "path_taken": [str, ...],
                "completed_flow": bool,
                "dropped_off_at_node": Optional[str],
                "drop_off_reason": Optional[str],
                "total_time_seconds": int,
                "key_selections": dict,
                "final_price_inr": Optional[str],
                "overall_monologue": str,
                "metadata": dict,
                "decisions": [...],
                "persona": {
                    "occupation": str,
                    "age": int,
                    "zone": str,
                    "digital_literacy": int,
                    "monthly_income_inr": int,
                    "behavioral_archetype": str,
                    "employer_type": str,
                    "purchasing_power_tier": str,
                }
            }
        ]
    }

Test variants:
    1. Completed journey → journey_results[0].completed_flow == True, persona summary attached
    2. Dropped journey → completed_flow == False, dropped_off_at_node set
    3. Partial persona dict (missing fields) → persona summary uses defaults gracefully
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.core.dag_flow import DAGJourneyResult, DAGStepDecision
from src.core.langgraph_orchestrator import simulate_persona
from tests.conftest import (
    PERSONA_HIGH_LITERACY,
    PERSONA_LOW_LITERACY,
    PERSONA_MID_TIER,
    make_completed_journey_dict,
    make_dropped_journey_dict,
    make_linear_dag_flow,
    make_branching_dag_flow,
    make_step_decision,
)


# ---------------------------------------------------------------------------
# Helpers: build DAGJourneyResult objects (what simulate_journey returns)
# ---------------------------------------------------------------------------

def _make_dag_journey_result(
    persona_uuid: str = "test-uuid",
    completed: bool = True,
    dropped_at: str = None,
    drop_reason: str = None,
    plan: str = "Gold",
    flow_id: str = "test_flow",
) -> DAGJourneyResult:
    decisions = [
        make_step_decision(
            persona_uuid=persona_uuid,
            node_id="welcome",
            view_name="Welcome Screen",
            node_type="LINEAR",
            selected_choice="CONTINUE",
            decision_outcome="CONTINUE",
            next_node_id="plan_selection",
        ),
    ]
    if completed:
        decisions.append(
            make_step_decision(
                persona_uuid=persona_uuid,
                node_id="plan_selection",
                view_name="Plan Selection",
                node_type="BRANCH",
                selected_choice=plan,
                decision_outcome=f"BRANCH:{plan}",
                next_node_id="checkout",
            )
        )
        decisions.append(
            make_step_decision(
                persona_uuid=persona_uuid,
                node_id="checkout",
                view_name="Checkout",
                node_type="TERMINAL",
                selected_choice="COMPLETE",
                decision_outcome="COMPLETE",
                next_node_id=None,
            )
        )
    else:
        decisions.append(
            make_step_decision(
                persona_uuid=persona_uuid,
                node_id=dropped_at or "plan_selection",
                view_name="Plan Selection",
                node_type="BRANCH",
                selected_choice="DROP_OFF",
                decision_outcome="DROP_OFF",
                next_node_id=None,
                drop_off_reason=drop_reason or "Too expensive",
                trust_score=4,
                value_perception_score=3,
            )
        )

    return DAGJourneyResult(
        persona_uuid=persona_uuid,
        flow_id=flow_id,
        path_taken=["welcome", "plan_selection"] + (["checkout"] if completed else []),
        completed_flow=completed,
        dropped_off_at_node=dropped_at if not completed else None,
        drop_off_reason=drop_reason if not completed else None,
        decisions=decisions,
        total_time_seconds=120 if completed else 60,
        key_selections={"plan": plan, "enrollment": "COMPLETED"} if completed else {},
        final_price_inr="₹19,894" if completed and plan == "Gold" else None,
        overall_monologue=f"Journey narrative for {persona_uuid[:8]}",
        metadata={},
    )


# ---------------------------------------------------------------------------
# Variant 1: Completed journey
# ---------------------------------------------------------------------------

class TestSimulatePersonaCompleted:
    async def test_returns_journey_results_list(self):
        flow = make_linear_dag_flow()
        persona = PERSONA_HIGH_LITERACY
        journey = _make_dag_journey_result(
            persona_uuid=persona["uuid"], completed=True, plan="Gold"
        )

        mock_sim = AsyncMock()
        mock_sim.simulate_journey = AsyncMock(return_value=journey)

        with patch(
            "src.core.langgraph_orchestrator.DAGFlowSimulator",
            return_value=mock_sim,
        ):
            state = {
                "persona": persona,
                "flow": flow,
                "simulation_id": "sim-001",
                "simulation_intent": None,
            }
            output = await simulate_persona(state)

        assert "journey_results" in output
        assert isinstance(output["journey_results"], list)
        assert len(output["journey_results"]) == 1

    async def test_completed_flow_true(self):
        flow = make_linear_dag_flow()
        persona = PERSONA_HIGH_LITERACY
        journey = _make_dag_journey_result(
            persona_uuid=persona["uuid"], completed=True, plan="Gold"
        )

        mock_sim = AsyncMock()
        mock_sim.simulate_journey = AsyncMock(return_value=journey)

        with patch(
            "src.core.langgraph_orchestrator.DAGFlowSimulator",
            return_value=mock_sim,
        ):
            state = {"persona": persona, "flow": flow, "simulation_id": "s1", "simulation_intent": None}
            output = await simulate_persona(state)

        r = output["journey_results"][0]
        assert r["completed_flow"] is True
        assert r["dropped_off_at_node"] is None

    async def test_persona_summary_attached_with_correct_fields(self):
        flow = make_linear_dag_flow()
        persona = PERSONA_HIGH_LITERACY
        journey = _make_dag_journey_result(
            persona_uuid=persona["uuid"], completed=True
        )

        mock_sim = AsyncMock()
        mock_sim.simulate_journey = AsyncMock(return_value=journey)

        with patch(
            "src.core.langgraph_orchestrator.DAGFlowSimulator",
            return_value=mock_sim,
        ):
            state = {"persona": persona, "flow": flow, "simulation_id": "s1", "simulation_intent": None}
            output = await simulate_persona(state)

        psummary = output["journey_results"][0]["persona"]
        required_keys = {
            "occupation", "age", "zone", "digital_literacy",
            "monthly_income_inr", "behavioral_archetype",
            "employer_type", "purchasing_power_tier",
        }
        assert required_keys.issubset(set(psummary.keys()))
        assert psummary["occupation"] == persona["occupation"]
        assert psummary["digital_literacy"] == persona["digital_literacy"]

    async def test_simulate_journey_called_with_simulation_intent(self):
        flow = make_branching_dag_flow()
        persona = PERSONA_MID_TIER
        journey = _make_dag_journey_result(persona_uuid=persona["uuid"], completed=True)
        intent = {"intent_narrative": "Test Gold conversion", "channel": "direct"}

        mock_sim = AsyncMock()
        mock_sim.simulate_journey = AsyncMock(return_value=journey)

        with patch(
            "src.core.langgraph_orchestrator.DAGFlowSimulator",
            return_value=mock_sim,
        ):
            state = {
                "persona": persona,
                "flow": flow,
                "simulation_id": "s2",
                "simulation_intent": intent,
            }
            await simulate_persona(state)

        mock_sim.simulate_journey.assert_called_once_with(
            persona, flow, simulation_intent=intent, calibration_params=None
        )


# ---------------------------------------------------------------------------
# Variant 2: Dropped journey
# ---------------------------------------------------------------------------

class TestSimulatePersonaDropped:
    async def test_completed_flow_false(self):
        flow = make_linear_dag_flow()
        persona = PERSONA_LOW_LITERACY
        journey = _make_dag_journey_result(
            persona_uuid=persona["uuid"],
            completed=False,
            dropped_at="plan_selection",
            drop_reason="Monthly EMI feels too high.",
        )

        mock_sim = AsyncMock()
        mock_sim.simulate_journey = AsyncMock(return_value=journey)

        with patch(
            "src.core.langgraph_orchestrator.DAGFlowSimulator",
            return_value=mock_sim,
        ):
            state = {"persona": persona, "flow": flow, "simulation_id": "s3", "simulation_intent": None}
            output = await simulate_persona(state)

        r = output["journey_results"][0]
        assert r["completed_flow"] is False
        assert r["dropped_off_at_node"] == "plan_selection"
        assert r["drop_off_reason"] == "Monthly EMI feels too high."

    async def test_decisions_list_present(self):
        flow = make_linear_dag_flow()
        persona = PERSONA_LOW_LITERACY
        journey = _make_dag_journey_result(
            persona_uuid=persona["uuid"], completed=False, dropped_at="plan_selection"
        )

        mock_sim = AsyncMock()
        mock_sim.simulate_journey = AsyncMock(return_value=journey)

        with patch(
            "src.core.langgraph_orchestrator.DAGFlowSimulator",
            return_value=mock_sim,
        ):
            state = {"persona": persona, "flow": flow, "simulation_id": "s4", "simulation_intent": None}
            output = await simulate_persona(state)

        r = output["journey_results"][0]
        assert "decisions" in r
        assert len(r["decisions"]) >= 1

    async def test_persona_summary_attached_even_on_drop(self):
        flow = make_linear_dag_flow()
        persona = PERSONA_LOW_LITERACY
        journey = _make_dag_journey_result(
            persona_uuid=persona["uuid"], completed=False, dropped_at="plan_selection"
        )

        mock_sim = AsyncMock()
        mock_sim.simulate_journey = AsyncMock(return_value=journey)

        with patch(
            "src.core.langgraph_orchestrator.DAGFlowSimulator",
            return_value=mock_sim,
        ):
            state = {"persona": persona, "flow": flow, "simulation_id": "s5", "simulation_intent": None}
            output = await simulate_persona(state)

        psummary = output["journey_results"][0]["persona"]
        assert psummary["occupation"] == persona["occupation"]


# ---------------------------------------------------------------------------
# Variant 3: Sparse persona dict (missing enriched fields)
# ---------------------------------------------------------------------------

class TestSimulatePersonaSparseDicts:
    async def test_sparse_persona_defaults_used_for_summary(self):
        """Persona dict missing enriched fields → defaults (0, '', '') used."""
        flow = make_linear_dag_flow()
        sparse_persona = {
            "uuid": "sparse-uuid-001",
            "occupation": "Unknown",
            # age, zone, digital_literacy, etc. are missing
        }
        journey = _make_dag_journey_result(
            persona_uuid="sparse-uuid-001", completed=True
        )

        mock_sim = AsyncMock()
        mock_sim.simulate_journey = AsyncMock(return_value=journey)

        with patch(
            "src.core.langgraph_orchestrator.DAGFlowSimulator",
            return_value=mock_sim,
        ):
            state = {
                "persona": sparse_persona,
                "flow": flow,
                "simulation_id": "s6",
                "simulation_intent": None,
            }
            output = await simulate_persona(state)

        r = output["journey_results"][0]
        psummary = r["persona"]
        # Defaults should be used (no KeyError)
        assert psummary["age"] == 0
        assert psummary["digital_literacy"] == 5
        assert psummary["monthly_income_inr"] == 0
        assert psummary["zone"] == ""

    async def test_journey_results_always_single_item_list(self):
        """Output must always be a 1-item list regardless of journey outcome."""
        flow = make_linear_dag_flow()

        for completed in [True, False]:
            persona = {"uuid": f"mini-{completed}", "occupation": "Tester"}
            journey = _make_dag_journey_result(
                persona_uuid=persona["uuid"],
                completed=completed,
                dropped_at="welcome" if not completed else None,
            )

            mock_sim = AsyncMock()
            mock_sim.simulate_journey = AsyncMock(return_value=journey)

            with patch(
                "src.core.langgraph_orchestrator.DAGFlowSimulator",
                return_value=mock_sim,
            ):
                state = {
                    "persona": persona,
                    "flow": flow,
                    "simulation_id": "s7",
                    "simulation_intent": None,
                }
                output = await simulate_persona(state)

            assert isinstance(output["journey_results"], list)
            assert len(output["journey_results"]) == 1


# ---------------------------------------------------------------------------
# Variant 4: calibration_params passthrough
# ---------------------------------------------------------------------------

class TestCalibrationParamsPassthrough:
    """calibration_params in PersonaSimState is forwarded to simulate_journey."""

    async def test_calibration_params_forwarded_when_present(self):
        """calibration_params dict → passed through to simulate_journey as kwarg."""
        flow = make_linear_dag_flow()
        persona = PERSONA_HIGH_LITERACY
        journey = _make_dag_journey_result(persona_uuid=persona["uuid"], completed=True)
        calib = {
            "scoring_anchor_offsets": {
                "welcome": {"trust_offset": -1.5, "value_offset": -1.0, "clarity_offset": -0.5}
            },
            "emotion_context_hints": {},
            "completion_rate_target": None,
            "persona_mix_hint": None,
            "tribe_score_overrides": {},
        }

        mock_sim = AsyncMock()
        mock_sim.simulate_journey = AsyncMock(return_value=journey)

        with patch(
            "src.core.langgraph_orchestrator.DAGFlowSimulator",
            return_value=mock_sim,
        ):
            state = {
                "persona": persona,
                "flow": flow,
                "simulation_id": "s-calib-1",
                "simulation_intent": None,
                "calibration_params": calib,
            }
            await simulate_persona(state)

        mock_sim.simulate_journey.assert_called_once_with(
            persona, flow, simulation_intent=None, calibration_params=calib
        )

    async def test_calibration_params_none_when_absent(self):
        """calibration_params absent from state → simulate_journey receives None."""
        flow = make_linear_dag_flow()
        persona = PERSONA_MID_TIER
        journey = _make_dag_journey_result(persona_uuid=persona["uuid"], completed=False)

        mock_sim = AsyncMock()
        mock_sim.simulate_journey = AsyncMock(return_value=journey)

        with patch(
            "src.core.langgraph_orchestrator.DAGFlowSimulator",
            return_value=mock_sim,
        ):
            state = {
                "persona": persona,
                "flow": flow,
                "simulation_id": "s-calib-2",
                "simulation_intent": None,
                # calibration_params deliberately omitted
            }
            await simulate_persona(state)

        _, kwargs = mock_sim.simulate_journey.call_args
        assert kwargs.get("calibration_params") is None

    async def test_journey_result_unaffected_by_calibration_key(self):
        """Presence of calibration_params in state does not break journey result shape."""
        flow = make_linear_dag_flow()
        persona = PERSONA_LOW_LITERACY
        journey = _make_dag_journey_result(
            persona_uuid=persona["uuid"], completed=False, dropped_at="welcome"
        )
        calib = {"scoring_anchor_offsets": {}, "emotion_context_hints": {}}

        mock_sim = AsyncMock()
        mock_sim.simulate_journey = AsyncMock(return_value=journey)

        with patch(
            "src.core.langgraph_orchestrator.DAGFlowSimulator",
            return_value=mock_sim,
        ):
            state = {
                "persona": persona,
                "flow": flow,
                "simulation_id": "s-calib-3",
                "simulation_intent": None,
                "calibration_params": calib,
            }
            output = await simulate_persona(state)

        r = output["journey_results"][0]
        assert r["completed_flow"] is False
        assert r["dropped_off_at_node"] == "welcome"
        assert "persona" in r
