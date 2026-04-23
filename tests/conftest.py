"""
Shared test fixtures for Apriori backend tests.

Provides:
  - Minimal DAGFlow factories (3-node linear, 4-node branching, single-node)
  - Sample EnrichedPersona dicts (high-literacy urban, low-literacy rural, mid-tier)
  - Journey result builders (completed, dropped, error)
  - Mock LLM response helpers
"""

import sys
import uuid
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

# ---------------------------------------------------------------------------
# Module-level stubs for heavy optional dependencies.
# These must be installed BEFORE any test module imports src.core.* so that
# module-level imports in loader.py / embedding_index.py don't fail in test
# environments where duckdb / faiss / sentence-transformers aren't installed.
# ---------------------------------------------------------------------------
if "duckdb" not in sys.modules:
    sys.modules["duckdb"] = MagicMock()
if "src.data.embedding_index" not in sys.modules:
    _emb_stub = MagicMock()
    _emb_stub.persona_embedding_index = MagicMock()
    _emb_stub.persona_embedding_index_us = MagicMock()
    sys.modules["src.data.embedding_index"] = _emb_stub

from src.core.dag_flow import (
    DAGChoice,
    DAGFlow,
    DAGJourneyResult,
    DAGNode,
    DAGStepDecision,
)


# ---------------------------------------------------------------------------
# DAGFlow factories
# ---------------------------------------------------------------------------

def make_linear_dag_flow(flow_id: str = "test_flow_linear") -> DAGFlow:
    """Minimal 3-node linear flow: welcome → plan_selection → checkout."""
    nodes = {
        "welcome": DAGNode(
            node_id="welcome",
            image_path="nonexistent/welcome.png",
            view_name="Welcome Screen",
            step_type="MANDATORY",
            node_type="LINEAR",
            choices=[
                DAGChoice(label="CONTINUE", next_node_id="plan_selection"),
                DAGChoice(label="DROP_OFF", next_node_id=None),
            ],
            context_hint="Welcome to the product.",
        ),
        "plan_selection": DAGNode(
            node_id="plan_selection",
            image_path="nonexistent/plan.png",
            view_name="Plan Selection",
            step_type="MANDATORY",
            node_type="BRANCH",
            choices=[
                DAGChoice(label="Base", next_node_id="checkout", description="Base plan ₹5,000/yr"),
                DAGChoice(label="Gold", next_node_id="checkout", description="Gold plan ₹19,894/yr"),
                DAGChoice(label="DROP_OFF", next_node_id=None),
            ],
            context_hint="Choose your health plan.",
        ),
        "checkout": DAGNode(
            node_id="checkout",
            image_path="nonexistent/checkout.png",
            view_name="Checkout",
            step_type="MANDATORY",
            node_type="TERMINAL",
            choices=[
                DAGChoice(label="COMPLETE", next_node_id=None),
                DAGChoice(label="DROP_OFF", next_node_id=None),
            ],
            context_hint="Final checkout screen.",
        ),
    }
    return DAGFlow(
        flow_id=flow_id,
        flow_name="Test Health Flow",
        start_node_id="welcome",
        nodes=nodes,
    )


def make_branching_dag_flow(flow_id: str = "test_flow_branch") -> DAGFlow:
    """4-node flow with an optional addon junction."""
    nodes = {
        "welcome": DAGNode(
            node_id="welcome",
            image_path="nonexistent/welcome.png",
            view_name="Welcome Screen",
            step_type="MANDATORY",
            node_type="LINEAR",
            choices=[
                DAGChoice(label="CONTINUE", next_node_id="plan_selection"),
                DAGChoice(label="DROP_OFF", next_node_id=None),
            ],
        ),
        "plan_selection": DAGNode(
            node_id="plan_selection",
            image_path="nonexistent/plan.png",
            view_name="Plan Selection",
            step_type="MANDATORY",
            node_type="BRANCH",
            choices=[
                DAGChoice(label="Gold", next_node_id="addons", description="Gold plan ₹19,894/yr"),
                DAGChoice(label="Base", next_node_id="addons", description="Base plan ₹5,000/yr"),
                DAGChoice(label="DROP_OFF", next_node_id=None),
            ],
        ),
        "addons": DAGNode(
            node_id="addons",
            image_path="nonexistent/addons.png",
            view_name="Add-ons",
            step_type="OPTIONAL",
            node_type="OPTIONAL_JUNCTION",
            choices=[
                DAGChoice(label="ADD_CULT", next_node_id="checkout", description="Cult Elite wellness add-on"),
                DAGChoice(label="SKIP", next_node_id="checkout"),
            ],
        ),
        "checkout": DAGNode(
            node_id="checkout",
            image_path="nonexistent/checkout.png",
            view_name="Checkout",
            step_type="MANDATORY",
            node_type="TERMINAL",
            choices=[
                DAGChoice(label="COMPLETE", next_node_id=None),
                DAGChoice(label="DROP_OFF", next_node_id=None),
            ],
        ),
    }
    return DAGFlow(
        flow_id=flow_id,
        flow_name="Test Branching Health Flow",
        start_node_id="welcome",
        nodes=nodes,
    )


def make_single_node_dag_flow(flow_id: str = "test_flow_single") -> DAGFlow:
    """Single terminal node — simplest possible flow."""
    nodes = {
        "checkout": DAGNode(
            node_id="checkout",
            image_path="nonexistent/checkout.png",
            view_name="Checkout",
            step_type="MANDATORY",
            node_type="TERMINAL",
            choices=[
                DAGChoice(label="COMPLETE", next_node_id=None),
                DAGChoice(label="DROP_OFF", next_node_id=None),
            ],
        ),
    }
    return DAGFlow(
        flow_id=flow_id,
        flow_name="Single Node Flow",
        start_node_id="checkout",
        nodes=nodes,
    )


# ---------------------------------------------------------------------------
# Persona factories
# ---------------------------------------------------------------------------

def make_persona_dict(
    uuid_val: Optional[str] = None,
    occupation: str = "Software Engineer",
    age: int = 28,
    zone: str = "Urban",
    digital_literacy: int = 8,
    monthly_income_inr: int = 75000,
    behavioral_archetype: str = "The Pragmatist",
    employer_type: str = "MNC",
    purchasing_power_tier: str = "Mid",
) -> Dict[str, Any]:
    return {
        "uuid": uuid_val or str(uuid.uuid4()),
        "occupation": occupation,
        "age": age,
        "sex": "M",
        "marital_status": "Single",
        "education_level": "Graduate",
        "state": "Karnataka",
        "district": "Bengaluru Urban",
        "zone": zone,
        "first_language": "Kannada",
        "digital_literacy": digital_literacy,
        "monthly_income_inr": monthly_income_inr,
        "purchasing_power_tier": purchasing_power_tier,
        "financial_risk_tolerance": "High",
        "primary_device": "Android",
        "scam_vulnerability": "Low",
        "behavioral_archetype": behavioral_archetype,
        "family_size": 2,
        "existing_health_conditions": False,
        "employer_type": employer_type,
        "current_insurance": False,
        "emi_comfort": "comfortable",
        "product_mental_model": "I know insurance is important but premiums feel high.",
        "professional_persona": None,
        "cultural_background": None,
        "linguistic_persona": None,
        "hobbies_and_interests": None,
        "skills_and_expertise": None,
        "career_goals_and_ambitions": None,
        "sports_persona": None,
        "arts_persona": None,
        "travel_persona": None,
        "culinary_persona": None,
    }


PERSONA_HIGH_LITERACY = make_persona_dict(
    occupation="Software Engineer",
    age=28,
    zone="Urban",
    digital_literacy=9,
    monthly_income_inr=80000,
    behavioral_archetype="The Enthusiast",
    employer_type="MNC",
    purchasing_power_tier="High",
)

PERSONA_LOW_LITERACY = make_persona_dict(
    occupation="Farmer",
    age=55,
    zone="Rural",
    digital_literacy=2,
    monthly_income_inr=12000,
    behavioral_archetype="The Confused Novice",
    employer_type="self_employed",
    purchasing_power_tier="Low",
)

PERSONA_MID_TIER = make_persona_dict(
    occupation="School Teacher",
    age=38,
    zone="Urban",
    digital_literacy=5,
    monthly_income_inr=35000,
    behavioral_archetype="The Skeptic",
    employer_type="government",
    purchasing_power_tier="Mid",
)


# ---------------------------------------------------------------------------
# DAGStepDecision factory
# ---------------------------------------------------------------------------

def make_step_decision(
    persona_uuid: str = "test-uuid",
    node_id: str = "welcome",
    view_name: str = "Welcome Screen",
    node_type: str = "LINEAR",
    selected_choice: str = "CONTINUE",
    decision_outcome: str = "CONTINUE",
    next_node_id: Optional[str] = "plan_selection",
    trust_score: int = 7,
    clarity_score: int = 8,
    value_perception_score: int = 6,
    emotional_state: str = "curious",
    time_spent_seconds: int = 30,
    friction_points: Optional[List[str]] = None,
    drop_off_reason: Optional[str] = None,
    reasoning: str = "Looks trustworthy, continuing.",
) -> DAGStepDecision:
    return DAGStepDecision(
        persona_uuid=persona_uuid,
        node_id=node_id,
        view_name=view_name,
        node_type=node_type,
        step_type="MANDATORY",
        selected_choice=selected_choice,
        next_node_id=next_node_id,
        decision_outcome=decision_outcome,
        reasoning=reasoning,
        internal_monologue="Let me see what this is about.",
        selected_option_detail=f"Selecting {selected_choice} on {view_name}",
        drop_off_reason=drop_off_reason,
        trust_score=trust_score,
        clarity_score=clarity_score,
        value_perception_score=value_perception_score,
        emotional_state=emotional_state,
        time_spent_seconds=time_spent_seconds,
        friction_points=friction_points or [],
        prior_context_summary="Journey so far: This is the first screen.",
    )


# ---------------------------------------------------------------------------
# Journey result factories
# ---------------------------------------------------------------------------

def make_completed_journey_dict(
    persona_uuid: Optional[str] = None,
    plan: str = "Gold",
    addon: str = "None (skipped add-ons)",
    flow_id: str = "test_flow",
    total_time: int = 120,
    friction_points: Optional[List[str]] = None,
) -> Dict[str, Any]:
    pid = persona_uuid or str(uuid.uuid4())
    return {
        "persona_uuid": pid,
        "flow_id": flow_id,
        "path_taken": ["welcome", "plan_selection", "checkout"],
        "completed_flow": True,
        "dropped_off_at_node": None,
        "drop_off_reason": None,
        "total_time_seconds": total_time,
        "key_selections": {
            "plan": plan,
            "plan_detail": f"{plan} plan",
            "addon": addon,
            "enrollment": "COMPLETED",
        },
        "final_price_inr": "₹19,894" if plan == "Gold" else "₹5,000",
        "overall_monologue": f"I am {pid[:4]}, I chose {plan} and completed.",
        "metadata": {},
        "persona": make_persona_dict(uuid_val=pid),
        "decisions": [
            {
                "node_id": "welcome",
                "view_name": "Welcome Screen",
                "node_type": "LINEAR",
                "step_type": "MANDATORY",
                "selected_choice": "CONTINUE",
                "decision_outcome": "CONTINUE",
                "next_node_id": "plan_selection",
                "selected_option_detail": "Continuing to plan selection",
                "reasoning": "Looks legitimate and clear.",
                "internal_monologue": "Hmm, let me see what plans are available.",
                "drop_off_reason": None,
                "trust_score": 7,
                "clarity_score": 8,
                "value_perception_score": 6,
                "emotional_state": "curious",
                "time_spent_seconds": 25,
                "friction_points": friction_points or [],
                "prior_context_summary": "Journey so far: This is the first screen.",
            },
            {
                "node_id": "plan_selection",
                "view_name": "Plan Selection",
                "node_type": "BRANCH",
                "step_type": "MANDATORY",
                "selected_choice": plan,
                "decision_outcome": f"BRANCH:{plan}",
                "next_node_id": "checkout",
                "selected_option_detail": f"{plan} plan selected",
                "reasoning": f"The {plan} plan fits my budget.",
                "internal_monologue": "I like the coverage.",
                "drop_off_reason": None,
                "trust_score": 7,
                "clarity_score": 7,
                "value_perception_score": 8,
                "emotional_state": "confident",
                "time_spent_seconds": 60,
                "friction_points": [],
                "prior_context_summary": "welcome: Continuing...",
            },
            {
                "node_id": "checkout",
                "view_name": "Checkout",
                "node_type": "TERMINAL",
                "step_type": "MANDATORY",
                "selected_choice": "COMPLETE",
                "decision_outcome": "COMPLETE",
                "next_node_id": None,
                "selected_option_detail": "Order confirmed",
                "reasoning": "Finalizing my purchase.",
                "internal_monologue": "Done!",
                "drop_off_reason": None,
                "trust_score": 8,
                "clarity_score": 9,
                "value_perception_score": 8,
                "emotional_state": "relieved",
                "time_spent_seconds": 35,
                "friction_points": [],
                "prior_context_summary": "welcome: Continue | plan_selection: Gold",
            },
        ],
    }


def make_dropped_journey_dict(
    persona_uuid: Optional[str] = None,
    drop_at_node: str = "plan_selection",
    drop_reason: str = "Price too high for my budget.",
    flow_id: str = "test_flow",
    total_time: int = 60,
) -> Dict[str, Any]:
    pid = persona_uuid or str(uuid.uuid4())
    decisions = [
        {
            "node_id": "welcome",
            "view_name": "Welcome Screen",
            "node_type": "LINEAR",
            "step_type": "MANDATORY",
            "selected_choice": "CONTINUE",
            "decision_outcome": "CONTINUE",
            "next_node_id": drop_at_node,
            "selected_option_detail": "Continuing",
            "reasoning": "Seems okay.",
            "internal_monologue": "Let me continue.",
            "drop_off_reason": None,
            "trust_score": 6,
            "clarity_score": 7,
            "value_perception_score": 5,
            "emotional_state": "neutral",
            "time_spent_seconds": 20,
            "friction_points": ["Trust signals unclear"],
            "prior_context_summary": "Journey so far: This is the first screen.",
        },
        {
            "node_id": drop_at_node,
            "view_name": "Plan Selection",
            "node_type": "BRANCH",
            "step_type": "MANDATORY",
            "selected_choice": "DROP_OFF",
            "decision_outcome": "DROP_OFF",
            "next_node_id": None,
            "selected_option_detail": "Dropped off",
            "reasoning": drop_reason,
            "internal_monologue": "This is too expensive.",
            "drop_off_reason": drop_reason,
            "trust_score": 5,
            "clarity_score": 6,
            "value_perception_score": 3,
            "emotional_state": "anxious",
            "time_spent_seconds": 40,
            "friction_points": ["Price too high", "No EMI option shown"],
            "prior_context_summary": "welcome: Continue",
        },
    ]
    return {
        "persona_uuid": pid,
        "flow_id": flow_id,
        "path_taken": ["welcome", drop_at_node],
        "completed_flow": False,
        "dropped_off_at_node": drop_at_node,
        "drop_off_reason": drop_reason,
        "total_time_seconds": total_time,
        "key_selections": {},
        "final_price_inr": None,
        "overall_monologue": f"{pid[:4]}: I dropped off at {drop_at_node} because {drop_reason[:40]}",
        "metadata": {},
        "persona": make_persona_dict(uuid_val=pid),
        "decisions": decisions,
    }


def make_journey_results(
    n_completed: int = 3,
    n_dropped: int = 2,
    plan_for_completed: str = "Gold",
    drop_at_node: str = "plan_selection",
) -> List[Dict[str, Any]]:
    """Build a mixed list of completed + dropped journey result dicts."""
    results = []
    for _ in range(n_completed):
        results.append(make_completed_journey_dict(plan=plan_for_completed))
    for _ in range(n_dropped):
        results.append(make_dropped_journey_dict(drop_at_node=drop_at_node))
    return results


# ---------------------------------------------------------------------------
# LLM mock helpers
# ---------------------------------------------------------------------------

def make_mock_qualitative_response() -> Dict[str, Any]:
    """Minimal valid qualitative insights dict an LLM would return."""
    return {
        "executive_summary": "Usability test complete. 60% task completion rate observed.",
        "usability_findings": [
            {
                "severity": "critical",
                "type": "task_failure",
                "screen": "plan_selection",
                "finding": "Users without prior insurance experience could not determine which plan fits their needs",
                "evidence": "'I don't understand the difference between Base and Gold' — The Skeptic, ₹35k income",
                "affected_segments": ["Low digital literacy users", "First-time insurance buyers"],
                "recommendation": "Add a plan recommendation engine based on 2-3 quick intake questions before plan selection",
            }
        ],
        "user_mental_models": {
            "expectations": ["Users expected a simple monthly price, not annual premium"],
            "gaps_found": ["Users expected to compare 2 plans max; 4 options caused decision paralysis"],
            "surprising_behaviors": ["High-income users spent MORE time on plan screen — seeking premium validation, not budget confirmation"],
        },
        "behavioral_insights": ["Low-literacy personas spent 2x longer on plan screen."],
        "segment_analysis": {
            "summary": "Urban tech workers completed at 80%, rural users at 20%.",
            "high_propensity_segment": "Software Engineer, MNC, urban",
            "low_propensity_segment": "Farmer, rural, low digital literacy",
        },
        "persona_journeys": [
            {
                "persona_type": "Software Engineer / The Pragmatist",
                "plan_chosen": "Gold",
                "key_decision_moment": "plan_selection — EMI felt manageable",
                "emotional_arc": "curious → confident → committed",
            }
        ],
    }


def make_mock_power_users_response() -> Dict[str, Any]:
    """Minimal valid power_users dict an LLM would return."""
    return {
        "power_user_archetypes": [
            {
                "archetype_name": "Urban Salaried Tech Professional",
                "defining_traits": {
                    "income_range": "₹60,000-₹1,20,000/mo",
                    "digital_literacy": "7-10/10",
                    "employer_type": "MNC / Tech",
                    "zone": "Urban",
                    "behavioral_archetype": "The Pragmatist",
                    "age_range": "26-38",
                },
                "why_they_convert": "Clear value-to-price ratio resonates with analytical mindset.",
                "what_resonates": ["Monthly EMI framing", "Gold plan coverage details"],
                "conversion_rate_estimate": "75-85% estimated completion rate",
                "persona_count_in_sample": 2,
            }
        ],
        "flow_strengths_for_power_users": ["Clear plan comparison", "Simple checkout"],
        "acquisition_recommendation": "Target urban salaried professionals via LinkedIn and employer benefit programs.",
    }


def make_mock_flow_assessment_response() -> Dict[str, Any]:
    """Minimal valid flow_assessment dict an LLM would return."""
    return {
        "overall_verdict": "Critical task completion barriers at plan selection prevent 40% of users from finishing; flow works well for urban salaried professionals.",
        "what_works": [{"element": "Welcome screen", "why": "Clear value proposition builds initial trust", "for_whom": "Urban users with prior insurance experience"}],
        "what_needs_fixing": [{"element": "plan_selection", "problem": "4-option decision paralysis combined with annual pricing causes abandonment", "for_whom": "First-time insurance buyers", "fix": "Reduce to 2 recommended plans with monthly price equivalent", "priority": "P0"}],
        "quick_wins": [{"change": "Show ₹X/month equivalent next to annual price", "expected_uplift": "+8-12% task completion"}],
        "usability_score": 6,
        "emotional_journey_map": {
            "completers": "curious → cautious → reassured → committed",
            "drop_offs": "curious → confused → overwhelmed → abandoned",
        },
        "cognitive_load_assessment": [{"screen_id": "plan_selection", "load_level": "high", "reason": "Four plan options with no recommendation; users must do their own comparison"}],
    }


def make_mock_behavior_analysis_response(screen_id: str = "welcome") -> Dict[str, Any]:
    """Minimal valid per-screen behavioral analysis dict an LLM would return."""
    return {
        "primary_task": "Understand the product value proposition and decide to proceed",
        "task_success_rate": 80.0,
        "behavioral_observations": [
            "Users with digital_literacy ≥7 proceeded in under 30s; lower-literacy users averaged 65s",
            "80% of users expressed positive emotional states after reading the value headline",
        ],
        "confusion_signals": [
            "Users asked 'What does unlimited healthcare actually mean?' — value proposition too abstract",
        ],
        "decision_drivers": [
            "Brand recognition and 'top 10% doctors' claim drove trust for urban users",
        ],
        "verbatim_reactions": [
            "'Hmm, let me see what plans are available.'",
            "'Looks legitimate and clear, I'll continue.'",
        ],
        "segment_differences": [
            "Rural users (zone=Rural) spent 2x longer and showed lower trust scores (avg 5 vs 7)",
        ],
        "screen_verdict": "Welcome screen succeeds for urban users but leaves rural, low-literacy users uncertain about product category.",
    }


def make_behavior_analysis() -> Dict[str, Any]:
    """Minimal valid behavior_analysis dict (multi-screen) for test fixtures."""
    return {
        "welcome": make_mock_behavior_analysis_response("welcome"),
        "plan_selection": make_mock_behavior_analysis_response("plan_selection"),
    }


def make_completion_analysis() -> Dict[str, Any]:
    """Minimal valid completion_analysis dict for test fixtures."""
    return {
        "total_completers": 3,
        "completion_rate_pct": 60.0,
        "conversion_drivers": {
            "plan_selection": {
                "total_completers_through": 3,
                "clusters": [
                    {
                        "cluster_id": 0,
                        "label": "Gold plan looks great value.",
                        "persona_count": 3,
                        "governing_theme": "Gold plan looks great value.",
                        "sample_reasonings": ["Gold plan looks great value.", "The Gold plan fits my budget."],
                    }
                ],
            }
        },
        "dominant_completion_themes": ["Gold plan looks great value."],
        "llm_synthesis": "Urban salaried professionals converted primarily due to trust in the brand and clear value proposition.",
    }


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def linear_dag_flow() -> DAGFlow:
    return make_linear_dag_flow()


@pytest.fixture
def branching_dag_flow() -> DAGFlow:
    return make_branching_dag_flow()


@pytest.fixture
def single_node_dag_flow() -> DAGFlow:
    return make_single_node_dag_flow()


@pytest.fixture
def sample_completed_journey() -> Dict[str, Any]:
    return make_completed_journey_dict()


@pytest.fixture
def sample_dropped_journey() -> Dict[str, Any]:
    return make_dropped_journey_dict()


@pytest.fixture
def mock_embedding_module():
    """Sys.modules mock for src.data.embedding_index."""
    mock_mod = MagicMock()
    mock_index = MagicMock()
    mock_index.ready = True
    mock_mod.persona_embedding_index = mock_index
    return mock_mod, mock_index
