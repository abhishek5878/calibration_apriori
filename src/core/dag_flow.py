"""
DAG-based product flow simulation data structures.

Models a product flow as a Directed Acyclic Graph (DAG) where:
- Each node is a screen/decision point with an associated screenshot
- Each node has typed choices (LINEAR → CONTINUE/DROP_OFF, BRANCH → pick one, etc.)
- Persona decisions propagate rich context (selected plan, price seen, emotional state)
  forward to all downstream nodes so the LLM can reason about dynamic content.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Flow Definition Structures
# ---------------------------------------------------------------------------

@dataclass
class DAGChoice:
    """A labeled transition out of a DAG node."""
    label: str                        # e.g. "Base", "Gold", "CONTINUE", "DROP_OFF", "SKIP", "COMPLETE"
    next_node_id: Optional[str]       # None → flow ends (terminal success or drop-off)
    description: str = ""             # shown to LLM to explain what this choice means


@dataclass
class DAGNode:
    """A single screen / decision point in the product flow DAG."""
    node_id: str
    image_path: str                   # path to screenshot (absolute or relative to BASE_DIR)
    view_name: str                    # human-readable screen name
    step_type: str                    # "MANDATORY" | "OPTIONAL"
    node_type: str                    # "LINEAR" | "BRANCH" | "OPTIONAL_JUNCTION" | "TERMINAL"
    choices: List[DAGChoice] = field(default_factory=list)
    context_hint: str = ""            # extra domain knowledge injected into LLM prompt
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DAGFlow:
    """A complete product flow defined as a Directed Acyclic Graph."""
    flow_id: str
    flow_name: str
    start_node_id: str
    nodes: Dict[str, DAGNode]         # node_id → DAGNode


# ---------------------------------------------------------------------------
# Simulation Result Structures
# ---------------------------------------------------------------------------

@dataclass
class DAGStepDecision:
    """What a persona decided at one node in the DAG."""
    persona_uuid: str
    node_id: str
    view_name: str
    node_type: str
    step_type: str

    # Core decision
    selected_choice: str              # label chosen ("Gold", "CONTINUE", "DROP_OFF", "SKIP", etc.)
    next_node_id: Optional[str]       # resolved next node (None if DROP_OFF / terminal)
    decision_outcome: str             # "CONTINUE" | "DROP_OFF" | "COMPLETE" | "BRANCH:<choice>"

    # LLM-generated reasoning & emotion
    reasoning: str                    # why this choice, in persona's voice
    internal_monologue: str           # first-person inner thought at this screen (2-3 sentences)
    selected_option_detail: str       # e.g. "Gold plan ₹19,894/year, 2 members, EMI ₹6,631/month"
    drop_off_reason: Optional[str]

    # Psychographic scores
    trust_score: int                  # 0-10
    clarity_score: int                # 0-10
    value_perception_score: int       # 0-10
    emotional_state: str              # e.g. "cautiously optimistic", "overwhelmed"
    time_spent_seconds: int
    friction_points: List[str] = field(default_factory=list)

    # Context injected into this step's LLM call
    prior_context_summary: str = ""


@dataclass
class DAGJourneyResult:
    """Complete journey of one persona through the DAG flow."""
    persona_uuid: str
    flow_id: str
    path_taken: List[str]             # ordered node_ids traversed
    completed_flow: bool
    dropped_off_at_node: Optional[str]
    drop_off_reason: Optional[str]

    decisions: List[DAGStepDecision]
    total_time_seconds: int

    # Accumulated persona selections across the journey
    key_selections: Dict[str, str]    # {"plan": "Gold", "addon": "Cult Elite", "final_price": "₹35,894"}
    final_price_inr: Optional[str]    # the price they were shown at checkout (or last seen price)

    # Rich narrative generated at the end of the journey
    overall_monologue: str            # 8-10 sentence end-to-end narrative

    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Loader helper
# ---------------------------------------------------------------------------

def dag_flow_from_dict(raw: Dict[str, Any]) -> DAGFlow:
    """
    Deserialize a DAGFlow from a plain dict (e.g. loaded from JSON config).
    """
    nodes: Dict[str, DAGNode] = {}
    for nid, n in raw["nodes"].items():
        choices = [
            DAGChoice(
                label=c["label"],
                next_node_id=c.get("next_node_id"),
                description=c.get("description", ""),
            )
            for c in n.get("choices", [])
        ]
        nodes[nid] = DAGNode(
            node_id=n["node_id"],
            image_path=n["image_path"],
            view_name=n["view_name"],
            step_type=n["step_type"],
            node_type=n["node_type"],
            choices=choices,
            context_hint=n.get("context_hint", ""),
            metadata=n.get("metadata", {}),
        )
    return DAGFlow(
        flow_id=raw["flow_id"],
        flow_name=raw["flow_name"],
        start_node_id=raw["start_node_id"],
        nodes=nodes,
    )
