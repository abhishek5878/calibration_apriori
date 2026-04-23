"""API request models."""

from typing import List, Literal, Optional
from pydantic import BaseModel, EmailStr, Field


class SimulationIntent(BaseModel):
    """
    Why these personas are encountering the product flow right now.
    Provided by the caller; injected verbatim into every persona decision prompt.
    """
    intent_narrative: str = Field(
        description=(
            "2-3 sentences, second-person present tense, explaining why this persona is here "
            "and what they want to accomplish. Injected directly into every decision prompt."
        ),
        example=(
            "You received a company-wide HR email on Monday requiring you to select a health "
            "plan before Friday EOD. You need to pick something that covers your family without "
            "spending too much — treat it as a work task you want to finish quickly."
        ),
    )
    acquisition_channel: Optional[str] = Field(
        default=None,
        description="How/where they arrived at this product flow",
        example="Mandatory HR email with 72-hour deadline",
    )
    urgency_level: Optional[str] = Field(
        default=None,
        description="Urgency framing for the session",
        example="High — Friday EOD deadline",
    )


class SignupRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6)
    display_name: Optional[str] = None
    company_name: Optional[str] = None
    role: Optional[str] = None


# ---------------------------------------------------------------------------
# DAG simulation request  (primary simulation endpoint)
# ---------------------------------------------------------------------------

class DAGSimulationRequest(BaseModel):
    """
    POST /api/v1/simulations/dag/run

    Streams NDJSON progress events while running the simulation, then emits
    the final PM/PD insights JSON.

    dag_config_path: path to a dag_config.json relative to the backend root.
        e.g. "product_flow/loop_health/dag_config.json"

    target_group: free-text description of the persona segment to simulate.
        e.g. "urban tech employees aged 25-40 in Bengaluru"

    num_personas: how many synthetic personas to run through the flow.
    max_concurrent: LLM-call concurrency hint (actual cap is set by the LLM
        client semaphore in config.py).
    """
    dag_config_path: str = Field(
        description="Path to dag_config.json relative to the backend root",
        example="product_flow/loop_health/dag_config.json",
    )
    target_group: str = Field(
        min_length=3,
        description="Free-text persona segment description",
        example="mid-income salaried employees at tech companies in Bengaluru",
    )
    num_personas: int = Field(default=10, ge=1, le=50)
    max_concurrent: int = Field(default=3, ge=1, le=10)
    expected_completion_rate_pct: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description=(
            "Optional real-world baseline completion rate for this product category (0-100). "
            "If provided, the simulation will calibrate drop-off severity against this benchmark. "
            "E.g. 40.0 for a typical insurance enrollment flow."
        ),
    )
    simulation_intent: Optional[SimulationIntent] = Field(
        default=None,
        description=(
            "Why these personas are encountering the product flow right now. "
            "Injected into every persona decision prompt to ground motivations, urgency, and mental frame. "
            "If omitted, personas receive no pre-set context about why they are here."
        ),
    )
    product_domain: Literal["fintech", "dating"] = Field(
        default="fintech",
        description="Industry domain — controls persona hydration fields and scoring calibration",
    )
    country: Literal["IN", "US"] = Field(
        default="IN",
        description="Country of target audience — controls which persona dataset to search",
    )


# ---------------------------------------------------------------------------
# Multi-flow comparison request
# ---------------------------------------------------------------------------

class FlowSpec(BaseModel):
    """One flow entry in a multi-flow comparison run."""
    dag_config_path: str = Field(
        description="Path to dag_config.json relative to the backend root",
        example="product_flow/blink_money/flow1/dag_config.json",
    )
    flow_label: Optional[str] = Field(
        default=None,
        description="Human-readable label for this flow. Falls back to the dag filename.",
        example="Flow A — Minimal Onboarding",
    )
    expected_completion_rate_pct: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Optional per-flow real-world baseline completion rate (0-100).",
    )


class MultiFlowSimulationRequest(BaseModel):
    """
    POST /api/v1/simulations/multiflow/run

    Runs the single-flow simulation pipeline for each flow in sequence against
    the same synthetic persona set, then emits a PM/PD-grade comparative analysis.

    If only one flow is provided, all per-flow events are emitted normally but
    the comparison_ready event is skipped.
    """
    flows: List[FlowSpec] = Field(
        min_length=1,
        description="One or more flows to compare. Same persona set is reused across all flows.",
    )
    target_group: str = Field(
        min_length=3,
        description="Free-text persona segment description — shared across all flows.",
        example="mid-income salaried employees at tech companies in Bengaluru",
    )
    num_personas: int = Field(default=10, ge=1, le=50)
    max_concurrent: int = Field(default=3, ge=1, le=10)
    simulation_intent: Optional[SimulationIntent] = Field(
        default=None,
        description="Why these personas are here — injected into every decision prompt.",
    )
    product_domain: Literal["fintech", "dating"] = Field(
        default="fintech",
        description="Industry domain — controls persona hydration fields and scoring calibration",
    )
    country: Literal["IN", "US"] = Field(
        default="IN",
        description="Country of target audience — controls which persona dataset to search",
    )


# ---------------------------------------------------------------------------
# Figma Integration
# ---------------------------------------------------------------------------

class FigmaExportRequest(BaseModel):
    """POST /api/v1/figma/export — request image URLs for Figma frames."""
    file_key: str = Field(description="Figma file key")
    frame_ids: List[str] = Field(
        min_length=1,
        description="List of Figma node IDs to export",
    )


class FigmaFrameInput(BaseModel):
    """Single frame in the project-source confirmation request."""
    id: str = Field(description="Figma node ID (e.g. '1:23')")
    name: str = Field(description="Frame name in Figma")
    order: int = Field(ge=0, description="Screen order (0-based)")
    image_url: str = Field(description="Temporary Figma CDN URL")
    width: float
    height: float


class FigmaProjectSourceRequest(BaseModel):
    """POST /api/v1/figma/project-source — confirm frames & trigger simulation."""
    project_id: str = Field(description="Apriori project ID")
    file_key: str = Field(description="Figma file key")
    file_name: str = Field(description="Figma file name")
    page_id: str = Field(description="Figma page node ID")
    page_name: str = Field(description="Figma page name")
    frames: List[FigmaFrameInput] = Field(min_length=1)
# Frontend-compatible simulation requests
# ---------------------------------------------------------------------------

class ProductFlowSimulationPayload(BaseModel):
    """
    POST /api/v1/simulations/product-flow

    Frontend-compatible request. Resolves folder assets from Firestore,
    downloads images, generates DAG config, and runs streaming simulation.
    """
    profileId: str = Field(description="Firebase UID / Clerk ID of the user")
    name: str = Field(description="Human-readable simulation name")
    audience: str = Field(
        min_length=3,
        description="Free-text target audience description (maps to target_group)",
        example="mid-income salaried employees at tech companies in Bengaluru",
    )
    personaDepth: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Persona depth: low=5, medium=10, high=20 personas",
    )
    optimizeMetric: str = Field(
        default="conversion",
        description="Metric to optimize for (passed into simulation intent)",
    )
    selectedFolderIds: List[str] = Field(
        min_length=1,
        max_length=1,
        description="Exactly one folder ID containing product flow screen assets",
    )


class ProductFlowComparatorPayload(BaseModel):
    """
    POST /api/v1/simulations/product-flow-comparator

    Frontend-compatible multi-flow comparison. Each folder becomes a separate flow.
    """
    profileId: str = Field(description="Firebase UID / Clerk ID of the user")
    name: str = Field(description="Human-readable comparison name")
    audience: str = Field(
        min_length=3,
        description="Free-text target audience description",
    )
    personaDepth: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Persona depth: low=5, medium=10, high=20 personas",
    )
    optimizeMetric: str = Field(
        default="conversion",
        description="Metric to optimize for",
    )
    selectedFolderIds: List[str] = Field(
        min_length=2,
        description="Two or more folder IDs, each containing a product flow variant",
    )


class AdPortfolioSimulationPayload(BaseModel):
    """
    POST /api/v1/simulations/ad-portfolio

    Frontend-compatible request. Evaluates ad creative images against synthetic personas.
    Returns synchronous JSON (not streaming).
    """
    profileId: str = Field(description="Firebase UID of the user")
    name: str = Field(description="Human-readable simulation name")
    audience: str = Field(
        min_length=3,
        description="Free-text target audience description",
    )
    selectedFolderId: str = Field(description="Single folder ID containing ad creative assets")


# ---------------------------------------------------------------------------
# Asset / folder management requests
# ---------------------------------------------------------------------------

class CreateFolderRequest(BaseModel):
    """POST /api/v1/assets/folders"""
    name: str = Field(min_length=1)
    assetType: Literal["product-flow", "ad-creative", "product-flow-comparator"] = "product-flow"
    description: Optional[str] = None


class UpdateFolderRequest(BaseModel):
    """PATCH /api/v1/assets/folders/{folderId}"""
    name: Optional[str] = None
    description: Optional[str] = None


class ProductFlowMetadata(BaseModel):
    stepNumber: int
    stepName: str = ""
    pageType: str = "other"
    userIntent: Optional[str] = None
    expectedAction: Optional[str] = None
    notes: Optional[str] = None


class UpdateAssetMetadataRequest(BaseModel):
    """PATCH /api/v1/assets/{assetId}"""
    productFlowMetadata: Optional[ProductFlowMetadata] = None
    adCreativeMetadata: Optional[dict] = None
