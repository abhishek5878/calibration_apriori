"""
Pydantic models for the simulation calibration layer.

All data shapes flowing through: analytics ingestion → delta computation
→ parameter adjustment → re-simulation → convergence check.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Event mapping diagnostics
# ---------------------------------------------------------------------------

class FuzzyMatchRecord(BaseModel):
    event_name: str
    matched_node_id: str
    confidence: float  # SequenceMatcher ratio [0, 1]


class MappingReport(BaseModel):
    """Diagnostics from the EventMapper for one analytics fetch."""
    total_events: int = 0
    mapped_events: int = 0        # exact + fuzzy matched
    unmapped_events: int = 0      # events that could not be mapped to any node
    exact_matched_types: List[str] = Field(default_factory=list)
    fuzzy_matches: List[FuzzyMatchRecord] = Field(default_factory=list)
    unmapped_types: List[str] = Field(default_factory=list)
    nodes_with_data: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Per-node convergence history entry (across calibration iterations)
# ---------------------------------------------------------------------------

class NodeConvergencePoint(BaseModel):
    iteration: int
    drop_off_delta_pct: float
    severity: str
    trust_offset_applied: float = 0.0
    value_offset_applied: float = 0.0
    clarity_offset_applied: float = 0.0


# ---------------------------------------------------------------------------
# Full run observation (saved to disk after each calibration iteration)
# ---------------------------------------------------------------------------

class RunObservation(BaseModel):
    """
    Everything we know about one calibration iteration.
    Stored at calibration_runs/{flow_slug}/{run_id}/meta.json.
    Heavy arrays (journey_results, metrics) are stored in sibling files.
    """
    run_id: str
    flow_id: str
    iteration: int
    convergence_metric: float
    converged: bool
    overall_bias: str
    critical_nodes: List[str] = Field(default_factory=list)
    moderate_nodes: List[str] = Field(default_factory=list)
    ok_nodes: List[str] = Field(default_factory=list)
    skipped_nodes: List[str] = Field(default_factory=list)
    params_applied: Dict[str, Any] = Field(default_factory=dict)
    params_after: Dict[str, Any] = Field(default_factory=dict)
    mapping_report: Optional[MappingReport] = None
    num_journeys: int = 0
    num_completions: int = 0
    sim_completion_rate_pct: float = 0.0
    # Calibration mode used for this iteration
    calibration_mode: str = "proportional"
    # Multi-batch consistency score [0, 1] — how much independent batches agree
    batch_consistency: Optional[float] = None
    # Mechanism overlap — fraction of friction themes matching real analytics
    mean_mechanism_overlap: Optional[float] = None
    # Variance-bounded inter-run stability (Blok component 3)
    stability: Optional[Dict[str, Any]] = None
    # Intra-trajectory coherence (Blok component 2)
    coherence: Optional[Dict[str, Any]] = None
    # Headline behavioral fidelity % (composite of all Blok components)
    behavioral_fidelity: Optional[Dict[str, Any]] = None
    # Emotion analysis results
    emotion_profiles: Dict[str, Any] = Field(default_factory=dict)
    emotion_signals: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.utcnow())


# ---------------------------------------------------------------------------
# Analytics source configuration
# ---------------------------------------------------------------------------

class AnalyticsSourceConfig(BaseModel):
    source_type: Literal["mixpanel", "amplitude", "moengage", "posthog", "csv", "hotjar"]
    # Credential keys reference env-var names (not raw values).
    # e.g. {"api_secret_env": "MIXPANEL_API_SECRET", "project_token": "abc123"}
    credentials: Dict[str, str] = Field(default_factory=dict)
    date_range_days: int = Field(default=30, ge=1, le=365)
    # Source-specific filters: e.g. {"platform": "mobile", "country": "IN"}
    filters: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Raw analytics event (normalised across all sources)
# ---------------------------------------------------------------------------

class RawAnalyticsEvent(BaseModel):
    event_name: str
    user_id: str
    timestamp: datetime
    properties: Dict[str, Any] = Field(default_factory=dict)
    session_id: Optional[str] = None
    source: str = ""  # which connector produced this


# ---------------------------------------------------------------------------
# Real metrics (per DAG node, extracted from analytics)
# ---------------------------------------------------------------------------

class RealNodeMetrics(BaseModel):
    node_id: str
    drop_off_rate_pct: Optional[float] = None   # None = not enough data
    avg_time_on_screen_seconds: Optional[float] = None
    conversion_rate_pct: Optional[float] = None  # for TERMINAL nodes
    # e.g. {"Gold": 0.45, "Base": 0.30, "DROP_OFF": 0.25}
    choice_distribution: Dict[str, float] = Field(default_factory=dict)
    sample_size: int = 0
    source: str = ""
    observed_at: datetime = Field(default_factory=lambda: datetime.utcnow())


# ---------------------------------------------------------------------------
# Simulated metrics (per DAG node, extracted from journey_results)
# ---------------------------------------------------------------------------

class SimulatedNodeMetrics(BaseModel):
    node_id: str
    drop_off_rate_pct: float = 0.0
    avg_time_on_screen_seconds: float = 0.0
    avg_trust_score: float = 0.0
    avg_clarity_score: float = 0.0
    avg_value_score: float = 0.0
    choice_distribution: Dict[str, float] = Field(default_factory=dict)
    sample_size: int = 0


# ---------------------------------------------------------------------------
# Delta (gap between real and simulated, per node)
# ---------------------------------------------------------------------------

class NodeDelta(BaseModel):
    node_id: str
    real: RealNodeMetrics
    simulated: SimulatedNodeMetrics
    # Positive = sim under-estimates drop-off (too optimistic).
    # Negative = sim over-estimates drop-off (too pessimistic).
    drop_off_delta_pct: float = 0.0
    time_delta_seconds: Optional[float] = None
    choice_distribution_delta: Dict[str, float] = Field(default_factory=dict)
    severity: Literal["ok", "moderate", "critical"] = "ok"
    skipped: bool = False  # True when real.sample_size < threshold
    # Probability fidelity [0, 1] — 1 - TVD(P_real, P_sim) across all actions at this node.
    # None when the node has no real choice distribution data to compare against.
    probability_fidelity: Optional[float] = None


class DeltaReport(BaseModel):
    node_deltas: Dict[str, NodeDelta]
    overall_convergence_metric: float  # mean abs drop_off_delta_pct across non-skipped nodes
    critical_nodes: List[str] = Field(default_factory=list)
    moderate_nodes: List[str] = Field(default_factory=list)
    ok_nodes: List[str] = Field(default_factory=list)
    skipped_nodes: List[str] = Field(default_factory=list)
    # Direction of overall bias: "optimistic" | "pessimistic" | "mixed" | "converged"
    overall_bias: str = "mixed"
    # Mean probability_fidelity across all non-skipped nodes that had choice distribution data.
    # This is Blok's P(agent action | state) ≈ P(real user action | state) metric.
    mean_probability_fidelity: Optional[float] = None


# ---------------------------------------------------------------------------
# Calibration parameters (the levers the adjuster can pull)
# ---------------------------------------------------------------------------

class CalibrationParams(BaseModel):
    """
    Adjustable parameters that feed back into the simulation.

    scoring_anchor_offsets: additive corrections to LLM trust/clarity/value scores
        per node. Injected as CALIBRATION NOTE block into _build_prompt().
        e.g. {"plan_selection": {"trust_offset": -1.5, "value_offset": -0.8}}

    emotion_context_hints: per-node text blocks derived from emotion circuit analysis.
        Injected as EMOTION CONTEXT block into _build_prompt().
        Grounded in Anthropic's emotion features research — correcting the LLM's
        functional emotional state is more causally effective than numeric offsets alone.
        e.g. {"registration_intro": "Real users feel anxious/skeptical here. ..."}

    completion_rate_target: fed as expected_completion_rate_pct in SimulationState.

    persona_mix_hint: appended to target_group string to bias archetype distribution.
        e.g. "— NOTE: skew toward cautious, skeptical personas based on real data"

    tribe_score_overrides: hard bounds derived from TRIBE v2 brain activation.
        e.g. {"plan_selection": {"trust_ceiling": 6.2, "clarity_floor": 3.1}}
    """
    scoring_anchor_offsets: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    emotion_context_hints: Dict[str, str] = Field(default_factory=dict)
    completion_rate_target: Optional[float] = None
    persona_mix_hint: Optional[str] = None
    tribe_score_overrides: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    # SHA-256 fingerprints of each node's screen content at calibration time.
    # Kept for backwards compatibility and as a fallback when semantic embeddings
    # are unavailable.  Prefer content_embeddings for soft decay behaviour.
    content_hashes: Dict[str, str] = Field(default_factory=dict)
    # Semantic embeddings (paraphrase-MiniLM-L6-v2, 384-dim) of each node's
    # decision-relevant text at calibration time.  Used by SemanticContentGuard
    # to compute cosine-similarity-based offset decay rather than binary SHA-256.
    # e.g. {"plan_selection": [0.012, -0.345, ...]}
    content_embeddings: Dict[str, List[float]] = Field(default_factory=dict)

    def is_empty(self) -> bool:
        return (
            not self.scoring_anchor_offsets
            and not self.emotion_context_hints
            and self.completion_rate_target is None
            and not self.persona_mix_hint
            and not self.tribe_score_overrides
        )


# ---------------------------------------------------------------------------
# Per-screen TRIBE v2 brain activation scores
# ---------------------------------------------------------------------------

class TRIBEScreenScore(BaseModel):
    node_id: str
    # Normalised [0, 1] regional activations
    vmPFC_activation: float = 0.5      # value perception
    dlPFC_activation: float = 0.5      # decision-making cognitive load
    amygdala_activation: float = 0.5   # fear / friction signal
    acc_activation: float = 0.5        # cognitive load / conflict

    # Derived calibration bounds (0-10 scale matching LLM score range)
    trust_ceiling: float = 10.0
    trust_floor: float = 0.0
    clarity_ceiling: float = 10.0
    value_ceiling: float = 10.0
    cognitive_load_score: float = 5.0


# ---------------------------------------------------------------------------
# Full calibration config (stored as calibration_config.json per flow)
# ---------------------------------------------------------------------------

class CalibrationConfig(BaseModel):
    flow_id: str
    analytics_sources: List[AnalyticsSourceConfig] = Field(default_factory=list)
    # Maps analytics event names → DAG node_ids
    # e.g. {"plan_viewed": "plan_selection", "checkout_started": "checkout"}
    event_node_mapping: Dict[str, str] = Field(default_factory=dict)
    calibration_params: CalibrationParams = Field(default_factory=CalibrationParams)
    max_iterations: int = Field(default=5, ge=1, le=20)
    convergence_threshold_pct: float = Field(default=5.0, ge=0.1)
    # Minimum real-data sample size to include a node in delta computation
    min_sample_size: int = Field(default=50, ge=1)
    tribe_enabled: bool = False
    # Maps node_id → path to screen image for TRIBE scoring
    tribe_screen_paths: Dict[str, str] = Field(default_factory=dict)
    last_calibrated_at: Optional[datetime] = None
    # Shadow mode: continuous background drift detection
    shadow_mode_enabled: bool = False
    shadow_event_threshold: int = Field(default=500, ge=50)
    shadow_drift_threshold_pct: float = Field(default=8.0, ge=1.0)
    shadow_auto_recalibrate: bool = False


# ---------------------------------------------------------------------------
# One iteration of the calibration loop
# ---------------------------------------------------------------------------

class CalibrationRun(BaseModel):
    run_id: str
    flow_id: str
    iteration: int
    pre_delta: DeltaReport
    post_delta: Optional[DeltaReport] = None
    params_applied: CalibrationParams
    converged: bool = False
    convergence_metric: float  # mean abs delta across non-skipped nodes
    created_at: datetime = Field(default_factory=lambda: datetime.utcnow())


# ---------------------------------------------------------------------------
# Calibration mode
# ---------------------------------------------------------------------------

CalibrationMode = Literal["proportional", "genetic", "epoch", "pareto", "bayesian", "auto"]
# auto     = proportional for iter 1-2, epoch for iter 3+, GA on plateau
# pareto   = NSGA-II multi-objective: balances drop-off MSE + choice TVD + time MAE
# bayesian = Gaussian Process BO: fewest LLM calls for convergence (recommended for >8 nodes)


# ---------------------------------------------------------------------------
# Emotion circuit analysis (grounded in Anthropic emotion features research)
# ---------------------------------------------------------------------------

class EmotionProfile(BaseModel):
    """
    Per-node emotion distribution extracted from journey_results.

    Grounded in Anthropic's emotion circuits research: LLMs have functional
    emotion representations (valence, arousal, named states) that causally
    influence decision outputs. By mining the emotional_state field from each
    journey decision, we reconstruct what emotional register the simulation
    produced at each screen — and compare it to what the real drop-off rate implies.

    Valence: -1 (deeply negative) to +1 (strongly positive)
    Arousal:  0 (calm/detached) to 1 (highly activated)
    Anxiety:  0 to 1 (amygdala-equivalent — fear/threat signal → trust suppressor)
    Confusion: 0 to 1 (ACC-equivalent — conflict/uncertainty → clarity suppressor)
    Value satisfaction: 0 to 1 (vmPFC-equivalent — reward signal → value driver)
    """
    node_id: str
    # Raw distribution: emotion_label → fraction of personas
    state_distribution: Dict[str, float] = Field(default_factory=dict)
    # Dimensional scores derived from state_distribution
    valence: float = 0.0        # [-1, +1]
    arousal: float = 0.5        # [0, 1]
    anxiety_score: float = 0.0  # [0, 1]  — fear/skepticism/worry
    confusion_score: float = 0.0  # [0, 1] — uncertainty/overwhelm
    value_satisfaction: float = 0.5  # [0, 1] — excitement/satisfaction/comfort
    sample_size: int = 0
    # Friction pattern (extracted from friction_points lists)
    top_friction_themes: List[str] = Field(default_factory=list)


class EmotionCalibrationSignal(BaseModel):
    """
    Mismatch signal between simulated emotion and real-data-implied emotion.

    If real users drop off at 30% at node X but sim personas feel 80% "comfortable"
    there, the emotional register is wrong. We compute the expected emotion profile
    from the real drop-off rate and produce a context block that nudges the LLM
    to generate more authentic emotional reactions at that node.
    """
    node_id: str
    sim_anxiety: float
    sim_confusion: float
    sim_valence: float
    expected_anxiety: float   # derived from real drop-off rate
    expected_confusion: float
    mismatch_score: float     # 0 = perfect match, 1 = maximum mismatch
    # Injected into _build_prompt() as EMOTION CONTEXT block
    context_injection: str = ""


# ---------------------------------------------------------------------------
# Genetic Algorithm
# ---------------------------------------------------------------------------

class GAGenome(BaseModel):
    """One candidate CalibrationParams set in the genetic algorithm population."""
    genome_id: str
    generation: int = 0
    # Core genes: per-node scoring offsets
    scoring_offsets: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    # Persona mix weights: archetype → target fraction [0,1], sum ≈ 1
    persona_mix_weights: Dict[str, float] = Field(default_factory=dict)
    # Completion rate gene
    completion_rate_target: Optional[float] = None
    # Fitness (negative convergence_metric; higher = better)
    fitness: Optional[float] = None
    # Which iteration produced this genome
    evaluated_at_iteration: Optional[int] = None


class GAGenerationRecord(BaseModel):
    """One generation of the genetic algorithm."""
    generation: int
    population: List[GAGenome]
    best_fitness: float
    mean_fitness: float
    convergence_metric: float  # best genome's convergence metric


# ---------------------------------------------------------------------------
# Epoch-based calibration state
# ---------------------------------------------------------------------------

class EpochRecord(BaseModel):
    """One epoch (simulation + param update step) in epoch-mode calibration."""
    epoch: int
    loss: float                     # mean squared delta across nodes
    prev_loss: Optional[float] = None
    delta_loss: Optional[float] = None  # loss_new - loss_prev
    # Estimated per-node sensitivity: how much does each offset affect loss?
    node_sensitivities: Dict[str, float] = Field(default_factory=dict)
    learning_rate: float = 0.1
    params_applied: Dict[str, Any] = Field(default_factory=dict)
    plateau_detected: bool = False  # True when |delta_loss| < 0.5% for 2 epochs


# ---------------------------------------------------------------------------
# Streaming progress events (for the API streaming response)
# ---------------------------------------------------------------------------

class CalibrationProgressEvent(BaseModel):
    type: Literal[
        "calibration_started",
        "analytics_fetched",
        "emotion_analyzed",
        "simulation_complete",
        "delta_computed",
        "params_updated",
        "tribe_scored",
        "ga_generation_complete",
        "epoch_step",
        "converged",
        "max_iterations_reached",
        "error",
    ]
    iteration: int = 0
    data: Dict[str, Any] = Field(default_factory=dict)
