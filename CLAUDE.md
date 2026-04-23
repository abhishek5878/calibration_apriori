# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

**Apriori** is an AI-powered consumer simulation engine. It simulates synthetic Indian personas traversing product onboarding flows (defined as DAGs) to predict real-user behaviour before launch. Output is a PM/PD-ready insights JSON: completion funnel, plan distribution, per-screen trust/clarity/value scores, drop-off + completion cluster analysis, PM/UX playbook recommendations, and persona journey narratives.

## Running the Application

```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
python3 -c "from app import app; print('ok')"   # import check
python3 src/core/drop_off_analyzer.py            # standalone test
```

## Running Tests

```bash
python3 -m pytest tests/ -v        # 142 tests, all mocked — no LLM calls, no DB needed
python3 -m pytest tests/unit/ -v
python3 -m pytest tests/e2e/ -v
```

### Test Structure

```
tests/
  conftest.py                               — shared fixtures
  unit/
    test_dispatch_simulations.py
    test_analyze_drop_offs.py
    test_analyze_completion_clusters.py
    test_quantitative_metrics.py
    test_load_and_hydrate_personas.py
    test_simulate_persona_node.py
    test_generate_playbook_insights_node.py
    test_analyze_visual_design_node.py
    test_generate_insights_node.py
    test_multiflow_orchestrator.py
  e2e/
    test_full_simulation.py
```

### Test Maintenance Rule

**Every time you touch a node in `langgraph_orchestrator.py`, `drop_off_analyzer.py`, or `dag_flow_simulator.py`:**
1. Update the corresponding unit test file.
2. Update `tests/conftest.py` if journey result or persona dict shape changes.
3. New LangGraph node → add `tests/unit/test_<node_name>.py` with 3 variants.
4. Run `python3 -m pytest tests/ -v` — 0 failures before committing.

**Mocking strategy:**
- LLM: `patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini)`
- Data loader: `patch("src.core.langgraph_orchestrator.data_loader", mock_loader)`
- Embedding index: pre-mock at module level — `sys.modules["src.data.embedding_index"] = MagicMock()` before importing the orchestrator (do NOT use `patch.dict` inside `with` blocks for this — it evicts freshly-imported modules when the context exits, causing reimport failures)
- DAGFlowSimulator: `patch("src.core.langgraph_orchestrator.DAGFlowSimulator", return_value=mock_sim_instance)`
- embed_reasonings: `patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=fake_fn)`
- MultiFlowOrchestrator: patch `simulation_orchestrator.load_personas` (AsyncMock) and `simulation_orchestrator.stream_events` (returns async generator of NDJSON lines); patch `gemini_client` on `src.core.multiflow_orchestrator`; patch `dag_flow_from_dict` and `pathlib.Path.read_text`

## Environment Variables

Create `.env.local` in the project root:

```
OPENROUTER_API_KEY=sk-or-v1-...        # Required
FIREBASE_SERVICE_ACCOUNT_PATH=...      # Optional
FIREBASE_STORAGE_BUCKET=...            # Optional
CLOUDINARY_CLOUD_NAME=...              # Optional
CLOUDINARY_API_KEY=...
CLOUDINARY_API_SECRET=...
FIGMA_CLIENT_ID=...                    # Figma OAuth
FIGMA_CLIENT_SECRET=...
FIGMA_REDIRECT_URI=...
FIGMA_STATE_SECRET=...                 # 32-char random string for token encryption
DATABASE_URL=postgresql://...          # Neon PostgreSQL
FRONTEND_URL=https://apriori.work
```

## Architecture

### Single-flow simulation

```
POST /api/v1/simulations/dag/run
        │
        ▼
SimulationOrchestrator (LangGraph StateGraph)
  ├── load_and_hydrate_personas   — LLM sub-segmentation + multi-search → RawPersona → EnrichedPersona
  │     (guard: if state["personas"] already set, returns {} immediately — used by multiflow)
  ├── dispatch_simulations        — Send() fan-out: one task per persona (parallel)
  │     └── simulate_persona      — DAGFlowSimulator.simulate_journey() per persona
  ├── analyze_drop_off_clusters   — Embed + cluster drop-off reasonings (sentence-transformers + HDBSCAN)
  ├── analyze_completion_clusters — Embed + cluster completion reasonings for high-signal screens
  ├── generate_playbook_insights  — Per-screen PM/UX playbook from clusters (LLM, concurrent)
  ├── analyze_visual_design       — Per-screen vision-based heuristic evaluation (LLM, concurrent)
  └── generate_insights           — Quantitative metrics + LLM qualitative synthesis
        │
        ▼
StreamingResponse (application/x-ndjson)
  started → personas_loaded → persona_complete ×N → insights_ready
```

### Multi-flow comparison

```
POST /api/v1/simulations/multiflow/run
        │
        ▼
MultiFlowOrchestrator (plain async Python)
  ├── load_personas()         — calls SimulationOrchestrator.load_personas() ONCE; shared set
  │
  ├── [for each flow sequentially]
  │     ├── simulation_orchestrator.stream_events(..., preloaded_personas=personas)
  │     │     (persona loading node is skipped via guard — same set reused)
  │     └── relay per-flow events tagged with flow_id
  │
  └── _synthesize_comparison()  — LLM cross-flow analysis via generate_pro()
        (programmatic scorecard fallback if LLM fails)
        │
        ▼
StreamingResponse (application/x-ndjson)
  multiflow_started → personas_loaded → [per flow: flow_started → persona_complete ×N
  → flow_insights_ready] → comparison_ready
```

### Key Files

**`src/core/dag_flow.py`** — `DAGFlow`, `DAGNode`, `DAGChoice` dataclasses. Node types: `LINEAR`, `BRANCH`, `OPTIONAL_JUNCTION`, `TERMINAL`. `allow_drop_off` bool lives in the DAG JSON config (not the dataclass).

**`src/core/dag_flow_simulator.py`** — `DAGFlowSimulator`. Per-persona sequential screen traversal. Each decision records: `node_id`, `decision_outcome` (`CONTINUE`/`DROP_OFF`/choice name), `reasoning`, `trust_score`, `clarity_score`, `value_perception_score`, `time_spent_seconds`, `emotional_state`, `friction_points`. Prior context includes emotional state chaining; `accumulated_friction` injects compounding friction into downstream prompts.

**`src/core/drop_off_analyzer.py`** — Two pipelines:
- `analyze_drop_offs(journey_results, top_n=3)` — drop-off clustering: extract log → find hotspots → embed reasonings → HDBSCAN cluster → label. Cluster `-1` = noise.
- `analyze_completions(journey_results, top_n=5)` — completion clustering: focuses on high-signal screens (`BRANCH`, `OPTIONAL_JUNCTION`, `TERMINAL`), embeds completion reasonings, clusters to surface `conversion_drivers` and `dominant_completion_themes`.

**`src/core/langgraph_orchestrator.py`** — LangGraph `StateGraph`. Key `SimulationState` fields: `journey_results` (fan-in accumulator), `drop_off_analysis`, `completion_analysis`, `playbook_insights`, `visual_design_analysis`, `insights`.

Graph topology: `load_and_hydrate_personas` → `dispatch_simulations` (fan-out) → `simulate_persona ×N` → `analyze_drop_off_clusters` → `analyze_completion_clusters` → `generate_playbook_insights` → `analyze_visual_design` → `generate_insights` → END.

Persona loading uses **LLM sub-segmentation**: `_decompose_target_group()` calls `generate_flash()` to split the target group into up to 5 distinct sub-segments, then runs one `search_by_embedding()` per sub-segment with equal slot budgets and UUID dedup. Falls back to original query on LLM failure. Also parses `min_age` and `allowed_zones` from free-text via `_parse_demographic_constraints()`.

`SimulationOrchestrator` public methods: `stream_events()` (streaming NDJSON), `run()` (blocking), `load_personas()` (load + hydrate only, used by multiflow). Both `stream_events` and `run` accept optional `preloaded_personas: List[Dict]`; if provided, the `load_and_hydrate_personas` guard short-circuits immediately.

**`src/core/multiflow_orchestrator.py`** — `MultiFlowOrchestrator`. Loads personas once, runs each flow sequentially via `simulation_orchestrator.stream_events()` with `preloaded_personas`, relays and tags per-flow events, then calls `_synthesize_comparison()` for the LLM cross-flow analysis. `comparison_ready` is skipped if only one flow has insights. Programmatic fallback (winner = highest completion rate) used when LLM fails.

**`src/core/persona_hydrator.py`** — `RawPersona` → `EnrichedPersona` via LLM.

**`src/api/gemini_client.py`** — All LLM via OpenRouter. `generate_pro()` (vision + reasoning, supports `image_data: bytes`), `generate_flash()` (text-only). Has `tenacity` retry.

**`src/utils/schemas.py`** — `RawPersona`, `EnrichedPersona` Pydantic models. Key `EnrichedPersona` fields: `digital_literacy`, `purchasing_power_tier`, `primary_device`, `scam_vulnerability`, `monthly_income_inr`, `family_size`, `existing_health_conditions`, `employer_type`, `current_insurance`, `emi_comfort`.

**`src/utils/config.py`** — `google/gemini-2.5-pro` for both models (overridable via env). `BASE_DIR` resolves to repo root.

**`src/data/embedding_index.py`** — `PersonaEmbeddingIndex`. Loads `data/persona_embeddings.npy` + `data/persona_uuid_index.npy` (200K×384 float32). Built by `python3 build_embeddings.py` (~15-20 min, ~307MB).

**`src/data/loader.py`** — `PersonaDataLoader`. DuckDB (`data/apriori.db`, ~4.7GB). Three-tier persona selection: semantic search → keyword LIKE filter → random sample.

### DAG Config Format

`product_flow/<product>/dag_config.json`. Node types: `LINEAR`, `BRANCH`, `OPTIONAL_JUNCTION`, `TERMINAL`. `allow_drop_off: false` for mandatory B2B flows, `true` for organic D2C funnels.

### API Endpoints

```
POST   /api/v1/auth/signup
GET    /api/v1/assets/
POST   /api/v1/assets/upload
POST   /api/v1/simulations/dag/run          # single-flow streaming NDJSON
POST   /api/v1/simulations/multiflow/run    # multi-flow comparison streaming NDJSON
GET    /api/v1/figma/connection              # check Figma connection status
GET    /api/v1/figma/auth/initiate           # redirect to Figma OAuth consent
GET    /api/v1/figma/callback                # OAuth callback (Figma redirects here)
DELETE /api/v1/figma/connection              # disconnect Figma
GET    /api/v1/figma/files/{fileKey}         # list pages in a Figma file
GET    /api/v1/figma/files/{fileKey}/pages/{pageId}  # list frames in a page
POST   /api/v1/figma/export                  # get temporary image URLs for frames
POST   /api/v1/figma/project-source          # confirm frames + upload to Cloudinary
GET    /health
```

`POST /api/v1/simulations/dag/run` body:
```json
{
  "dag_config_path": "product_flow/loop_health/dag_config.json",
  "target_group": "mid-income salaried employees at tech companies in Bengaluru",
  "num_personas": 10,
  "max_concurrent": 3,
  "expected_completion_rate_pct": 45.0,
  "simulation_intent": { "intent_narrative": "...", "channel": "organic", "urgency_level": "medium" }
}
```

`POST /api/v1/simulations/multiflow/run` body:
```json
{
  "flows": [
    { "dag_config_path": "product_flow/blink_money/flow1/dag_config.json", "flow_label": "Flow A" },
    { "dag_config_path": "product_flow/blink_money/flow2/dag_config.json", "flow_label": "Flow B" }
  ],
  "target_group": "mid-income salaried employees at tech companies in Bengaluru",
  "num_personas": 10,
  "max_concurrent": 3,
  "simulation_intent": { "intent_narrative": "...", "urgency_level": "medium" }
}
```

### Streaming Events — Single Flow (`dag/run`)

`{"type": "<event>", "data": {...}}` — event sequence: `started` → `personas_loaded` → `persona_complete ×N` → `insights_ready` → (or `error`).

`insights_ready` includes: `summary`, `plan_distribution`, `addon_adoption`, `funnel_drop_off`, `screen_metrics`, `executive_summary`, `design_recommendations`, `behavioral_insights`, `segment_analysis`, `persona_journeys`, `drop_off_analysis`, `completion_analysis`, `playbook_insights`, `visual_design_analysis`, `power_users`, `flow_assessment`, `persona_details`.

### Streaming Events — Multi-Flow (`multiflow/run`)

Event sequence: `multiflow_started` → `personas_loaded` → [per flow: `flow_started` → `persona_complete ×N` (tagged with `flow_id`) → `flow_insights_ready`] → `comparison_ready` (skipped for single flow) → (or `error` with `flow_id`).

`comparison_ready` includes: `comparison_id`, `flows_compared`, `winner`, `scorecards`, `dimension_comparisons`, `segment_winners`, `where_each_excels`, `where_each_falls_short`, `cross_pollination`, `recommendation`.
