# Apriori – AI-Powered Consumer Simulation Engine

Apriori simulates **synthetic Indian personas** traversing product onboarding flows (defined as DAGs) to predict real-user behaviour before launch: completion rates, plan choices, friction points, drop-off patterns.

**Output:** PM/PD-ready insights JSON — completion funnel, plan distribution, per-screen trust/clarity/value scores, LLM-generated design recommendations, and persona journey narratives.

---

## Architecture

```
POST /api/v1/simulations/dag/run
        │
        ▼
SimulationOrchestrator (LangGraph StateGraph)
  ├── load_and_hydrate_personas  — RawPersona → EnrichedPersona (LLM)
  ├── dispatch_simulations       — Send() fan-out: one sub-graph per persona (parallel)
  │     └── simulate_persona     — DAGFlowSimulator.simulate_journey() per persona
  └── generate_insights          — Quantitative metrics + LLM qualitative synthesis
        │
        ▼
StreamingResponse (application/x-ndjson)
  started → personas_loaded → persona_complete ×N → insights_ready
```

- **Personas** are loaded from DuckDB (HuggingFace Nvidia Nemotron Personas India), filtered by target group, then enriched by an LLM (psychographics, income, device, etc.).
- **DAG flows** are defined in `product_flow/<product>/dag_config.json` (nodes = screens, choices = branches).
- **Per-persona simulation** runs in parallel via LangGraph `Send()`; each persona walks the DAG with vision + text LLM calls (screen image + persona profile).
- **Insights** are two-phase: (1) deterministic metrics (completion rate, plan distribution, drop-off by screen, friction), (2) LLM synthesis (design recommendations, behavioral insights, segment analysis, persona journeys, executive summary).

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Start API server
uvicorn app:app --reload --port 8000

# Health check
curl http://localhost:8000/health

# Quick import check
python3 -c "from app import app; print('ok')"
```

---

## Debugging (breakpoints)

Use the built-in debugger so breakpoints hit when the server handles requests:

1. **With reload** (code changes restart the server): Run **“FastAPI (debug with reload)”** from the Run and Debug panel (Ctrl+Shift+D / Cmd+Shift+D). Set breakpoints in `app.py`, route handlers, `src/core/*`, etc. The debugger attaches to the uvicorn worker subprocess (`subProcess: true`).
2. **Without reload** (single process, simpler): Run **“FastAPI (debug, no reload)”**. All breakpoints hit in the same process; restart the debug session to pick up code changes.

Ensure the workspace folder is the `backend` directory so `PYTHONPATH` and `app:app` resolve correctly.

---

## Environment Variables

Create `.env.local` in the project root:

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENROUTER_API_KEY` | **Yes** | LLM inference via OpenRouter |
| `FIREBASE_SERVICE_ACCOUNT_PATH` | No | Path to `firebase-credentials.json` |
| `FIREBASE_STORAGE_BUCKET` | No | Firebase Storage bucket name |
| `CLOUDINARY_CLOUD_NAME` | No | Cloudinary CDN |
| `CLOUDINARY_API_KEY` | No | Cloudinary API key |
| `CLOUDINARY_API_SECRET` | No | Cloudinary API secret |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/auth/signup` | Firebase user creation |
| `GET` | `/api/v1/assets/` | List uploaded asset folders |
| `POST` | `/api/v1/assets/upload` | Upload images to Firebase Storage |
| `POST` | `/api/v1/simulations/dag/run` | Run DAG simulation (streaming NDJSON) |
| `GET` | `/health` | Health check |

### Run DAG simulation

**Request** — `POST /api/v1/simulations/dag/run`:

```json
{
  "dag_config_path": "product_flow/loop_health/dag_config.json",
  "target_group": "mid-income salaried employees at tech companies in Bengaluru",
  "num_personas": 10,
  "max_concurrent": 3
}
```

**Response** — `application/x-ndjson` stream. Each line is `{"type": "<event>", "data": {...}}`:

| Event | When |
|-------|------|
| `started` | Simulation kicked off |
| `personas_loaded` | N personas hydrated |
| `persona_complete` | One persona finished their journey (×N) |
| `insights_ready` | Final PM/PD insights JSON (last event) |
| `error` | An error occurred |

---

## DAG flow config

Flows live under `product_flow/<product>/dag_config.json`. Node types:

- **LINEAR** — single path; choices typically `CONTINUE` or `DROP_OFF`
- **BRANCH** — multiple named choices (e.g. Base / Gold / Silver / Platinum)
- **OPTIONAL_JUNCTION** — optional add-ons (`with_addon` / `skip`)
- **TERMINAL** — end of flow

Top-level **`allow_drop_off`**: `false` for mandatory B2B HR enrollment; `true` for organic D2C funnel (personas may drop off at any step).

---

## Project structure

```
backend/
├── app.py                      # FastAPI app, routers, health
├── src/
│   ├── api/
│   │   ├── gemini_client.py    # OpenRouter LLM client (Pro + Flash, retries)
│   │   ├── routes/
│   │   │   ├── auth.py         # Signup
│   │   │   ├── assets.py      # List/upload assets
│   │   │   └── simulation.py  # POST /simulations/dag/run
│   │   ├── models/             # Request/response Pydantic models
│   │   ├── firebase/            # Firebase Auth + Storage
│   │   └── middleware/         # Auth middleware
│   ├── core/
│   │   ├── dag_flow.py         # DAGFlow, DAGNode, DAGChoice; dag_flow_from_dict()
│   │   ├── dag_flow_simulator.py  # DAGFlowSimulator — one persona through DAG
│   │   ├── langgraph_orchestrator.py  # SimulationOrchestrator (StateGraph)
│   │   └── persona_hydrator.py # RawPersona → EnrichedPersona (LLM)
│   ├── data/
│   │   └── loader.py           # PersonaDataLoader (DuckDB, HuggingFace)
│   └── utils/
│       ├── config.py           # BASE_DIR, models, env
│       └── schemas.py          # RawPersona, EnrichedPersona
├── product_flow/               # DAG configs + screenshots per product
│   └── loop_health/
│       └── dag_config.json
└── data/                       # DuckDB DB (e.g. apriori.db)
```

---

## Key components

- **`src/core/dag_flow.py`** — Data model for flows. `dag_flow_from_dict()` parses `dag_config.json`.
- **`src/core/dag_flow_simulator.py`** — Walks one persona through the DAG: vision analysis per screen, step decisions with prior context and accumulated friction, end-of-journey narrative.
- **`src/core/langgraph_orchestrator.py`** — LangGraph graph: load & hydrate personas → fan-out `simulate_persona` → fan-in `generate_insights`. Checkpointing via `MemorySaver`; streaming events for NDJSON.
- **`src/core/persona_hydrator.py`** — Enriches raw personas with psychographics (digital_literacy, purchasing_power_tier, employer_type, etc.) via LLM.
- **`src/api/gemini_client.py`** — All LLM calls via OpenRouter; vision + text (Pro) and text-only (Flash); semaphore for concurrency; tenacity retries.
- **`src/data/loader.py`** — Loads personas from DuckDB (`data/apriori.db`), optionally from HuggingFace Nvidia Nemotron Personas India; filters by occupation/segment/keywords.

---

## Persona data

- **Source:** DuckDB at `data/apriori.db` (~4.7GB), or HuggingFace dataset `nvidia/Nemotron-Personas-India`.
- **RawPersona** → **EnrichedPersona** adds: `digital_literacy`, `purchasing_power_tier`, `primary_device`, `scam_vulnerability`, `monthly_income_inr`, `family_size`, `existing_health_conditions`, `employer_type`, `current_insurance`, `emi_comfort`, etc.

---

## Docs

- API docs (Swagger): `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
