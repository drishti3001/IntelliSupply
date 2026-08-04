# IntelliSupply

**AI-native supply chain intelligence** unified inventory planning, demand forecasting, last-mile dispatch, and conversational operations across databases, knowledge graphs, and ML models.

IntelliSupply helps supply chain and logistics teams move from reactive firefighting to simulation-backed decisions. Instead of guessing what happens when demand spikes or replenishment is delayed, operators can run thousands of plausible futures, compare interventions side-by-side, and act with auditable evidence.

---

## Table of contents

- [The problem IntelliSupply solves](#the-problem-intellisupply-solves)
- [Features](#features)
- [Monte Carlo demand simulator — our USP](#monte-carlo-demand-simulator--our-usp)
- [Who is it for?](#who-is-it-for)
- [Setup](#setup)
- [Configuration](#configuration)
- [Workflow](#workflow)
- [File structure](#file-structure)
- [Testing](#testing)
- [Documentation](#documentation)
- [Security notes](#security-notes)

---

## The problem IntelliSupply solves

Supply chain operations sit at the intersection of two hard problems:

**Inventory planning under uncertainty.** Teams constantly face questions that spreadsheets cannot answer reliably:

- What if demand increases 25% next week?
- What if replenishment is delayed by five days?
- Should stock be transferred from another hub?
- Will an emergency reorder actually prevent a stockout?

Traditional planning tools give point estimates. Real demand is stochastic — forecasts have error, replenishment arrives late, and promotions create spikes. Without quantifying that uncertainty, teams either overstock (tying up capital) or understock (losing sales and customer trust).

**Last-mile logistics optimization.** Dispatch is more than shortest-path routing. Which courier should take which cluster of orders? Which stop should come next given current workload and historical patterns? When will each delivery actually arrive? Static rules and map APIs alone miss the learned behavior embedded in operational history.

IntelliSupply unifies both problems in one platform: **simulation-backed inventory planning** plus **ML-driven last-mile dispatch**, wrapped in an operator UI and agentic copilots that answer operational questions in natural language.

---

## Features

| Area | What it does |
|------|----------------|
| **Monte Carlo + DES planning** | Generates thousands of demand/replenishment scenarios and simulates day-by-day inventory outcomes |
| **Intervention ranking** | Compares transfers, expedited orders, and safety-stock changes before execution |
| **Scenario what-ifs** | Natural-language or structured patches (demand spikes, delays, promotions) |
| **Demand forecasting** | Regional package demand with lags, rolling stats, and calendar features |
| **Order clustering** | Groups nearby deliveries via DBSCAN on geospatial features |
| **Courier assignment** | Maps clusters to couriers via historical assignments or live nearest-available matching |
| **Route sequencing** | LightGBM ranker predicts next stop / full route from courier state (LaDe-trained) |
| **ETA prediction** | Estimates delivery time in minutes with spatial, temporal, and workload features |
| **Inventory Q&A** | Natural language → SQL over Postgres (products, warehouses, hubs) |
| **Logistics GraphRAG** | Neo4j knowledge graph + LLM-generated Cypher (hubs, couriers, orders, routes) |
| **Agentic orchestration** | LangGraph routes queries to inventory or logistics specialist agents |
| **Automation policies** | Auto-approve and execute certain interventions with audit logs |
| **Operator UI** | React dashboard: overview KPIs, inventory, logistics map, planning simulation, copilot sidebar |

---

## Monte Carlo demand simulator — our USP

Most planning tools produce a single forecast and a single recommendation. IntelliSupply's differentiator is **probabilistic planning**: it does not ask the LLM to guess outcomes — it **simulates** them.

### How it works

1. **Base state assembly** — Merges precomputed analytics (demand history, forecasts, inventory health, replenishment orders, risk scores) into a unified planning state for a hub–product–category scope.

2. **Scenario application** — User assumptions (e.g., +25% demand, 5-day replenishment delay) are applied as fixed patches. Stochastic variables are sampled separately so cause and effect stay auditable.

3. **Monte Carlo world generation** — The engine generates **N independent "worlds"** (default 1,000 in CLI, 100 via API), each representing one plausible future:
   - **Daily demand** is sampled from a normal distribution around the scenario forecast, with effective coefficient of variation combining historical demand volatility and forecast uncertainty.
   - **Replenishment arrival day** is sampled using historical delay statistics (hub–product–category level, with fallbacks to broader aggregates).

4. **Discrete event simulation (DES)** — Each world is simulated day-by-day: replenishment arrives, demand is consumed, stockouts and safety-stock breaches are tracked.

5. **Outcome aggregation** — Across all worlds the system computes:
   - Stockout probability
   - Average ending inventory, shortage volume, days below safety stock
   - Best-case, most-likely, and worst-case worlds
   - Risk signals (high stockout risk, excess inventory, late replenishment risk)

6. **Intervention re-simulation** — Candidate decisions (inventory transfer, expedite replenishment, adjust safety stock) are applied, worlds are regenerated with the same seed for fair comparison, and outcomes are ranked by utility.

7. **LLM explanation** — A Groq-powered analyst report explains the simulation metrics — it does **not** invent numbers.

### Why this matters

| Traditional approach | IntelliSupply Monte Carlo |
|---------------------|---------------------------|
| Single forecast, single answer | Distribution of outcomes across thousands of worlds |
| "Trust the model" | Quantified stockout probability and risk signals |
| Recommendations without evidence | Before/after comparison for every intervention |
| Black-box AI guesses | LLM explains simulation results, not fabricates them |

This makes planning decisions **defensible, reproducible, and explainable** — critical for ops teams who need to justify transfers, expedited orders, or safety-stock changes to finance and leadership.

---

## Who is it for?

| Business type | Primary use case |
|---------------|------------------|
| **E-commerce / retail fulfillment** | Multi-hub inventory, stockout prevention, transfer decisions |
| **3PL / last-mile logistics** | Courier dispatch, route sequencing, ETA prediction |
| **Grocery / perishable goods** | High stockout cost, safety-stock tuning under volatile demand |
| **Electronics / multi-category retail** | Category-level demand volatility and replenishment delay risk |
| **Regional distribution networks** | Hub-to-hub transfers, replenishment planning across locations |
| **Supply chain ops & planning teams** | What-if scenario analysis, audit trails, automation policies |

The demo dataset models **46 hubs**, **100 products**, and **5 categories** (Electronics, Clothing, Groceries, Toys, Furniture) — representative of a mid-size regional distributor.

---

## Setup

### Prerequisites

| Requirement | Notes |
|-------------|--------|
| **Python 3.12+** | Agents, RAG, ML, and planning pipeline |
| **Node.js 18+** | Frontend (`frontend/app`) |
| **NVIDIA API key** | Agents and GraphRAG via [NVIDIA NIM](https://build.nvidia.com/) |
| **Groq API key** | Planning scenario understanding and LLM explanations |
| **Postgres** | Inventory NL-to-SQL (Supabase direct URL) |
| **Neo4j 5.x** (optional) | Logistics GraphRAG; agents fall back to route/ETA ML without it |
| **Redis** (optional) | Semantic cache for agent responses |
| **Trained artifacts** | `route_ranker.pkl`, `eta_lightgbm_model.pkl`, demand model |
| **Planning CSV data** | Generated locally via offline analytics pipeline (not in git) |

### 1. Clone and create a Python environment

```bash
git clone <repo-url>
cd IntelliSupply
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .\.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
```

### 2. Environment file

Copy the example and fill in secrets (never commit `.env`):

```bash
cp .env.example .env
# Edit .env with your keys
```

For the frontend, set `VITE_API_URL` in root `.env` or copy `frontend/app/.env.example` to `frontend/app/.env.local`.

See [Configuration](#configuration) for the full variable list.

### 3. Start the unified API gateway

```bash
python FastAPI/run.py
```

Open http://127.0.0.1:8000/docs — health, route, demand, ETA, planning, and copilot endpoints.

### 4. Start the frontend

```bash
cd frontend/app
npm install
npm run dev
```

Open the URL Vite prints (typically http://localhost:5173).

| Route | Page |
|-------|------|
| `/` | Landing |
| `/logistics` | Logistics map, shipments, AI copilot |
| `/inventory` | Stock and warehouse views |
| `/planning` | Monte Carlo inventory planning simulation |
| `/overview` | KPI dashboard |
| `/courier` | Courier dashboard |
| `/admin/*` | Admin analytics and user management |

Build for production: `npm run build` then `npm run preview`.

### 5. Run the agent CLI (optional)

```bash
cd agentic_ai
python main.py
```

### 6. Run the planning pipeline CLI (optional)

Requires locally generated CSV data under `Inventory_intelligence_agent/data/`:

```bash
python Inventory_intelligence_agent/scripts/run_planning_pipeline.py \
  --hub-id 0 --product-id P0001 --category Electronics \
  --simulation-date 2024-01-31 --n-worlds 100 --auto-select-all
```

### Other services

```bash
# Inventory NL-to-SQL chatbot (requires DATABASE_URL + NVIDIA_API_KEY)
cd rag/inventory && python -m chatbot.chatbot

# Full dispatch pipeline demo (cluster → assign → sequence → map)
python -m ml_services.route_prediction.full_pipeline.run_demo

# Neo4j graph load (one-time)
cd rag && python -m aura_graphdb.aura_constraints && python -m aura_graphdb.aura_reseed

# Tests
pytest -v
```

---

## Configuration

All services load a **single** root [`.env`](.env.example) via [`config/env.py`](config/env.py).

### Auth & server

```env
JWT_SECRET=change-me-to-a-long-random-string
JWT_EXPIRE_MINUTES=1440
HOST=127.0.0.1
PORT=8000
RELOAD=false
CORS_ALLOWED_ORIGINS=http://localhost:5173
```

### Databases

```env
# Inventory Postgres (NL-to-SQL)
DATABASE_URL=postgresql+psycopg2://user:password@host:5432/dbname

# Neo4j Aura (logistics graph)
NEO4J_AURA_URI=neo4j+ssc://YOUR_INSTANCE.databases.neo4j.io
NEO4J_AURA_USER=your_aura_user
NEO4J_AURA_PASSWORD=your_aura_password
NEO4J_AURA_DATABASE=neo4j

# Supabase (one-time graph load)
SUPABASE_DB_HOST=your-project.pooler.supabase.com
SUPABASE_DB_PORT=6543
SUPABASE_DB_NAME=postgres
SUPABASE_DB_USER=postgres.your_project_ref
SUPABASE_DB_PASSWORD=your_supabase_password
```

### LLM providers

```env
# NVIDIA NIM — agents, GraphRAG, NL-to-SQL
NVIDIA_API_KEY=your_nvidia_api_key
GRAPH_LLM_MODEL=meta/llama-3.1-8b-instruct

# Groq — planning scenario understanding + explanations
GROQ_API_KEY=your_groq_api_key
# GROQ_MODEL=llama-3.1-8b-instant
```

### ML model paths

```env
# Defaults shown; override if needed
ROUTE_RANKER_MODEL=models/route_ranker.pkl
ETA_MODEL_PATH=models/eta_lightgbm_model.pkl
HF_DEMAND_FORECAST_URL=https://your-space.hf.space
HF_TOKEN=your_hf_token
```

### Frontend & cache

```env
VITE_API_URL=http://127.0.0.1:8000
VITE_DEMO_AUTH=true          # offline demo login fallback
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0
```

### Planning pipeline config

Defined in `Inventory_intelligence_agent/simulation_pipeline/recommendation_models.py` and overridable via API/CLI:

| Key | Default | Description |
|-----|---------|-------------|
| `planning_window_days` | 7 | Simulation horizon (API: 1–30 days) |
| `n_worlds` | 1000 (CLI) / 100 (API) | Monte Carlo world count |
| `random_seed` | 42 | Reproducible sampling |
| `skip_llm` | false | Use template explanations instead of Groq |
| `auto_select_all_decisions` | false (CLI) / true (API) | Simulate all generated interventions |

**Scenario patch types** (via natural language or structured JSON):

- `demand.demand_multiplier` — e.g., 1.25 = +25% demand
- `inventory.current_stock_delta`, `safety_stock_multiplier`
- `event.promotion`, `event.seasonality`, `event.epidemic`
- `replenishment.lead_time_days_delta`, `actual_delay_days_delta`, `quantity_ordered_delta`

**Decision types:** inventory transfer, expedite replenishment, increase/reduce safety stock, delay replenishment.

### Demo login accounts

After Supabase/Aura reseed:

| Email | Password | Role |
|-------|----------|------|
| `admin@intellisupply.com` | `admin123` | Admin |
| `inventory1@intellisupply.com` | `inventory123` | Inventory manager |
| `logistics1@intellisupply.com` | `logistics123` | Logistics |
| `courier1@intellisupply.com` | `courier123` | Courier |

---

## Workflow

### Architecture overview

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                         Frontend (React + Vite)                          │
│         Overview · Inventory · Logistics map · Planning · Copilot       │
└─────────────────────────────────┬───────────────────────────────────────┘
                                  │
┌─────────────────────────────────▼───────────────────────────────────────┐
│                      FastAPI unified gateway (port 8000)                 │
│    /planning · /route · /demand · /eta · /copilot · /automation · auth  │
└───────┬─────────────────┬──────────────────────┬────────────────────────┘
        │                 │                      │
        ▼                 ▼                      ▼
┌───────────────┐  ┌──────────────┐    ┌────────────────────────────────┐
│ Planning      │  │ Agentic AI   │    │ ML services                     │
│ Monte Carlo   │  │ LangGraph    │    │ Route ranker · ETA · Demand     │
│ + DES         │  │ NL-SQL ·     │    │ Cluster → assign → sequence     │
│               │  │ GraphRAG     │    │ → maps (OSRM/AMap)              │
└───────┬───────┘  └──────┬───────┘    └────────────────────────────────┘
        │                 │
        ▼                 ▼
┌───────────────┐  ┌──────────────┐
│ CSV analytics │  │ Postgres +   │
│ (offline)     │  │ Neo4j Aura   │
└───────────────┘  └──────────────┘
```

**Design principles:**

- The ranker decides *which stop comes next*; the routing engine decides *how to drive between stops*.
- LLMs explain simulation results — they do not invent inventory outcomes.
- Agents and APIs share the same inference code paths.

### Offline analytics pipeline

Before runtime planning, an offline pipeline generates precomputed CSV analytics under `Inventory_intelligence_agent/data/`:

| Stage | Output files |
|-------|-------------|
| 0 – Dataset prep | `planning_dataset.csv` |
| 1 – Demand analysis | `demand_daily.csv`, `demand_analysis_daily.csv` |
| 1.5 – Forecast training | `best_demand_forecasting_model.pkl` |
| 1.6 – Future forecasting | `demand_forecast_daily.csv` |
| 2 – Inventory health | `inventory_daily_snapshot.csv`, `inventory_health_daily.csv` |
| 2.5 – Replenishment | `replenishment_orders.csv` |
| 3 – Risk scoring | `inventory_risk_daily.csv` |
| (derived) | `replenishment_delay_stats.csv` |

These files are gitignored and must be generated or provided locally.

### Runtime planning pipeline (10 steps)

Orchestrated by `Inventory_intelligence_agent/simulation_pipeline/planning_pipeline.py`:

1. **Build base state** — Merge CSV sources into a `SimulationState` for the selected hub, product, and category.
2. **Scenario understanding** — Natural-language query → structured `ScenarioPatch` via Groq.
3. **Scenario state construction** — Apply patch to produce a modified `ScenarioState`.
4. **Monte Carlo world generation** — Sample N independent demand/replenishment futures.
5. **DES simulation** — Day-by-day inventory movement for each world.
6. **Outcome discovery** — Aggregate probabilities, risk signals, best/likely/worst cases.
7. **Decision generation** — Up to five candidate interventions (transfers, expedite, safety-stock changes).
8. **Decision simulation** — Re-run Monte Carlo + DES for each selected intervention.
9. **Ranking & recommendation** — Utility scoring with before/after comparison.
10. **LLM explanation** — Groq-generated analyst report from simulation metrics only.

Optional automation: policy evaluation → auto-execute approved decisions → audit log.

### Logistics dispatch pipeline

End-to-end last-mile workflow:

```text
Orders → DBSCAN clustering → Courier assignment → LightGBM route sequencing → ETA prediction → Map output
```

Entry point: `ml_services/route_prediction/full_pipeline/pipeline.py`

Demo: `python -m ml_services.route_prediction.full_pipeline.run_demo`

### Agentic orchestrator flow

```text
User query → Intent classification → Domain auth (RBAC)
          → Inventory agent (NL-to-SQL, demand ML)
          → Logistics agent (GraphRAG, route/ETA ML)
          → Response synthesis → Operator
```

Entry point: `agentic_ai/main.py` (CLI) or `/copilot` API (UI sidebar).

---

## File structure

```text
IntelliSupply/
├── README.md                          # This file
├── .env.example                       # Environment variable template
├── requirements.txt                   # Python dependencies
├── structure.md                       # Detailed file tree reference
│
├── config/                            # Shared configuration
│   ├── env.py                         # Single .env loader
│   ├── paths.py                       # Canonical repo paths
│   └── ml_api.py                      # ML model path resolution
│
├── FastAPI/                           # Unified API gateway
│   ├── run.py                         # Entry: python FastAPI/run.py
│   ├── main.py                        # FastAPI app + router registration
│   ├── routers/                       # auth, planning, automation, copilot, etc.
│   ├── services/                      # ML inference adapters
│   └── schemas/                       # Request/response models
│
├── frontend/app/                      # React + Vite + Tailwind operator UI
│   ├── src/
│   │   ├── pages/                     # Planning, Logistics, Inventory, Admin, etc.
│   │   ├── components/planning/     # Simulation panels, intervention ranking
│   │   └── lib/                       # API client, auth, planning types
│   └── package.json
│
├── Inventory_intelligence_agent/      # ★ Planning & Monte Carlo simulation
│   ├── data/                          # Precomputed CSV analytics (gitignored)
│   ├── scripts/
│   │   ├── run_planning_pipeline.py   # Full planning CLI
│   │   ├── run_baseline_simulation.py
│   │   └── run_decision_simulation.py
│   ├── simulation_pipeline/
│   │   ├── monte_carlo_world_generator.py  # Monte Carlo core
│   │   ├── baseline_des.py                 # Discrete event simulation
│   │   ├── planning_pipeline.py            # Main orchestrator
│   │   ├── outcome_discovery.py            # Outcome aggregation
│   │   ├── decision_generation.py          # Intervention candidates
│   │   ├── decision_simulation.py          # Re-simulation per decision
│   │   ├── scenario_understanding_agent.py # NL → scenario patch
│   │   └── llm_explanation.py              # Simulation-backed reports
│   └── technical_design_document.txt  # Full planning architecture
│
├── agentic_ai/                        # LangGraph orchestrator
│   ├── main.py                        # CLI entry
│   ├── orchestrator/                  # Intent routing, RBAC, graph nodes
│   ├── integrations/                  # LLM, SQL, Aura bridges
│   └── cache/                         # Redis semantic cache
│
├── ml_services/
│   ├── route_prediction/              # LightGBM ranker + dispatch pipeline
│   │   └── full_pipeline/             # cluster → assign → sequence → map
│   └── eta-prediction/                # ETA model training & inference
│
├── models/                            # Trained ML artifacts
│   ├── route_ranker.pkl
│   ├── eta_lightgbm_model.pkl
│   └── hf_space/                      # Hugging Face demand inference
│
├── rag/
│   ├── inventory/chatbot/             # NL-to-SQL over Postgres
│   ├── aura_graphdb/                  # Neo4j Aura GraphRAG
│   └── supabase/                      # Supabase connectors
│
└── tests/                             # pytest suite
```

### Key entry points

| Component | Entry point |
|-----------|-------------|
| API server | `python FastAPI/run.py` |
| Frontend | `cd frontend/app && npm run dev` |
| Agent CLI | `cd agentic_ai && python main.py` |
| Planning CLI | `Inventory_intelligence_agent/scripts/run_planning_pipeline.py` |
| Monte Carlo engine | `Inventory_intelligence_agent/simulation_pipeline/monte_carlo_world_generator.py` |
| Dispatch demo | `python -m ml_services.route_prediction.full_pipeline.run_demo` |

---

## Testing

Install dev dependencies and run the full suite from repo root:

```bash
pytest -v
```

Orchestrator tests:

```bash
cd agentic_ai
python -m tests.test_orchestrator
```

---

## Documentation

| Topic | Location |
|-------|----------|
| Planning architecture & Monte Carlo design | [Inventory_intelligence_agent/technical_design_document.txt](Inventory_intelligence_agent/technical_design_document.txt) |
| Route prediction, metrics, inference | [ml_services/route_prediction/README.md](ml_services/route_prediction/README.md) |
| Unified ML gateway | [FastAPI/README.md](FastAPI/README.md) |
| ETA prediction | [ml_services/eta-prediction/README.md](ml_services/eta-prediction/README.md) |
| Neo4j Aura + GraphRAG | [rag/aura_graphdb/readme.md](rag/aura_graphdb/readme.md) |
| Frontend app | [frontend/app/README.md](frontend/app/README.md) |
| Detailed file tree | [structure.md](structure.md) |

---

## Security notes

- Do **not** commit `.env`, API keys, or credentials.
- `full_pipeline/outputs/` and generated route maps are artifacts — safe to gitignore.
- Rotate keys if they were ever committed.

---

## License

No license file is specified in the repository root. Add one before public distribution.
