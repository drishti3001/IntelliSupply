# Agentic AI

This folder contains the **IntelliSupply orchestrator** a LangGraph state machine that routes natural-language questions about **inventory** and **logistics** to the right backend, applies role-based access control (RBAC), handles human-in-the-loop (HITL) clarifications, and returns a normalized JSON response.

Entry points:

- **CLI** — `main.py` (interactive loop)
- **API** — invoked through the unified FastAPI gateway via `run_orchestrator()` in `orchestrator/graph.py`

---

## What the orchestrator does

The orchestrator sits between the user and two retrieval backends:

| Domain | Backend | How it works |
|--------|---------|--------------|
| **Inventory** | PostgreSQL via NL-to-SQL | The raw user query is sent to an LLM that generates read-only SQL, executes it, and summarizes the rows. |
| **Logistics** | Neo4j Aura GraphDB | Queries are classified into one of six deterministic graph functions (order lookup, courier route, etc.) or a dynamic Cypher fallback. Structured parameters are assembled, authorized, and executed against the graph. |

On every turn the orchestrator:

1. **Normalizes** the query (language detection and translation to English).
2. **Resumes** any in-progress clarification conversation (HITL).
3. **Checks** a role-scoped semantic cache (Redis) to avoid redundant work.
4. **Detects domain** (`inventory` vs `logistics`) and enforces coarse RBAC.
5. **Routes** to either the short inventory path or the full logistics pipeline.
6. **Authorizes** task and resource access (courier self-scope, order ownership, etc.).
7. **Executes** the appropriate RAG backend.
8. **Formats** a unified JSON response and optionally **caches** successful answers.

All nodes share a single `AgentState` object (`orchestrator/state.py`) that is threaded through the graph.

---

## LLM and model calls

The orchestrator itself does not expose LangChain-style "tools." Instead, it calls LLMs and external models at specific stages. Non-LLM steps (keyword domain detection, regex entity extraction, deterministic Cypher functions) run without a model.

### NVIDIA API (OpenAI-compatible)

Configured via `integrations/llm_client.py` (`NVIDIA_API_KEY`, `GRAPH_LLM_MODEL`, default `meta/llama-3.1-8b-instruct`).

| Stage | Module | Model | Purpose |
|-------|--------|-------|---------|
| Logistics task classification | `orchestrator/intent_task_classifier.py` | `GRAPH_LLM_MODEL` | Choose one of six deterministic logistics tasks, or signal `out_of_scope` for the dynamic GraphDB fallback. |
| Natural-language answer (logistics) | `orchestrator/answer_generation.py` | `ANSWER_LLM_MODEL` or `GRAPH_LLM_MODEL` | Turn graph result rows into a concise business answer. Falls back to `response_synthesis.py` on failure. |
| SQL generation (inventory) | `rag/inventory/chatbot/sql_generator.py` (via `integrations/sql_bridge.py`) | `meta/llama-3.1-8b-instruct` | Generate read-only SQL from the user question. |
| SQL result summarization (inventory) | `integrations/sql_bridge.py` | `meta/llama-3.1-8b-instruct` | Summarize SQL rows into a short natural-language answer. |
| Dynamic Cypher generation (logistics fallback) | `rag/aura_graphdb/aura_dynamic_cypher.py` (via `integrations/aura_bridge.py`) | NVIDIA chat model | Generate read-only Cypher for queries no deterministic task can answer. |

### Hugging Face Inference API

Configured via `integrations/language.py` (`HF_TOKEN`).

| Stage | Model (default) | Purpose |
|-------|-----------------|---------|
| Language detection | `papluca/xlm-roberta-base-language-detection` | Detect query language before processing. |
| Translation to English | `facebook/mbart-large-50-many-to-many-mmt` | Normalize non-English queries in `init_state`. |

Supported languages: `en`, `es`, `fr`, `hi`, `ta`, `ml`.

### Deterministic (no LLM)

These stages use rules, regex, or pre-built graph functions instead of an LLM:

- **Domain detection** — keyword matching in `orchestrator/rbac_coarse.py`
- **Entity extraction** — regex patterns in `context/entity_extractor.py`
- **Entity resolution** — GraphDB lookups in `orchestrator/entity_resolution_node.py`
- **Logistics graph functions** — fixed Cypher in `rag/aura_graphdb/` (via `integrations/aura_bridge.py`)
- **Answer fallback** — rule-based synthesis in `orchestrator/response_synthesis.py`

---

## LangGraph workflow

The graph is built and compiled in `orchestrator/graph.py`. Every node is wrapped with `traced_node()` for observability.

### Workflow diagram

```mermaid
flowchart TD
    START([START]) --> init_state

    init_state --> clarification_router

    clarification_router -->|new query or domain answer| semantic_cache_lookup
    clarification_router -->|intent or parameter HITL resume| entity_extraction
    clarification_router -->|attempts exceeded| response_formatter

    semantic_cache_lookup -->|cache hit| response_formatter
    semantic_cache_lookup -->|cache miss| coarse_authorization

    coarse_authorization -->|inventory domain| inventory_nlsql
    coarse_authorization -->|logistics domain| entity_extraction
    coarse_authorization -->|clarification / access denied / failed| response_formatter

    inventory_nlsql --> rag_executor
    rag_executor --> response_formatter

    entity_extraction --> intent

    intent -->|needs clarification| response_formatter
    intent -->|task resolved| entity_resolution

    entity_resolution --> authorize

    authorize -->|denied| response_formatter
    authorize -->|allowed or deferred| parameter_preparation

    parameter_preparation -->|missing params / clarification| response_formatter
    parameter_preparation -->|ready| rag_executor

    response_formatter --> semantic_cache_store
    semantic_cache_store --> END([END])
```

### Main path (new query, cache miss)

```
init_state
  → clarification_router
  → semantic_cache_lookup          (miss)
  → coarse_authorization
  → [domain split]
       inventory  → inventory_nlsql → rag_executor → response_formatter → semantic_cache_store → END
       logistics  → entity_extraction → intent → entity_resolution → authorize
                      → parameter_preparation → rag_executor → response_formatter → semantic_cache_store → END
```

### Inventory shortcut

Inventory queries **bypass** entity extraction, intent classification, entity resolution, and parameter preparation. NL-SQL consumes only the raw `user_query`, so those nodes add no value for inventory. Domain ownership stays with `coarse_authorization`; `inventory_nlsql` pins `domain=inventory` and `task=inventory_nlsql` before calling `rag_executor`.

### HITL (human-in-the-loop) resume paths

`clarification_router` is the single owner of resume routing:

| Clarification stage | Next node | Cache |
|---------------------|-----------|-------|
| New query | `semantic_cache_lookup` | checked |
| Domain answer | `semantic_cache_lookup` | checked |
| Intent answer | `entity_extraction` | bypassed |
| Parameter answer | `entity_extraction` | bypassed |
| Attempts exceeded | `response_formatter` | n/a |

### Conditional routing summary

| After node | Condition | Route to |
|------------|-----------|----------|
| `clarification_router` | `clarification_failed` | `response_formatter` |
| | stage = intent or parameter | `entity_extraction` |
| | otherwise | `semantic_cache_lookup` |
| `semantic_cache_lookup` | `cache_hit` | `response_formatter` |
| | miss | `coarse_authorization` |
| `coarse_authorization` | clarification / access denied / failed | `response_formatter` |
| | `coarse_domain == inventory` | `inventory_nlsql` |
| | otherwise | `entity_extraction` |
| `intent` | clarification needed or low confidence | `response_formatter` |
| | otherwise | `entity_resolution` |
| `authorize` | denied | `response_formatter` |
| | allowed or deferred | `parameter_preparation` |
| `parameter_preparation` | clarification / missing params / failed | `response_formatter` |
| | ready | `rag_executor` |

### Logistics tasks

Defined in `orchestrator/task_registry.py`:

| Task | Description |
|------|-------------|
| `order_lookup` | Status, route, courier, ETA for one order |
| `courier_orders` | Orders assigned to one courier |
| `courier_route` | Next stop, today's route, remaining stops |
| `recent_routes` | Most recent deliveries / latest orders |
| `delivery_days` | Available delivery dates |
| `hub_route` | Route between two hubs |
| `dynamic_graph_query` | LLM-generated Cypher fallback (ADMIN / LOGISTICS only) |

---

## Node reference

| Node | File | What it does |
|------|------|--------------|
| `init_state` | `init_node.py` | Bootstrap identity, restore sessions, detect/translate language to English. |
| `clarification_router` | `clarification_router_node.py` | Detect active HITL session, merge clarification answers, enforce attempt cap, route to cache or entity extraction. |
| `semantic_cache_lookup` | `semantic_cache_lookup_node.py` | Role-scoped Redis semantic cache lookup; fail-open on Redis errors. |
| `coarse_authorization` | `rbac_coarse.py` | Keyword domain detection, domain clarification HITL, domain-level RBAC. |
| `inventory_nlsql` | `graph.py` (inline) | Pin inventory domain/task and delegate to `rag_executor`. |
| `entity_extraction` | `entity_extraction_node.py` | Extract logistics entities (order ID, courier name, hubs, city, delivery day) via regex. |
| `intent` | `intent.py` | Classify logistics task via LLM; trigger intent clarification or route to `dynamic_graph_query`. |
| `entity_resolution` | `entity_resolution_node.py` | Resolve courier names and hub references to canonical GraphDB IDs. |
| `authorize` | `authorize_node.py` | Task-level and resource-level RBAC (ALLOW / DENY / DEFER). |
| `parameter_preparation` | `parameter_preparation_node.py` | Validate entities, select Aura function, build payload; trigger parameter clarification if needed. |
| `rag_executor` | `rag_executor.py` | Execute inventory NL-SQL, deterministic Aura function, or dynamic Cypher. |
| `response_formatter` | `response_formatter.py` | Normalize all terminal paths into unified JSON; call answer LLM or rule-based fallback. |
| `semantic_cache_store` | `semantic_cache_store_node.py` | Store successful, authorized, non-clarification responses in cache; fail-open. |

---

## File structure

```
agentic_ai/
├── main.py                          # CLI entry point and interactive HITL loop
├── logging_config.py                # Logging setup for the agent
│
├── orchestrator/                    # LangGraph workflow and business logic
│   ├── graph.py                     # Builds the graph, defines routing, exposes run_orchestrator()
│   ├── state.py                     # AgentState TypedDict shared by all nodes
│   ├── init_node.py                 # init_state node: identity, sessions, language normalization
│   ├── clarification_router_node.py # HITL resume routing and attempt cap
│   ├── semantic_cache_lookup_node.py
│   ├── semantic_cache_store_node.py
│   ├── rbac_coarse.py               # coarse_authorization node: domain detection + domain RBAC
│   ├── entity_extraction_node.py    # Regex entity extraction for logistics
│   ├── intent.py                    # intent node: task classification orchestration + dynamic fallback
│   ├── intent_task_classifier.py    # LLM logistics task classifier + keyword fallback
│   ├── intent_routing.py            # Candidate task narrowing from extracted entities
│   ├── entity_resolution_node.py    # Map courier/hub names to GraphDB IDs
│   ├── authorize_node.py            # Post-intent task and resource authorization
│   ├── parameter_preparation_node.py# Build Aura function name + payload; parameter HITL
│   ├── rag_executor.py              # Dispatch to sql_bridge or aura_bridge
│   ├── response_formatter.py        # Unified JSON response for all terminal paths
│   ├── answer_generation.py         # LLM natural-language answer from graph/SQL rows
│   ├── response_synthesis.py        # Rule-based answer fallback when LLM fails
│   ├── result_normalizer.py         # Normalize raw graph output for the answer layer
│   ├── task_registry.py             # Domains, tasks, keywords, confidence thresholds, RBAC rules
│   ├── tracing.py                   # Trace wrappers (traced_node, traced_route) for observability
│   ├── hitl_session.py              # Clarification session build/attach/restore/merge
│   ├── resource_rbac.py             # Resource-scoped authorization (courier self-scope, order ownership)
│   └── rbac/                        # Identity and role mapping
│       ├── courier_identity.py      # Resolve authenticated user → orchestrator identity
│       ├── role_mapper.py           # Map auth-layer roles to orchestrator RBAC roles
│       ├── session_context.py       # Logistics session merge and response session building
│       └── exceptions.py            # UnknownIdentityError, UnknownRoleError
│
├── integrations/                    # External service bridges
│   ├── llm_client.py                # Shared NVIDIA OpenAI client and model resolution
│   ├── sql_bridge.py                # Inventory NL-to-SQL execution (PostgreSQL)
│   ├── aura_bridge.py               # Aura GraphDB function and dynamic Cypher execution
│   └── language.py                  # Hugging Face language detection and translation
│
├── context/                         # Shared extraction and clarification helpers
│   ├── entity_extractor.py          # Core regex entity extraction (logistics only)
│   ├── clarification_manager.py     # Clarification prompts and question templates
│   └── self_scoped.py               # Courier self-scoped authorization helper
│
├── cache/                           # Redis-backed semantic cache
│   ├── semantic_cache.py            # High-level lookup/store API used by cache nodes
│   ├── cache_service.py             # Redis-safe get/set that fail open
│   ├── redis_client.py              # Redis connection wrapper and health check
│   ├── cache_key.py                 # Cache key generation (role + user scoped)
│   └── ttl_config.py                # TTL configuration for cache entries
│
└── observability/                   # Tracing, metrics, and prompt capture
    ├── node_payloads.py             # Normalize node state into telemetry payloads
    ├── prompt_capture.py            # Prompt logging for graph and dynamic Cypher
    ├── redaction.py                 # Sensitive data redaction utilities
    ├── state_metrics.py             # Lightweight state size metrics
    └── trace_events.py              # Trace event formatting (LLM, SQL, graph, entity resolution)
```

### Root files

| File | Role |
|------|------|
| `main.py` | Interactive CLI. Calls `run_orchestrator()`, prints results, and loops on clarification responses until the turn completes. |
| `logging_config.py` | Configures logging for the agentic AI package. |

### `orchestrator/`

The core of the system. `graph.py` wires all nodes into a compiled LangGraph app (`ORCHESTRATOR_APP`). `run_orchestrator()` builds initial state, assigns a trace ID, invokes the graph, and records trace timing.

| File | Role |
|------|------|
| `graph.py` | Graph construction, conditional routing functions, `inventory_nlsql_node`, public API. |
| `state.py` | Typed state schema: query, domain, task, entities, auth flags, cache, sessions, trace ID. |
| `init_node.py` | First node: language normalization, courier identity binding, session restore. |
| `clarification_router_node.py` | Single HITL resume owner; merges original query + user answer. |
| `semantic_cache_lookup_node.py` | Cache read; short-circuit to formatter on hit. |
| `semantic_cache_store_node.py` | Cache write after successful responses only. |
| `rbac_coarse.py` | Keyword domain detection (`inventory` / `logistics`), domain clarification, domain RBAC. |
| `entity_extraction_node.py` | Runs `EntityExtractor`, merges HITL entity state. |
| `intent.py` | Calls task classifier; handles intent clarification and dynamic fallback assignment. |
| `intent_task_classifier.py` | LLM prompt, few-shot examples, out-of-scope detection, keyword fallback. |
| `intent_routing.py` | Narrows candidate tasks based on extracted entities. |
| `entity_resolution_node.py` | Resolves `courier_name` → `courier_id`, hub names → numeric IDs via Aura. |
| `authorize_node.py` | ALLOW / DENY / DEFER authorization; sets `authorization_scope` for couriers. |
| `parameter_preparation_node.py` | Maps task → Aura function + payload; parameter clarification HITL. |
| `rag_executor.py` | Routes to `ask_inventory_sql`, `execute_aura_function`, or `execute_dynamic_cypher`. |
| `response_formatter.py` | Builds final JSON with status, answer, session, and clarification payloads. |
| `answer_generation.py` | LLM answer layer constrained to supplied result data only. |
| `response_synthesis.py` | Deterministic template-based answers when the LLM layer fails. |
| `result_normalizer.py` | Converts raw graph JSON into a shape suitable for answer generation. |
| `task_registry.py` | Single source of truth for domains, tasks, keywords, roles, confidence thresholds. |
| `tracing.py` | Wraps nodes and routes with trace logging and entity-resolution capture. |
| `hitl_session.py` | Clarification session lifecycle: build, attach, restore, merge entities/queries. |
| `resource_rbac.py` | Fine-grained authorization: order ownership, courier self-scope, hub access. |

### `integrations/`

| File | Role |
|------|------|
| `llm_client.py` | Shared NVIDIA OpenAI client; `get_client()` and `get_model()`. |
| `sql_bridge.py` | Calls `rag/inventory/chatbot/sql_generator` for SQL generation, executes against PostgreSQL, summarizes rows with LLM. |
| `aura_bridge.py` | Executes deterministic Aura graph functions and dynamic Cypher with tracing. |
| `language.py` | Hugging Face language detection and mbart translation to English. |

### `context/`

| File | Role |
|------|------|
| `entity_extractor.py` | Regex-based extraction of order IDs, courier names, hubs, cities, delivery days. |
| `clarification_manager.py` | Standard clarification question templates by type. |
| `self_scoped.py` | Helper for courier self-scoped data access patterns. |

### `cache/`

| File | Role |
|------|------|
| `semantic_cache.py` | Orchestrator-facing cache API (`semantic_lookup`, `semantic_store`). |
| `cache_service.py` | Low-level Redis get/set with graceful degradation. |
| `redis_client.py` | Connection pooling and health checks. |
| `cache_key.py` | Deterministic key generation from query + user + role. |
| `ttl_config.py` | Per-entry TTL settings. |

### `observability/`

| File | Role |
|------|------|
| `node_payloads.py` | Extracts structured payloads from node state for telemetry. |
| `prompt_capture.py` | Captures prompts sent to graph and dynamic Cypher paths. |
| `redaction.py` | Strips sensitive fields before logging. |
| `state_metrics.py` | Computes lightweight size metrics on state snapshots. |
| `trace_events.py` | Emits trace events for LLM I/O, SQL execution, graph queries, entity resolution. |

---

## Fallback behavior

The system is designed to degrade gracefully rather than fail hard:

| Layer | Fallback |
|-------|----------|
| Semantic cache | Fail-open: Redis errors → cache miss, pipeline continues. |
| Intent classifier | Keyword fallback when the LLM call fails. |
| Graph answer | Rule-based `response_synthesis.py` when `answer_generation.py` fails or returns empty output. |
| Dynamic Cypher | Returns a user-visible unavailable message on generation or execution failure. |
| Language detection | Defaults to English when Hugging Face is unavailable. |

---

## Related docs

- [Root README](../README.md)
- [structure.md](../structure.md)
