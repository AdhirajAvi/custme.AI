# Project Spec

Intermediate-level customer support agent, deliberately simple, in the standard
LangGraph style. No extra features or abstractions.

## PROJECT
- **Stack**: LangGraph, LangChain with Gemini (`langchain-google-genai`), SQLite,
  Qdrant, Neo4j, Mem0, FastAPI, Streamlit. No OpenAI.
- **Target Graph**: `START -> load_memory -> chatbot <-> tools; chatbot -> save_memory -> END`
- **Tools (6)**: `search_docs`, `query_graph`, `get_order`, `create_ticket`,
  `issue_refund`, `human_assistance`. The last two call `interrupt()` inside the tool.
- **Auth**: No login. `user_id` is a demo value passed in `config["configurable"]["user_id"]`.
- **Phases**:
  1. Basic agent (done)
  2. Human in the loop (done)
  3. RAG and knowledge graph (done)
  4. API and UI (done)
  5. Memory (done)
  6. Evals and README (done)

## FOLDERS
`app/` (`config`, `state`, `graph`, `tools`, `db`, `rag`, `kg`, `memory`, `ingest`, `main`)
`data/` (`docs/`, `seed.sql`, `graph.cypher`, `*.db*` gitignored), `tests/`, `evals/`, `ui/`

## AS BUILT (PHASES 1-4)
- **Phase 1 — Basic agent**:
  - `app/config.py` loads Gemini, embedding, Qdrant, and Neo4j settings from `.env`.
  - `app/db.py` + `data/seed.sql` create SQLite tables `users`, `orders`, `order_items`,
    `tickets`, `refunds`, `approvals` with relative dates (`u1`: `ORD-1001`..`ORD-1003`,
    `ORD-1005`; `u2`: `ORD-1004`). `tickets` and `refunds` have unique `tool_call_id`.
  - `app/state.py` defines `State` with `messages` (`add_messages`) and `memories: list[str]`.
  - `app/tools.py` enforces `user_id` from run config only.
  - Gemini `AIMessage` responses are never trimmed or altered.
- **Phase 2 — Human in the loop**:
  - `SqliteSaver` persists checkpoints in `data/checkpoints.db` (separate from `data/support.db`).
  - `route_tools` emits `[Send("tools", [call]) for call in tool_calls]` or `END`, feeding
    the standard `ToolNode(TOOLS)`.
  - `issue_refund` checks eligibility read-only before `interrupt()` (full refund only,
    delivered within 7 days, no existing refund, admin approve/reject). No DB writes
    before `interrupt()`.
  - `human_assistance` calls `interrupt({"type": "help", ...})`.
  - Resuming uses `Command(resume={interrupt_id: value})`.
- **Phase 3 — RAG and knowledge graph**:
  - `docker-compose.yml` runs Qdrant (`v1.21.0`) and Neo4j (`2026.11.0`) with named volumes.
  - `data/docs/` contains 5 markdown docs matching `data/seed.sql` products and refund rules.
  - `app/ingest.py` splits by heading, embeds with Gemini (`gemini-embedding-2`, dim 768),
    and upserts idempotently into Qdrant collection `support_docs`.
  - `app/rag.py` exposes `search_docs_raw()` returning top 4 chunks (`text`, `source`, `score`).
  - `data/graph.cypher` defines standalone `MERGE` statements (`Product`, `Component`, `Issue`,
    `Solution`, `Policy`) loaded one statement at a time by `app/kg.py`.
  - `app/kg.py` exposes `query_graph_raw(product, symptom)` using fixed parameterized Cypher.
    The model never writes Cypher.
- **Phase 4 — API and UI**:
  - `app/main.py` (FastAPI) exposes `POST /chat`, `GET /threads/{thread_id}?user_id=`,
    `GET /pending`, `POST /update` (saves admin note without resuming), and `POST /resume`
    (thread-safe, duplicate-safe). The `approvals` table stays synced with checkpoints.
  - `ui/chat.py` and `ui/approvals.py` (Streamlit) talk only to the FastAPI server,
    auto-refresh every 3s, and disable customer input while pending admin review.
  - Pinned packages include `neo4j==6.3.1` and `qdrant-client==1.20.1` (ignore
    pre-installed `langchain-qdrant` conflict warning; it is not imported).

## PHASE 5 — MEMORY
- **5a (done)**: Pinned `mem0ai==2.2.1`, `httpx==0.29.0`, and `protobuf==5.29.6` (compatible
  with both `mem0ai==2.2.1` and `streamlit==1.41.1`). Built `app/memory.py` with self-hosted
  Mem0 using Gemini for LLM and embeddings (same `.env` settings, no OpenAI), Qdrant
  collection `customer_memory` (matching `EMBEDDING_DIM`), and `history_db_path` at
  `data/mem0_history.db` (ignored by `data/*.db*` in `.gitignore`). Smoke script
  `check_memory.py` adds a memory for `u1` and searches it as `u1` and `u2`.
- **5b (done)**: Wired graph `START -> load_memory -> chatbot <-> tools; chatbot -> save_memory -> END`
  keeping the `Send` tool route. `load_memory` searches using the latest user message filtered
  by `user_id` from run config and replaces `state["memories"]`. `chatbot` adds memories as
  background context only. `save_memory` saves only the latest customer message and final
  reply (with `custom_instructions` limiting extraction to preferences and past problems),
  handles failures gracefully, and runs once per turn (never twice on resume). Added
  `tests/conftest.py` (autouse fake memory), `tests/test_memory.py`, and memory questions
  (`q17`–`q19`) in `evals/questions.jsonl`.

## PHASE 6 — EVALS & README (COMPLETE)
- **6a (done)**: Expanded `evals/questions.jsonl` to 48 cases across all 6 tools, no-tool,
  multi-tool, follow-ups, unknown info, cross-user, and memory, with `acceptable_tools` and
  complete `expected_facts` from `data/graph.cypher`.
- **6b (done)**: Built `evals/run_evals.py` with isolated temp SQLite/checkpoint DBs,
  per-case mock memory, separate live Mem0 isolation check (`eval_customer_memory`),
  flexible & strict tool-choice F1, `Recall@4`/`MRR`, product-level KG precision/recall,
  Gemini judge (faithfulness & relevance), and HITL pytest reporting.
- **6c (done)**: Fixed judge JSON parsing with retries and separated `judge_error` from
  agent `error` so tool scoring keeps all 48 cases; added `--rejudge` for targeted re-judging;
  refined system prompt for multi-refund, follow-up, and no-memory cases; added Bitext-50
  unseen-phrasing eval (`evals/bitext_50.jsonl`, `evals/run_bitext.py`).
- **6d (done)**: Final `README.md` with architecture, setup/run commands, demo script,
  verified scores from `evals/results/summary.json` and `evals/results/bitext/summary.json`,
  and known limitations.

## STATUS
**COMPLETE** (Phases 1–6 done; 40/40 pytest tests passing on Python 3.11.9).

## RULES
- Never print or commit the API key or `.env`.
- Keep all tests passing on Python 3.11.9.
- If a library API is unclear, check its official docs instead of guessing.
