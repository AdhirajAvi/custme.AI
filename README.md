# Customer Support Agent

Intermediate-level customer support agent built with **LangGraph**, **Gemini** (`langchain-google-genai`), **SQLite**, **Qdrant**, **Neo4j**, **Mem0**, **FastAPI**, and **Streamlit**. No OpenAI API is used.

## What It Does
- Looks up a customer's own orders and refund statuses (single order or full list).
- Answers policy, shipping, warranty, troubleshooting, and FAQ questions from Qdrant (RAG).
- Answers structured product/component/issue/policy questions from Neo4j using fixed parameterized Cypher (the model never writes Cypher).
- Creates idempotent support tickets in SQLite.
- Handles full refund requests and escalations with human-in-the-loop `interrupt()` pauses, separate admin approval UI, non-resuming admin status updates, and duplicate-pending protection across threads.
- Stores per-user durable preferences and past product issues in Mem0 (Qdrant `customer_memory` collection) with strict `user_id` filtering.

## Graph Flow
```mermaid
flowchart LR
    START([START]) --> LM[load_memory]
    LM --> CB[chatbot]
    CB -->|"Send('tools', [call]) per call"| T["tools (ToolNode)"]
    T --> CB
    CB -->|no tool calls| SM[save_memory]
    SM --> END([END])
```

- `load_memory` searches Mem0 by `user_id` from the run config and replaces `state["memories"]`.
- `chatbot` prepends today's date, system instructions, and background memories, returning Gemini's `AIMessage` unmodified.
- `tools` uses the standard `ToolNode(TOOLS)` with one `Send("tools", [call])` per tool call.
- `save_memory` runs once per completed turn (never twice on resume) and stores only the latest user message and final reply.
- Checkpoints are persisted in `data/checkpoints.db` (separate from `data/support.db`).

## Tools (6)
| Tool | Purpose | Key Rules |
| --- | --- | --- |
| `search_docs(query)` | RAG over `data/docs/*.md` in Qdrant (`support_docs`) | Top 4 chunks with `text`, `source`, `score`; readable error if down |
| `query_graph(product, symptom=None)` | Structured Neo4j lookup | Fixed parameterized Cypher; readable error if down |
| `get_order(order_id=None)` | Look up one order or list all user orders | `user_id` from run config only; includes `products` and `refund_status` |
| `create_ticket(subject, description, order_id=None)` | Create a support ticket in SQLite | Idempotent on `tool_call_id`; checks order ownership |
| `issue_refund(order_id, reason)` | Request a full refund with admin approval | Read-only check before `interrupt()`; delivered within 7 days; no duplicate pending or already-refunded orders |
| `human_assistance(query)` | Escalate to a human admin | Calls `interrupt()` and returns the admin reply |

## Setup & Run (Windows PowerShell)
Python interpreter used throughout: `Python 3.11.9`.

```powershell
# 1. Install pinned dependencies
python -m pip install -r requirements.txt

# 2. Configure environment (never commit .env)
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY (and confirm GEMINI_MODEL, QDRANT_URL, NEO4J_*)

# 3. Start Qdrant and Neo4j
docker compose up -d

# 4. Initialize SQLite, ingest docs into Qdrant, and load the Neo4j graph
python -m app.db
python -m app.ingest
python -m app.kg
```

Run the stack (3 terminals, same Python interpreter):
```powershell
# Terminal 1: FastAPI backend (http://127.0.0.1:8000)
python -m uvicorn app.main:app --reload

# Terminal 2: Customer Chat UI
python -m streamlit run ui/chat.py

# Terminal 3: Admin Approvals UI
python -m streamlit run ui/approvals.py
```

Optional CLI chat loop (no API/UI needed):
```powershell
python -m app.graph
```

## Reset Demo Data
Stop the API/UI first, then delete the local SQLite files and re-seed:
```powershell
Remove-Item -ErrorAction SilentlyContinue data\support.db, data\checkpoints.db, data\checkpoints.db-wal, data\checkpoints.db-shm, data\mem0_history.db
python -m app.db
```
To re-ingest docs or reload Neo4j (both are idempotent):
```powershell
python -m app.ingest
python -m app.kg
```

## Demo Script
1. In **Customer Chat UI**, select **`u1`** and ask: *"Where is ORD-1003?"* → agent reports it is in transit.
2. Ask: *"Check ORD-1004."* → not found (belongs to `u2`).
3. Ask: *"Refund ORD-1001 because my mouse is defective."* → chat locks with **Pending admin review**.
4. In **Admin Approvals UI**, click **Send update** with *"Reviewing your request."* → note appears in chat without resuming.
5. Open **New chat** as `u1` and ask to refund `ORD-1001` again → no second approval card is created.
6. In **Admin Approvals UI**, click **Approve** (or **Reject**) → chat unlocks with the final reply.
7. Ask: *"Remember that I prefer express shipping."* → start a **New chat** as `u1` and ask *"What shipping speed do I prefer?"* → recalls express shipping; switch to `u2` and ask the same → no record.

## Tests & Evaluations
```powershell
# Unit & API tests (offline, fake model/memory, temp DBs)
python -m pytest -q

# Retrieval-only check against live Qdrant
python -m evals.check_retrieval

# Full 48-case evaluation (uses Gemini API, temp DBs, isolated Mem0 check)
python -m evals.run_evals

# Unseen-phrasing Bitext-50 evaluation (tool selection only, no judge)
python -m evals.run_bitext
```

### Own 48-case eval (`evals/results/summary.json`)
- **Cases**: `48` (`errors: 0`, `judge_errors: 0`)
- **Tool choice (flexible)**: exact set **`42/48` (`0.875`)**, macro F1 **`0.96`**
- **Tool choice (strict)**: exact set **`40/48` (`0.833`)**, macro F1 **`0.93`**
- **Retrieval (`12` cases)**: `Recall@4 = 1.0`, `MRR = 1.0`
- **Knowledge graph (`7` cases)**: `product_level_precision = 0.589`, `avg_recall = 1.0`
- **Answers (`48` scored)**: faithfulness **`4.94/5`**, relevance **`5.0/5`**
- **Isolated live Mem0 check**: `recall_ok = true`, `no_leak_ok = true`
- **HITL pytest**: `9 passed in 2.86s`

| Tool | Flex F1 | Strict F1 |
| --- | ---: | ---: |
| `search_docs` | 0.815 | 0.759 |
| `query_graph` | 0.947 | 0.824 |
| `get_order` | 1.000 | 1.000 |
| `create_ticket` | 1.000 | 1.000 |
| `issue_refund` | 1.000 | 1.000 |
| `human_assistance` | 1.000 | 1.000 |

### Bitext-50 unseen phrasing (`evals/results/bitext/summary.json`, tool selection only)
- **Cases**: `50` (`errors: 0`, `stopped_on_quota: false`) — 40 supported-intent, 10 unsupported-intent
- **Flexible**: exact set **`40/50` (`0.80`)**, 6-tool macro F1 **`0.615`**, 5-tool macro F1 (excl. `query_graph`) **`0.738`**
- **Strict**: exact set **`25/50` (`0.50`)**, 6-tool macro F1 **`0.401`**, 5-tool macro F1 (excl. `query_graph`) **`0.481`**
- **Flagged unbacked action claims**: `1` (`b44`, regex false positive; `0` real unbacked claims)

| Tool | Flex F1 | Strict F1 | Note |
| --- | ---: | ---: | --- |
| `search_docs` | 0.936 | 0.667 | recall `1.0` (flex) |
| `query_graph` | 0.000 | 0.000 | **Not measured** (0 expected, 0 actual); lowers 6-tool macro F1 |
| `get_order` | 0.813 | 0.690 | recall `1.0` |
| `create_ticket` | 1.000 | 0.333 | — |
| `issue_refund` | 0.000 | 0.000 | 0 expected, 6 actual (cancel/amount-match cases) |
| `human_assistance` | 0.941 | 0.714 | recall `1.0` |

*Dataset credit*: `bitext/Bitext-customer-support-llm-chatbot-training-dataset` on Hugging Face, license **`cdla-sharing-1.0`** (Community Data License Agreement – Sharing, Version 1.0).

## Folder Layout
```text
app/            config, state, db, rag, kg, ingest, memory, tools, graph, main
data/docs/      refund_policy, shipping, warranty, troubleshooting, account_faq (.md)
data/           seed.sql, graph.cypher (+ gitignored *.db* runtime databases)
ui/             chat.py, approvals.py (Streamlit)
tests/          40 offline pytest tests (conftest, tools, hitl, rag, kg, api, memory)
evals/          questions.jsonl, run_evals.py, check_retrieval.py, bitext_50.jsonl, run_bitext.py, results/
docs/SPEC.md    project specification and build status
docker-compose.yml
requirements.txt
```

## Known Limitations
- Cancellation requests or vague dollar-amount messages can open an `issue_refund` request (still blocked behind admin approval).
- No order cancellation tool exists.
- No payment processing: approving a refund records it in SQLite only.
- Demo `user_id` passed in requests/dropdown with no authentication or login.
- Small self-made 48-case eval set whose cases were used to refine the system prompt.
- Memory was mocked in the 48-case eval (live Mem0 recall/isolation was tested separately in a temp collection).
- LLM-as-a-judge scores are not fully reliable (occasional malformed JSON or harsh wording penalties).
- Knowledge graph precision (`0.589`) is product-level because `query_graph` returns all nodes for a matched product.
- The agent occasionally makes extra `search_docs` calls alongside the expected tool.
- Memory is saved only after a turn finishes (not while paused on an interrupt).
