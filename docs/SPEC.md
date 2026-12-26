# Project Spec

You are building an intermediate-level customer support agent. Keep the code
simple, in the standard LangGraph docs style. No extra features or abstractions.

FIRST: save this whole brief as docs/SPEC.md. Re-read it before each phase.

## PROJECT
Stack: LangGraph, LangChain with Gemini (langchain-google-genai), SQLite,
Qdrant, Neo4j, Mem0, FastAPI, Streamlit. No OpenAI.
Graph: START -> load_memory -> chatbot <-> tools; chatbot -> save_memory -> END
Tools: search_docs, query_graph, get_order, create_ticket, issue_refund,
human_assistance. The last two call interrupt() inside the tool.
No authentication: user_id is a demo value passed in the run config.
Phases: 1 basic agent, 2 human in the loop, 3 RAG and knowledge graph,
4 API and UI, 5 memory, 6 evals.

## FOLDERS
app/ (config, state, graph, tools, db, rag, kg, memory, ingest, main)
data/ (docs/, seed.sql, graph.cypher), tests/, evals/, ui/

## PHASE 1
NOW BUILD PHASE 1 ONLY. Stop after each step, tell me what to run and what
I should see, and wait for me to say "continue".

1a. Folders, requirements.txt (pinned), .env.example, .gitignore, config.py.
    Put GEMINI_API_KEY and GEMINI_MODEL in .env. Check Google's current docs
    for a valid model name (try gemini-3.5-flash-lite).
    Write a small script proving Gemini returns a tool call.

1b. db.py and data/seed.sql with tables users, orders, order_items, tickets,
    refunds, approvals. Seed dates relative to today, so tests don't expire.
    u1: ORD-1001 delivered 3 days ago, ORD-1002 delivered 2 days ago,
    ORD-1003 in transit, ORD-1005 delivered 40 days ago.
    u2: ORD-1004.
    tickets and refunds have a unique tool_call_id column.

1c. tools.py with get_order and create_ticket. Read user_id from the run
    config, never from model arguments. A user sees only their own orders.
    state.py with messages (add_messages) and memories.
    graph.py with chatbot, ToolNode and tools_condition, using InMemorySaver.
    Leave memory nodes for Phase 5.
    Do not alter or trim the AI message returned by Gemini.
    Add a terminal chat loop, pytest tests for both tools (including u1
    asking for ORD-1004), and 5 questions with expected tools in
    evals/questions.jsonl.

## RULES
Never print or commit the API key. If a library API is unclear, check its
official docs instead of guessing.
