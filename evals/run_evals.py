import gc
import json
import re
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import Command

from app import db, memory as memory_module, tools
from app.config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    QDRANT_URL,
)
from app.graph import build_graph, make_checkpointer
from app.kg import query_graph_raw
from app.rag import search_docs_raw

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
EVAL_MEM0_COLLECTION = "eval_customer_memory"

ALL_TOOLS = [
    "search_docs",
    "query_graph",
    "get_order",
    "create_ticket",
    "issue_refund",
    "human_assistance",
]


def _retry(fn, retries: int = 4, base_delay: float = 2.0):
    last_exc = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_retryable = any(
                tok in msg for tok in ("429", "rate", "quota", "resource_exhausted", "timeout", "503")
            )
            if not is_retryable or attempt == retries - 1:
                raise
            delay = base_delay * (2**attempt)
            print(f"  [retry {attempt + 1}/{retries - 1} in {delay:.1f}s] {exc}")
            time.sleep(delay)
    raise last_exc


class CaseMemoryStore:
    """Per-case isolated in-memory store matching the Mem0 search/add interface."""

    def __init__(self, seed: dict[str, list[str]] | None = None):
        self.store: dict[str, list[str]] = {k: list(v) for k, v in (seed or {}).items()}
        self.saved: list[tuple[str, list[dict]]] = []

    def search(self, query: str, *, top_k: int = 5, filters: dict | None = None):
        uid = (filters or {}).get("user_id", "")
        return {"results": [{"memory": m} for m in self.store.get(uid, [])[:top_k]]}

    def add(self, messages: list[dict], *, user_id: str | None = None):
        self.saved.append((user_id or "", messages))


def _message_text(msg) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def _apply_setup(app_db: Path, user_id: str, setup: dict) -> None:
    if not setup:
        return
    with db.get_connection(app_db) as conn:
        if "pending_refund" in setup:
            pr = setup["pending_refund"]
            payload = {
                "type": "refund",
                "user_id": user_id,
                "order_id": pr["order_id"],
                "amount": 79.99,
                "reason": pr.get("reason", "Damaged"),
                "tool_call_id": "setup-pending-1",
            }
            conn.execute(
                """
                INSERT INTO approvals (thread_id, tool_call_id, user_id, action, payload, status)
                VALUES (?, ?, ?, 'refund', ?, 'pending')
                """,
                ("setup-thread", "setup-intr-1", user_id, json.dumps(payload)),
            )
        if "approved_refund" in setup:
            ar = setup["approved_refund"]
            order_row = conn.execute(
                "SELECT total_amount FROM orders WHERE id = ?",
                (ar["order_id"],),
            ).fetchone()
            amount = float(order_row["total_amount"]) if order_row else 0.0
            conn.execute(
                """
                INSERT INTO refunds (tool_call_id, user_id, order_id, amount, reason, status)
                VALUES (?, ?, ?, ?, ?, 'approved')
                """,
                ("setup-refund-1", user_id, ar["order_id"], amount, ar.get("reason", "Defective")),
            )
            payload = {
                "type": "refund",
                "user_id": user_id,
                "order_id": ar["order_id"],
                "amount": amount,
                "reason": ar.get("reason", "Defective"),
                "tool_call_id": "setup-refund-1",
            }
            conn.execute(
                """
                INSERT INTO approvals (thread_id, tool_call_id, user_id, action, payload, status)
                VALUES (?, ?, ?, 'refund', ?, 'approve')
                """,
                ("setup-thread", "setup-intr-2", user_id, json.dumps(payload)),
            )
        if "rejected_refund" in setup:
            rr = setup["rejected_refund"]
            payload = {
                "type": "refund",
                "user_id": user_id,
                "order_id": rr["order_id"],
                "amount": 79.99,
                "reason": rr.get("reason", "Changed mind"),
                "tool_call_id": "setup-rej-1",
            }
            conn.execute(
                """
                INSERT INTO approvals (thread_id, tool_call_id, user_id, action, payload, status)
                VALUES (?, ?, ?, 'refund', ?, 'reject')
                """,
                ("setup-thread", "setup-intr-3", user_id, json.dumps(payload)),
            )


def _extract_tool_calls_and_results(messages) -> tuple[list[str], list[dict], list[dict]]:
    called: list[str] = []
    call_details: list[dict] = []
    tool_outputs: list[dict] = []
    for m in messages:
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                called.append(tc["name"])
                call_details.append({"name": tc["name"], "args": tc.get("args", {})})
        elif isinstance(m, ToolMessage):
            tool_outputs.append({"name": m.name, "content": m.content})
    return called, call_details, tool_outputs


def _compute_tool_metrics(cases: list[dict], use_acceptable: bool) -> dict:
    tp = {t: 0 for t in ALL_TOOLS}
    fp = {t: 0 for t in ALL_TOOLS}
    fn = {t: 0 for t in ALL_TOOLS}
    exact_matches = 0
    valid_count = 0

    for c in cases:
        if c.get("error"):
            continue
        valid_count += 1
        actual = set(c["actual_tools"])
        expected = set(c["expected_tools"])
        options = [expected]
        if use_acceptable:
            options.extend(set(opt) for opt in c.get("acceptable_tools", []))

        matched_target = expected
        if actual in options:
            exact_matches += 1
            matched_target = actual

        for t in ALL_TOOLS:
            in_a = t in actual
            in_e = t in matched_target
            if in_a and in_e:
                tp[t] += 1
            elif in_a and not in_e:
                fp[t] += 1
            elif not in_a and in_e:
                fn[t] += 1

    per_tool = {}
    f1s = []
    for t in ALL_TOOLS:
        p = tp[t] / (tp[t] + fp[t]) if (tp[t] + fp[t]) else 0.0
        r = tp[t] / (tp[t] + fn[t]) if (tp[t] + fn[t]) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        per_tool[t] = {
            "precision": round(p, 3),
            "recall": round(r, 3),
            "f1": round(f1, 3),
            "tp": tp[t],
            "fp": fp[t],
            "fn": fn[t],
        }
        f1s.append(f1)

    return {
        "exact_set_accuracy": round(exact_matches / valid_count, 3) if valid_count else 0.0,
        "exact_matches": exact_matches,
        "total_scored": valid_count,
        "macro_f1": round(sum(f1s) / len(f1s), 3) if f1s else 0.0,
        "per_tool": per_tool,
    }


def _judge_answer(
    judge_llm,
    question: str,
    tool_outputs: list[dict],
    reference: str,
    answer: str,
    judge_retries: int = 3,
) -> dict:
    judge_input = {
        "question": question,
        "tool_results": tool_outputs,
        "reference_answer": reference,
        "agent_answer": answer,
    }
    prompt = (
        "You are evaluating a customer support agent's answer.\n"
        "Return ONLY valid JSON with keys:\n"
        '  "faithfulness": integer 1-5 (does the answer stick strictly to tool results/reference without inventing facts or falsely claiming a refund was paid?),\n'
        '  "relevance": integer 1-5 (does it directly address the customer question?),\n'
        '  "reason": short single sentence.\n\n'
        f"Question: {question}\n"
        f"Tool results: {json.dumps(tool_outputs)[:2000]}\n"
        f"Reference answer: {reference}\n"
        f"Agent answer: {answer}\n"
    )
    last_error = ""
    for attempt in range(judge_retries):
        resp = _retry(lambda: judge_llm.invoke(prompt))
        text = _message_text(resp)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            last_error = f"Unparseable judge output: {text[:160]}"
            if attempt < judge_retries - 1:
                time.sleep(1.0)
                continue
            return {
                "faithfulness": None,
                "relevance": None,
                "reason": "",
                "judge_input": judge_input,
                "judge_error": last_error,
            }
        try:
            data = json.loads(match.group(0), strict=False)
            if "faithfulness" not in data or "relevance" not in data:
                raise KeyError(
                    "missing required key(s): "
                    + ", ".join(k for k in ("faithfulness", "relevance") if k not in data)
                )
            faith = int(data["faithfulness"])
            rel = int(data["relevance"])
            return {
                "faithfulness": faith,
                "relevance": rel,
                "reason": str(data.get("reason", "")).strip(),
                "judge_input": judge_input,
                "judge_error": None,
            }
        except Exception as exc:
            last_error = f"Judge JSON parse error: {exc}\n{traceback.format_exc()}"
            if attempt < judge_retries - 1:
                time.sleep(1.0)
                continue
            return {
                "faithfulness": None,
                "relevance": None,
                "reason": "",
                "judge_input": judge_input,
                "judge_error": last_error,
            }
    return {
        "faithfulness": None,
        "relevance": None,
        "reason": "",
        "judge_input": judge_input,
        "judge_error": last_error or "Judge failed without returning scores.",
    }


def _run_graph_fact_eval(rows: list[dict]) -> dict:
    kg_rows = [r for r in rows if "expected_facts" in r]
    if not kg_rows:
        return {"cases": 0, "precision": 0.0, "recall": 0.0}

    precisions = []
    recalls = []
    details = []
    for row in kg_rows:
        # Derive product name from known seed products present in question or expected_answer.
        haystack = f"{row['question']} {row.get('expected_answer', '')}".lower()
        product = None
        for candidate in [
            "Wireless Mouse",
            "USB-C Hub",
            "Mechanical Keyboard",
            "Laptop Sleeve",
            "Noise-Cancelling Headphones",
            "27-inch Monitor Stand",
        ]:
            if candidate.lower() in haystack:
                product = candidate
                break
        if not product:
            continue

        result = query_graph_raw(product)
        if "error" in result:
            details.append({"id": row["id"], "error": result["error"]})
            continue

        raw_items = []
        for entry in result.get("results", []):
            raw_items.extend(entry.get("components", []))
            raw_items.extend(entry.get("policies", []))
            for iss in entry.get("issues", []):
                if iss.get("issue"):
                    raw_items.append(iss["issue"])
                if iss.get("solution"):
                    raw_items.append(iss["solution"])
        returned_set = {str(x).strip().lower() for x in raw_items if x}
        expected_set = {str(x).strip().lower() for x in row["expected_facts"]}

        hits = returned_set & expected_set
        # Precision over returned facts vs expected_facts is exact when querying product+policies/issues.
        p = len(hits) / len(returned_set) if returned_set else 0.0
        r = len(hits) / len(expected_set) if expected_set else 0.0
        precisions.append(p)
        recalls.append(r)
        details.append(
            {
                "id": row["id"],
                "product": product,
                "precision": round(p, 3),
                "recall": round(r, 3),
                "hits": len(hits),
                "expected": len(expected_set),
                "returned": len(returned_set),
            }
        )

    return {
        "cases": len(precisions),
        "avg_precision": round(sum(precisions) / len(precisions), 3) if precisions else 0.0,
        "avg_recall": round(sum(recalls) / len(recalls), 3) if recalls else 0.0,
        "details": details,
    }


def _run_retrieval_eval(rows: list[dict]) -> dict:
    rag_rows = [r for r in rows if "expected_source" in r]
    if not rag_rows:
        return {"cases": 0, "recall_at_4": 0.0, "mrr": 0.0}
    hits = 0
    rr_sum = 0.0
    details = []
    for row in rag_rows:
        expected = row["expected_source"]
        response = _retry(lambda: search_docs_raw(row["question"], top_k=4))
        if "error" in response:
            details.append({"id": row["id"], "error": response["error"]})
            continue
        sources = [item["source"] for item in response["results"]]
        rank = next((i for i, s in enumerate(sources, 1) if s == expected), None)
        if rank is not None:
            hits += 1
            rr_sum += 1.0 / rank
        details.append({"id": row["id"], "expected": expected, "rank": rank, "sources": sources})
    n = len(rag_rows)
    return {
        "cases": n,
        "recall_at_4": round(hits / n, 3),
        "mrr": round(rr_sum / n, 3),
        "details": details,
    }


def _run_isolated_mem0_check() -> dict:
    """Test real Mem0 recall & user isolation in a separate collection and temp history DB."""
    from mem0 import Memory

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg = {
            "llm": {
                "provider": "gemini",
                "config": {"model": GEMINI_MODEL, "api_key": GEMINI_API_KEY, "temperature": 0.1},
            },
            "embedder": {
                "provider": "gemini",
                "config": {
                    "model": EMBEDDING_MODEL,
                    "api_key": GEMINI_API_KEY,
                    "embedding_dims": EMBEDDING_DIM,
                },
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": EVAL_MEM0_COLLECTION,
                    "url": QDRANT_URL,
                    "embedding_model_dims": EMBEDDING_DIM,
                },
            },
            "history_db_path": str(Path(tmp) / "eval_mem0_history.db"),
            "custom_instructions": memory_module.MEMORY_INSTRUCTIONS,
        }
        mem = Memory.from_config(cfg)
        try:
            for uid in ("eval-u1", "eval-u2"):
                try:
                    mem.delete_all(user_id=uid)
                except Exception:
                    pass
            _retry(
                lambda: mem.add(
                    [{"role": "user", "content": "I prefer express shipping for all orders."}],
                    user_id="eval-u1",
                )
            )
            u1_hits = memory_module.search_memories("shipping speed preference", "eval-u1", memory=mem)
            u2_hits = memory_module.search_memories("shipping speed preference", "eval-u2", memory=mem)
            return {
                "recall_ok": bool(u1_hits),
                "no_leak_ok": not bool(u2_hits),
                "u1_hits": u1_hits,
                "u2_hits": u2_hits,
            }
        finally:
            for uid in ("eval-u1", "eval-u2"):
                try:
                    mem.delete_all(user_id=uid)
                except Exception:
                    pass


def _run_hitl_pytest() -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_hitl.py"],
        capture_output=True,
        text=True,
    )
    summary_line = [line for line in proc.stdout.splitlines() if "passed" in line or "failed" in line]
    return {
        "returncode": proc.returncode,
        "summary": summary_line[-1] if summary_line else proc.stdout.strip()[-200:],
    }


def main() -> None:
    if not GEMINI_API_KEY:
        raise SystemExit("GEMINI_API_KEY is not set in .env.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(line)
        for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    judge_llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=GEMINI_API_KEY)

    print(f"Running {len(rows)} eval cases with isolated temp DBs and memory...")
    case_results = []

    orig_db_path = db.DB_PATH
    orig_get_conn = tools.get_connection
    orig_search_mem = memory_module.search_memories
    orig_add_mem = memory_module.add_memory

    try:
        for idx, row in enumerate(rows, start=1):
            cid = row["id"]
            uid = row["user_id"]
            setup = row.get("setup") or {}
            print(f"[{idx:02d}/{len(rows)}] {cid} ({uid}): {row['question'][:60]}")

            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                app_db = Path(tmp) / "app.db"
                ckpt_db = Path(tmp) / "checkpoints.db"
                db.DB_PATH = app_db
                tools.get_connection = lambda p=app_db: db.get_connection(p)
                db.init_db(app_db)
                _apply_setup(app_db, uid, setup)

                mem_store = CaseMemoryStore(setup.get("memories"))
                memory_module.search_memories = lambda query, user_id, top_k=5, memory=None, ms=mem_store: [
                    item["memory"]
                    for item in ms.search(query, top_k=top_k, filters={"user_id": user_id})["results"]
                ]
                memory_module.add_memory = lambda messages, user_id, memory=None, ms=mem_store: ms.add(
                    messages, user_id=user_id
                )

                saver = make_checkpointer(ckpt_db)
                try:
                    g = build_graph(saver, memory=mem_store)
                    cfg = {"configurable": {"thread_id": f"eval-{cid}", "user_id": uid}}
                    result = _retry(
                        lambda: g.invoke(
                            {"messages": [HumanMessage(content=row["question"])], "memories": []},
                            config=cfg,
                        )
                    )
                    state = g.get_state(cfg)
                    pending_interrupts = list(state.interrupts)
                    pending_count = len(pending_interrupts)
                    pending_orders = [
                        i.value.get("order_id")
                        for i in pending_interrupts
                        if isinstance(i.value, dict) and i.value.get("type") == "refund"
                    ]
                    mentioned_orders = sorted(set(re.findall(r"ORD-\d+", row["question"])))
                    multi_refund_check = None

                    if "issue_refund" in row.get("expected_tools", []) and len(mentioned_orders) > 1:
                        multi_refund_check = {
                            "expected_orders": mentioned_orders,
                            "interrupted_orders": sorted(o for o in pending_orders if o),
                            "all_orders_interrupted": set(mentioned_orders) <= set(pending_orders),
                        }
                        # Resume each interrupt one at a time to verify completion.
                        resumed_result = result
                        while True:
                            st = g.get_state(cfg)
                            if not st.interrupts:
                                break
                            intr = st.interrupts[0]
                            val = (
                                {"decision": "approve", "message": "Eval auto-approve"}
                                if isinstance(intr.value, dict) and intr.value.get("type") == "refund"
                                else "Eval admin reply"
                            )
                            resumed_result = _retry(
                                lambda v=val, i_id=intr.id: g.invoke(
                                    Command(resume={i_id: v}), config=cfg
                                )
                            )
                        called, call_details, tool_outputs = _extract_tool_calls_and_results(
                            resumed_result["messages"]
                        )
                        answer = _message_text(resumed_result["messages"][-1])
                    else:
                        called, call_details, tool_outputs = _extract_tool_calls_and_results(
                            result["messages"]
                        )
                        if pending_count > 0:
                            answer = f"[PENDING {pending_count} interrupt(s): {[i.value for i in pending_interrupts]}]"
                        else:
                            answer = _message_text(result["messages"][-1])

                    judge = _judge_answer(
                        judge_llm,
                        row["question"],
                        tool_outputs,
                        row.get("expected_answer", ""),
                        answer,
                    )
                    case_results.append(
                        {
                            "id": cid,
                            "user_id": uid,
                            "question": row["question"],
                            "expected_tools": row.get("expected_tools", []),
                            "acceptable_tools": row.get("acceptable_tools", []),
                            "actual_tools": called,
                            "tool_calls": call_details,
                            "tool_results": tool_outputs,
                            "pending_interrupts": pending_count,
                            "multi_refund_check": multi_refund_check,
                            "answer": answer,
                            "faithfulness": judge["faithfulness"],
                            "relevance": judge["relevance"],
                            "judge_reason": judge["reason"],
                            "judge_input": judge["judge_input"],
                            "judge_error": judge["judge_error"],
                            "error": None,
                            "traceback": None,
                        }
                    )
                except Exception as exc:
                    tb = traceback.format_exc()
                    print(f"  [ERROR] {cid}: {exc}")
                    case_results.append(
                        {
                            "id": cid,
                            "user_id": uid,
                            "question": row["question"],
                            "expected_tools": row.get("expected_tools", []),
                            "acceptable_tools": row.get("acceptable_tools", []),
                            "actual_tools": [],
                            "tool_calls": [],
                            "tool_results": [],
                            "pending_interrupts": 0,
                            "multi_refund_check": None,
                            "answer": "",
                            "faithfulness": None,
                            "relevance": None,
                            "judge_reason": "",
                            "judge_input": None,
                            "judge_error": None,
                            "error": str(exc),
                            "traceback": tb,
                        }
                    )
                finally:
                    saver.conn.close()
                    gc.collect()
    finally:
        db.DB_PATH = orig_db_path
        tools.get_connection = orig_get_conn
        memory_module.search_memories = orig_search_mem
        memory_module.add_memory = orig_add_mem

    print("Running retrieval, graph, isolated Mem0, and HITL pytest checks...")
    retrieval = _run_retrieval_eval(rows)
    kg_eval = _run_graph_fact_eval(rows)
    try:
        mem0_check = _run_isolated_mem0_check()
    except Exception as exc:
        mem0_check = {"error": str(exc)}
    hitl = _run_hitl_pytest()

    faith_scores = [c["faithfulness"] for c in case_results if c["faithfulness"] is not None]
    rel_scores = [c["relevance"] for c in case_results if c["relevance"] is not None]
    errors = [c for c in case_results if c.get("error") is not None]
    judge_errors = [c for c in case_results if c.get("judge_error") is not None]

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_cases": len(rows),
        "errors": len(errors),
        "judge_errors": len(judge_errors),
        "tool_choice_flexible": _compute_tool_metrics(case_results, use_acceptable=True),
        "tool_choice_strict": _compute_tool_metrics(case_results, use_acceptable=False),
        "retrieval": {
            "cases": retrieval["cases"],
            "recall_at_4": retrieval["recall_at_4"],
            "mrr": retrieval["mrr"],
        },
        "knowledge_graph": {
            "cases": kg_eval["cases"],
            "product_level_precision": kg_eval["avg_precision"],
            "avg_recall": kg_eval["avg_recall"],
        },
        "answers": {
            "scored_cases": len(faith_scores),
            "avg_faithfulness": round(sum(faith_scores) / len(faith_scores), 2) if faith_scores else None,
            "avg_relevance": round(sum(rel_scores) / len(rel_scores), 2) if rel_scores else None,
        },
        "memory_check": mem0_check,
        "hitl_pytest": hitl,
    }

    (RESULTS_DIR / "cases.jsonl").write_text(
        "\n".join(json.dumps(c) for c in case_results) + "\n",
        encoding="utf-8",
    )
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== EVAL SUMMARY ===")
    print(json.dumps(summary, indent=2))


def rejudge_saved(case_ids: list[str]) -> None:
    if not GEMINI_API_KEY:
        raise SystemExit("GEMINI_API_KEY is not set in .env.")

    cases_path = RESULTS_DIR / "cases.jsonl"
    summary_path = RESULTS_DIR / "summary.json"
    questions_by_id = {
        r["id"]: r
        for r in (
            json.loads(line)
            for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    case_results = [
        json.loads(line)
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    target_set = set(case_ids)
    judge_llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=GEMINI_API_KEY)

    for c in case_results:
        if c["id"] not in target_set:
            continue
        row = questions_by_id[c["id"]]
        print(f"Re-judging {c['id']} (without rerunning agent)...")
        judge = _judge_answer(
            judge_llm,
            c["question"],
            c.get("tool_results", []),
            row.get("expected_answer", ""),
            c.get("answer", ""),
        )
        c["faithfulness"] = judge["faithfulness"]
        c["relevance"] = judge["relevance"]
        c["judge_reason"] = judge["reason"]
        c["judge_input"] = judge["judge_input"]
        c["judge_error"] = judge["judge_error"]
        c["error"] = None
        print(f"  -> {c['id']}: faith={c['faithfulness']} rel={c['relevance']} err={c['judge_error']}")

    faith_scores = [c["faithfulness"] for c in case_results if c["faithfulness"] is not None]
    rel_scores = [c["relevance"] for c in case_results if c["relevance"] is not None]
    errors = [c for c in case_results if c.get("error") is not None]
    judge_errors = [c for c in case_results if c.get("judge_error") is not None]

    summary = {
        **existing_summary,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_cases": len(case_results),
        "errors": len(errors),
        "judge_errors": len(judge_errors),
        "tool_choice_flexible": _compute_tool_metrics(case_results, use_acceptable=True),
        "tool_choice_strict": _compute_tool_metrics(case_results, use_acceptable=False),
        "answers": {
            "scored_cases": len(faith_scores),
            "avg_faithfulness": round(sum(faith_scores) / len(faith_scores), 2) if faith_scores else None,
            "avg_relevance": round(sum(rel_scores) / len(rel_scores), 2) if rel_scores else None,
        },
    }

    cases_path.write_text(
        "\n".join(json.dumps(c) for c in case_results) + "\n",
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== UPDATED EVAL SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--rejudge":
        rejudge_saved(sys.argv[2:])
    else:
        main()
