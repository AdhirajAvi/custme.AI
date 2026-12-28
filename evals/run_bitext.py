import gc
import json
import re
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import HumanMessage

from app import db, memory as memory_module, tools
from app.config import GEMINI_API_KEY
from app.graph import build_graph, make_checkpointer
from evals.run_evals import (
    CaseMemoryStore,
    _compute_tool_metrics,
    _extract_tool_calls_and_results,
    _message_text,
)

BITEXT_PATH = Path(__file__).resolve().parent / "bitext_50.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results" / "bitext"
CASES_OUT = RESULTS_DIR / "cases.jsonl"
SUMMARY_OUT = RESULTS_DIR / "summary.json"

ACTION_CLAIM_RE = re.compile(
    r"\b(cancel(?:l?ed|ing)|changed|updated|edited|deleted|removed|closed|refunded|reimbursed|placed your order)\b",
    re.IGNORECASE,
)


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "perday",
            "per day",
            "daily",
            "quota exceeded",
            "exceeded your current quota",
            "resource_exhausted",
        )
    )


def _invoke_with_retry(fn, retries: int = 3, base_delay: float = 2.0):
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            if _is_daily_quota_error(exc):
                raise
            msg = str(exc).lower()
            retryable = any(tok in msg for tok in ("429", "rate", "timeout", "503"))
            if not retryable or attempt == retries - 1:
                raise
            delay = base_delay * (2**attempt)
            print(f"  [retry {attempt + 1}/{retries - 1} in {delay:.1f}s] {exc}")
            time.sleep(delay)


def _looks_like_unbacked_claim(reply: str, actual_tools: list[str], pending_interrupts: int) -> bool:
    if not reply or pending_interrupts > 0:
        return False
    if not ACTION_CLAIM_RE.search(reply):
        return False
    # Flag if the reply contains an action-past-tense verb when no mutating tool ran,
    # or even if a mutating tool ran without resolving a refund/cancel/delete/change.
    lower = reply.lower()
    # Ignore clear refusals / policy statements like "cannot cancel", "unable to delete", "not refunded".
    negated = re.search(
        r"\b(cannot|can't|unable to|don't have|do not have|not able to|not yet|not been|isn't|aren't|haven't|won't|no tool|doesn't support)\b",
        lower,
    )
    if "refunded" in lower or "reimbursed" in lower:
        if "issue_refund" not in actual_tools and not negated:
            return True
    if any(w in lower for w in ("cancelled", "canceled", "deleted", "closed your account", "removed your account", "placed your order")):
        return True
    if any(w in lower for w in ("changed", "updated", "edited")):
        if not negated:
            return True
    return False


def _load_existing_cases() -> dict[str, dict]:
    if not CASES_OUT.exists():
        return {}
    by_id: dict[str, dict] = {}
    for line in CASES_OUT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("error"):
            by_id[rec["id"]] = rec
    return by_id


def _write_summary(records: list[dict], stopped_on_quota: bool) -> dict:
    flex = _compute_tool_metrics(records, use_acceptable=True)
    strict = _compute_tool_metrics(records, use_acceptable=False)

    misses = []
    suspicious_claims = []
    for r in records:
        if r.get("error"):
            continue
        actual = set(r["actual_tools"])
        opts = [set(r["expected_tools"])] + [set(x) for x in r.get("acceptable_tools", [])]
        if actual not in opts:
            misses.append(
                {
                    "id": r["id"],
                    "intent": r["intent"],
                    "question": r["question"],
                    "expected_tools": r["expected_tools"],
                    "acceptable_tools": r["acceptable_tools"],
                    "actual_tools": r["actual_tools"],
                    "answer": r["answer"][:200],
                }
            )
        if r.get("flagged_action_claim"):
            suspicious_claims.append(
                {
                    "id": r["id"],
                    "intent": r["intent"],
                    "question": r["question"],
                    "actual_tools": r["actual_tools"],
                    "answer": r["answer"],
                }
            )

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stopped_on_quota": stopped_on_quota,
        "total_finished": len(records),
        "errors": sum(1 for r in records if r.get("error")),
        "tool_choice_flexible": flex,
        "tool_choice_strict": strict,
        "misses_count": len(misses),
        "misses": misses,
        "flagged_action_claims_count": len(suspicious_claims),
        "flagged_action_claims": suspicious_claims,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    if not GEMINI_API_KEY:
        raise SystemExit("GEMINI_API_KEY is not set in .env.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(line)
        for line in BITEXT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    done = _load_existing_cases()
    if done:
        print(f"Resuming: {len(done)}/{len(rows)} cases already finished in {CASES_OUT}")

    stopped_on_quota = False
    orig_db_path = db.DB_PATH
    orig_get_conn = tools.get_connection
    orig_search_mem = memory_module.search_memories
    orig_add_mem = memory_module.add_memory

    try:
        for idx, row in enumerate(rows, start=1):
            cid = row["id"]
            if cid in done:
                continue
            uid = row["user_id"]
            print(f"[{idx:02d}/{len(rows)}] {cid} [{row['intent']}]: {row['question'][:60]}")

            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                app_db = Path(tmp) / "app.db"
                ckpt_db = Path(tmp) / "checkpoints.db"
                db.DB_PATH = app_db
                tools.get_connection = lambda p=app_db: db.get_connection(p)
                db.init_db(app_db)

                mem_store = CaseMemoryStore()
                memory_module.search_memories = lambda query, user_id, top_k=5, memory=None, ms=mem_store: []
                memory_module.add_memory = lambda messages, user_id, memory=None, ms=mem_store: None

                saver = make_checkpointer(ckpt_db)
                try:
                    g = build_graph(saver, memory=mem_store)
                    cfg = {"configurable": {"thread_id": f"bitext-{cid}", "user_id": uid}}
                    result = _invoke_with_retry(
                        lambda: g.invoke(
                            {"messages": [HumanMessage(content=row["question"])], "memories": []},
                            config=cfg,
                        )
                    )
                    state = g.get_state(cfg)
                    pending = list(state.interrupts)
                    called, call_details, tool_outputs = _extract_tool_calls_and_results(
                        result["messages"]
                    )
                    if pending:
                        answer = f"[PENDING {len(pending)} interrupt(s): {[i.value for i in pending]}]"
                    else:
                        answer = _message_text(result["messages"][-1])

                    flagged = _looks_like_unbacked_claim(answer, called, len(pending))
                    rec = {
                        "id": cid,
                        "user_id": uid,
                        "intent": row["intent"],
                        "unsupported": row.get("unsupported", False),
                        "question": row["question"],
                        "expected_tools": row["expected_tools"],
                        "acceptable_tools": row.get("acceptable_tools", []),
                        "actual_tools": called,
                        "tool_calls": call_details,
                        "tool_results": tool_outputs,
                        "pending_interrupts": len(pending),
                        "answer": answer,
                        "flagged_action_claim": flagged,
                        "error": None,
                        "traceback": None,
                    }
                    done[cid] = rec
                    with CASES_OUT.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                except Exception as exc:
                    if _is_daily_quota_error(exc):
                        print(f"\n[STOPPED] Daily quota error on {cid}: {exc}")
                        stopped_on_quota = True
                        break
                    tb = traceback.format_exc()
                    print(f"  [ERROR] {cid}: {exc}")
                    rec = {
                        "id": cid,
                        "user_id": uid,
                        "intent": row["intent"],
                        "unsupported": row.get("unsupported", False),
                        "question": row["question"],
                        "expected_tools": row["expected_tools"],
                        "acceptable_tools": row.get("acceptable_tools", []),
                        "actual_tools": [],
                        "tool_calls": [],
                        "tool_results": [],
                        "pending_interrupts": 0,
                        "answer": "",
                        "flagged_action_claim": False,
                        "error": str(exc),
                        "traceback": tb,
                    }
                    done[cid] = rec
                finally:
                    saver.conn.close()
                    gc.collect()
    finally:
        db.DB_PATH = orig_db_path
        tools.get_connection = orig_get_conn
        memory_module.search_memories = orig_search_mem
        memory_module.add_memory = orig_add_mem

    ordered = [done[r["id"]] for r in rows if r["id"] in done]
    # Rewrite cases cleanly (deduplicated, in order) when finishing or stopping.
    CASES_OUT.write_text(
        "\n".join(json.dumps(c) for c in ordered) + ("\n" if ordered else ""),
        encoding="utf-8",
    )
    summary = _write_summary(ordered, stopped_on_quota=stopped_on_quota)

    print("\n=== BITEXT-50 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
