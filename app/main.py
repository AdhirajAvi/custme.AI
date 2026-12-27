import json
import threading
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from pydantic import BaseModel

from app.db import get_connection, init_db
from app.graph import graph as default_graph


class ChatRequest(BaseModel):
    user_id: str
    thread_id: str
    message: str


class UpdateRequest(BaseModel):
    interrupt_id: str
    message: str


class ResumeRequest(BaseModel):
    interrupt_id: str
    decision: str | None = None
    message: str | None = None


def _message_text(msg: Any) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return str(content)


def _parse_notes(raw: str | None) -> list[dict]:
    if not raw:
        return []
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
    except (json.JSONDecodeError, TypeError):
        pass
    return [{"message": raw, "created_at": ""}]


def create_app(app_graph=None, conn_factory=None) -> FastAPI:
    api = FastAPI(title="Customer Support Agent API")
    get_conn = conn_factory if conn_factory is not None else get_connection
    active_graph = app_graph if app_graph is not None else default_graph
    lock = threading.Lock()

    if conn_factory is None:
        init_db()

    def _require_user(user_id: str) -> None:
        with get_conn() as conn:
            row = conn.execute("SELECT id FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Unknown user '{user_id}'.")

    def _get_thread_state(thread_id: str, user_id: str | None = None):
        cfg: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
        if user_id is not None:
            cfg["configurable"]["user_id"] = user_id
        return active_graph.get_state(cfg), cfg

    def _check_thread_owner(thread_id: str, user_id: str):
        state, cfg = _get_thread_state(thread_id, user_id)
        owner = (state.metadata or {}).get("user_id")
        if owner is not None and owner != user_id:
            raise HTTPException(status_code=403, detail="Thread belongs to another user.")
        # Also check approvals table in case metadata is absent on a restart edge case.
        with get_conn() as conn:
            row = conn.execute(
                "SELECT user_id FROM approvals WHERE thread_id = ? LIMIT 1",
                (thread_id,),
            ).fetchone()
        if row is not None and row["user_id"] != user_id:
            raise HTTPException(status_code=403, detail="Thread belongs to another user.")
        return state, cfg

    def _sync_approvals(thread_id: str, user_id: str, pending_interrupts) -> list[dict]:
        live_by_id = {intr.id: intr for intr in pending_interrupts}
        with get_conn() as conn:
            existing_pending = conn.execute(
                "SELECT id, tool_call_id FROM approvals WHERE thread_id = ? AND status = 'pending'",
                (thread_id,),
            ).fetchall()
            existing_ids = {r["tool_call_id"] for r in existing_pending if r["tool_call_id"]}

            for intr_id, intr in live_by_id.items():
                if intr_id not in existing_ids:
                    payload = intr.value if isinstance(intr.value, dict) else {"value": intr.value}
                    action = str(payload.get("type", "help"))
                    conn.execute(
                        """
                        INSERT INTO approvals (thread_id, tool_call_id, user_id, action, payload, status)
                        VALUES (?, ?, ?, ?, ?, 'pending')
                        """,
                        (thread_id, intr_id, user_id, action, json.dumps(payload)),
                    )

            for row in existing_pending:
                if row["tool_call_id"] not in live_by_id:
                    conn.execute(
                        """
                        UPDATE approvals
                        SET status = 'resolved', decided_at = datetime('now')
                        WHERE id = ?
                        """,
                        (row["id"],),
                    )

            rows = conn.execute(
                """
                SELECT tool_call_id, thread_id, user_id, action, payload, decision_note, created_at
                FROM approvals
                WHERE thread_id = ? AND status = 'pending'
                ORDER BY id ASC
                """,
                (thread_id,),
            ).fetchall()

        return [
            {
                "interrupt_id": r["tool_call_id"],
                "thread_id": r["thread_id"],
                "user_id": r["user_id"],
                "action": r["action"],
                "details": json.loads(r["payload"]),
                "updates": _parse_notes(r["decision_note"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    @api.post("/chat")
    def chat(req: ChatRequest):
        _require_user(req.user_id)
        with lock:
            state, cfg = _check_thread_owner(req.thread_id, req.user_id)
            if state.interrupts:
                _sync_approvals(req.thread_id, req.user_id, state.interrupts)
                raise HTTPException(
                    status_code=409,
                    detail="Thread is pending admin review.",
                )

            result = active_graph.invoke(
                {"messages": [HumanMessage(content=req.message)], "memories": []},
                config=cfg,
            )
            new_state = active_graph.get_state(cfg)
            pending_items = _sync_approvals(req.thread_id, req.user_id, new_state.interrupts)

        if pending_items:
            return {
                "status": "pending",
                "thread_id": req.thread_id,
                "reply": None,
                "pending": pending_items,
            }

        last_msg = result["messages"][-1]
        return {
            "status": "ok",
            "thread_id": req.thread_id,
            "reply": _message_text(last_msg),
            "pending": [],
        }

    @api.get("/threads/{thread_id}")
    def get_thread(thread_id: str, user_id: str = Query(...)):
        _require_user(user_id)
        with lock:
            state, _ = _check_thread_owner(thread_id, user_id)
            pending_items = _sync_approvals(thread_id, user_id, state.interrupts)

            messages = []
            for msg in (state.values or {}).get("messages", []):
                if isinstance(msg, HumanMessage):
                    messages.append({"role": "user", "content": _message_text(msg)})
                elif isinstance(msg, AIMessage):
                    text = _message_text(msg).strip()
                    if text:
                        messages.append({"role": "assistant", "content": text})

            with get_conn() as conn:
                rows = conn.execute(
                    """
                    SELECT tool_call_id, action, status, decision_note
                    FROM approvals
                    WHERE thread_id = ?
                    ORDER BY id ASC
                    """,
                    (thread_id,),
                ).fetchall()

        updates = []
        for r in rows:
            for note in _parse_notes(r["decision_note"]):
                updates.append(
                    {
                        "interrupt_id": r["tool_call_id"],
                        "action": r["action"],
                        "status": r["status"],
                        "message": note.get("message", ""),
                        "created_at": note.get("created_at", ""),
                    }
                )

        return {
            "thread_id": thread_id,
            "user_id": user_id,
            "messages": messages,
            "pending": bool(pending_items),
            "pending_items": pending_items,
            "updates": updates,
        }

    @api.get("/pending")
    def list_pending():
        with lock:
            with get_conn() as conn:
                thread_rows = conn.execute(
                    "SELECT DISTINCT thread_id, user_id FROM approvals WHERE status = 'pending'"
                ).fetchall()

            items: list[dict] = []
            for tr in thread_rows:
                state, _ = _get_thread_state(tr["thread_id"], tr["user_id"])
                items.extend(_sync_approvals(tr["thread_id"], tr["user_id"], state.interrupts))

        return {"items": items}

    @api.post("/update")
    def post_update(req: UpdateRequest):
        note_text = req.message.strip()
        if not note_text:
            raise HTTPException(status_code=400, detail="Update message cannot be empty.")

        with lock:
            with get_conn() as conn:
                row = conn.execute(
                    """
                    SELECT id, decision_note
                    FROM approvals
                    WHERE tool_call_id = ? AND status = 'pending'
                    """,
                    (req.interrupt_id,),
                ).fetchone()
                if row is None:
                    raise HTTPException(status_code=404, detail="Pending interrupt not found.")

                notes = _parse_notes(row["decision_note"])
                notes.append(
                    {
                        "message": note_text,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
                conn.execute(
                    "UPDATE approvals SET decision_note = ? WHERE id = ?",
                    (json.dumps(notes), row["id"]),
                )

        return {"status": "updated", "interrupt_id": req.interrupt_id, "updates": notes}

    @api.post("/resume")
    def resume(req: ResumeRequest):
        with lock:
            with get_conn() as conn:
                row = conn.execute(
                    """
                    SELECT id, thread_id, user_id, action, status
                    FROM approvals
                    WHERE tool_call_id = ?
                    """,
                    (req.interrupt_id,),
                ).fetchone()

            if row is None:
                raise HTTPException(status_code=404, detail="Interrupt not found.")
            if row["status"] != "pending":
                raise HTTPException(status_code=409, detail="Interrupt is no longer pending.")

            state, cfg = _get_thread_state(row["thread_id"], row["user_id"])
            live_ids = {intr.id for intr in state.interrupts}
            if req.interrupt_id not in live_ids:
                _sync_approvals(row["thread_id"], row["user_id"], state.interrupts)
                raise HTTPException(status_code=409, detail="Interrupt is no longer pending.")

            action = row["action"]
            message = (req.message or "").strip()
            if action == "refund":
                decision = (req.decision or "").strip().lower()
                if decision not in {"approve", "reject"}:
                    raise HTTPException(
                        status_code=400,
                        detail="Refund resume requires decision 'approve' or 'reject'.",
                    )
                resume_value: Any = {"decision": decision, "message": message}
                new_status = decision
            else:
                if not message:
                    raise HTTPException(status_code=400, detail="Help resume requires a reply message.")
                resume_value = message
                new_status = "replied"

            result = active_graph.invoke(
                Command(resume={req.interrupt_id: resume_value}),
                config=cfg,
            )
            with get_conn() as conn:
                conn.execute(
                    """
                    UPDATE approvals
                    SET status = ?, decided_at = datetime('now')
                    WHERE id = ?
                    """,
                    (new_status, row["id"]),
                )

            new_state = active_graph.get_state(cfg)
            pending_items = _sync_approvals(row["thread_id"], row["user_id"], new_state.interrupts)

        reply = None if pending_items else _message_text(result["messages"][-1])
        return {
            "status": "pending" if pending_items else "ok",
            "thread_id": row["thread_id"],
            "interrupt_id": req.interrupt_id,
            "reply": reply,
            "pending": pending_items,
        }

    return api


app = create_app()
