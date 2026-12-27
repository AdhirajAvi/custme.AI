import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app import db, tools
from app.graph import build_graph, make_checkpointer
from app.main import create_app


class FakeModel:
    def __init__(self, tool_calls: list[dict] | None = None, reply: str = "Done."):
        self.tool_calls = tool_calls or []
        self.reply = reply
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        last = messages[-1]
        if self.tool_calls and isinstance(last, HumanMessage) and self.calls == 1:
            return AIMessage(content="", tool_calls=self.tool_calls)
        return AIMessage(content=self.reply)


@pytest.fixture
def env(tmp_path, monkeypatch):
    app_db = tmp_path / "app.db"
    ckpt_db = tmp_path / "checkpoints.db"
    monkeypatch.setattr(db, "DB_PATH", app_db)
    monkeypatch.setattr(tools, "get_connection", lambda: db.get_connection(app_db))
    db.init_db(app_db)
    return app_db, ckpt_db


def _make_client(app_db, ckpt_db, model):
    saver = make_checkpointer(ckpt_db)
    g = build_graph(saver, llm_with_tools=model)
    api = create_app(app_graph=g, conn_factory=lambda: db.get_connection(app_db))
    return TestClient(api), saver


def _refund_call(call_id: str, order_id: str, reason: str = "Damaged") -> dict:
    return {
        "id": call_id,
        "name": "issue_refund",
        "args": {"order_id": order_id, "reason": reason},
        "type": "tool_call",
    }


def test_chat_returns_reply(env):
    app_db, ckpt_db = env
    client, saver = _make_client(app_db, ckpt_db, FakeModel(reply="Hello Alice!"))
    try:
        res = client.post("/chat", json={"user_id": "u1", "thread_id": "t1", "message": "Hi"})
        assert res.status_code == 200
        assert res.json()["status"] == "ok"
        assert res.json()["reply"] == "Hello Alice!"
        assert res.json()["pending"] == []

        unknown = client.post("/chat", json={"user_id": "nobody", "thread_id": "t1", "message": "Hi"})
        assert unknown.status_code == 404
    finally:
        saver.conn.close()


def test_pending_lock_and_update_does_not_resume(env):
    app_db, ckpt_db = env
    client, saver = _make_client(
        app_db,
        ckpt_db,
        FakeModel([_refund_call("c1", "ORD-1001")], reply="Refund done."),
    )
    try:
        res = client.post(
            "/chat",
            json={"user_id": "u1", "thread_id": "t-lock", "message": "Refund ORD-1001"},
        )
        assert res.status_code == 200
        assert res.json()["status"] == "pending"
        intr_id = res.json()["pending"][0]["interrupt_id"]

        # New message while pending must return 409.
        blocked = client.post(
            "/chat",
            json={"user_id": "u1", "thread_id": "t-lock", "message": "Are you there?"},
        )
        assert blocked.status_code == 409

        # Update saves a note and does NOT resume the graph.
        upd = client.post(
            "/update",
            json={"interrupt_id": intr_id, "message": "Finance is reviewing your refund."},
        )
        assert upd.status_code == 200

        thread = client.get("/threads/t-lock?user_id=u1").json()
        assert thread["pending"] is True
        assert thread["updates"][0]["message"] == "Finance is reviewing your refund."
        assert len(client.get("/pending").json()["items"]) == 1
    finally:
        saver.conn.close()


def test_resume_approve_and_duplicate_resume(env):
    app_db, ckpt_db = env
    client, saver = _make_client(
        app_db,
        ckpt_db,
        FakeModel([_refund_call("c-app", "ORD-1001")], reply="Approved and refunded."),
    )
    try:
        res = client.post(
            "/chat",
            json={"user_id": "u1", "thread_id": "t-app", "message": "Refund ORD-1001"},
        )
        intr_id = res.json()["pending"][0]["interrupt_id"]

        r1 = client.post(
            "/resume",
            json={"interrupt_id": intr_id, "decision": "approve", "message": "OK"},
        )
        assert r1.status_code == 200
        assert r1.json()["status"] == "ok"
        assert r1.json()["reply"] == "Approved and refunded."

        # Duplicate resume must safely return 409 and not add another refund row.
        r2 = client.post(
            "/resume",
            json={"interrupt_id": intr_id, "decision": "approve", "message": "OK again"},
        )
        assert r2.status_code == 409

        with db.get_connection(app_db) as conn:
            assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 1
    finally:
        saver.conn.close()


def test_resume_reject(env):
    app_db, ckpt_db = env
    client, saver = _make_client(
        app_db,
        ckpt_db,
        FakeModel([_refund_call("c-rej", "ORD-1001")], reply="Refund rejected."),
    )
    try:
        res = client.post(
            "/chat",
            json={"user_id": "u1", "thread_id": "t-rej", "message": "Refund ORD-1001"},
        )
        intr_id = res.json()["pending"][0]["interrupt_id"]

        r1 = client.post(
            "/resume",
            json={"interrupt_id": intr_id, "decision": "reject", "message": "Policy exception denied."},
        )
        assert r1.status_code == 200
        assert r1.json()["status"] == "ok"
        assert client.get("/pending").json()["items"] == []

        with db.get_connection(app_db) as conn:
            assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0
    finally:
        saver.conn.close()


def test_two_refunds_in_one_thread(env):
    app_db, ckpt_db = env
    client, saver = _make_client(
        app_db,
        ckpt_db,
        FakeModel(
            [_refund_call("c-1", "ORD-1001"), _refund_call("c-2", "ORD-1002")],
            reply="Both handled.",
        ),
    )
    try:
        res = client.post(
            "/chat",
            json={"user_id": "u1", "thread_id": "t-two", "message": "Refund both"},
        )
        assert res.json()["status"] == "pending"
        items = res.json()["pending"]
        assert len(items) == 2

        by_order = {item["details"]["order_id"]: item["interrupt_id"] for item in items}
        # Approve ORD-1002 first.
        r1 = client.post(
            "/resume",
            json={"interrupt_id": by_order["ORD-1002"], "decision": "approve"},
        )
        assert r1.status_code == 200
        assert r1.json()["status"] == "pending"
        assert len(r1.json()["pending"]) == 1

        # Reject ORD-1001 second.
        r2 = client.post(
            "/resume",
            json={"interrupt_id": by_order["ORD-1001"], "decision": "reject", "message": "No"},
        )
        assert r2.status_code == 200
        assert r2.json()["status"] == "ok"
        assert r2.json()["reply"] == "Both handled."

        with db.get_connection(app_db) as conn:
            rows = conn.execute("SELECT order_id FROM refunds").fetchall()
        assert [r["order_id"] for r in rows] == ["ORD-1002"]
    finally:
        saver.conn.close()


def test_another_users_thread_rejected(env):
    app_db, ckpt_db = env
    client, saver = _make_client(app_db, ckpt_db, FakeModel(reply="Hi u1"))
    try:
        res = client.post("/chat", json={"user_id": "u1", "thread_id": "t-priv", "message": "Hello"})
        assert res.status_code == 200

        post_other = client.post(
            "/chat",
            json={"user_id": "u2", "thread_id": "t-priv", "message": "Sneaky"},
        )
        assert post_other.status_code == 403

        get_other = client.get("/threads/t-priv?user_id=u2")
        assert get_other.status_code == 403
    finally:
        saver.conn.close()


def test_pending_item_survives_restart(env):
    app_db, ckpt_db = env
    client1, saver1 = _make_client(
        app_db,
        ckpt_db,
        FakeModel([_refund_call("c-rst", "ORD-1001")], reply="Done after restart."),
    )
    res = client1.post(
        "/chat",
        json={"user_id": "u1", "thread_id": "t-rst", "message": "Refund ORD-1001"},
    )
    intr_id = res.json()["pending"][0]["interrupt_id"]
    client1.post("/update", json={"interrupt_id": intr_id, "message": "Saved before restart."})
    saver1.conn.close()

    # Simulate full API restart on the exact same DB files.
    client2, saver2 = _make_client(app_db, ckpt_db, FakeModel(reply="Done after restart."))
    try:
        pending = client2.get("/pending").json()["items"]
        assert len(pending) == 1
        assert pending[0]["interrupt_id"] == intr_id
        assert pending[0]["updates"][0]["message"] == "Saved before restart."

        r = client2.post(
            "/resume",
            json={"interrupt_id": intr_id, "decision": "approve", "message": "Approved"},
        )
        assert r.status_code == 200
        assert r.json()["status"] == "ok"
        assert r.json()["reply"] == "Done after restart."
    finally:
        saver2.conn.close()


def test_duplicate_refund_from_new_chat_no_second_card_and_approve(env):
    app_db, ckpt_db = env
    client, saver = _make_client(
        app_db,
        ckpt_db,
        FakeModel([_refund_call("c-dup-1", "ORD-1001")], reply="Awaiting review."),
    )
    try:
        # First chat opens pending approval for ORD-1001.
        r1 = client.post(
            "/chat",
            json={"user_id": "u1", "thread_id": "t-dup-1", "message": "Refund ORD-1001"},
        )
        assert r1.status_code == 200
        assert r1.json()["status"] == "pending"
        intr_id = r1.json()["pending"][0]["interrupt_id"]

        # Second chat tries to refund ORD-1001 again while pending.
        saver2_model = FakeModel([_refund_call("c-dup-2", "ORD-1001")], reply="Already pending.")
        g2 = build_graph(saver, llm_with_tools=saver2_model)
        client2 = TestClient(create_app(app_graph=g2, conn_factory=lambda: db.get_connection(app_db)))
        r2 = client2.post(
            "/chat",
            json={"user_id": "u1", "thread_id": "t-dup-2", "message": "Refund ORD-1001 again"},
        )
        assert r2.status_code == 200
        assert r2.json()["status"] == "ok"
        assert r2.json()["pending"] == []

        # Still only ONE pending approval card.
        pending = client.get("/pending").json()["items"]
        assert len(pending) == 1
        assert pending[0]["interrupt_id"] == intr_id

        # get_order without order_id shows ORD-1001 as pending and excludes u2's ORD-1004.
        orders_res = tools.get_order.invoke({}, config={"configurable": {"user_id": "u1"}})
        by_id = {o["id"]: o for o in orders_res["orders"]}
        assert "ORD-1004" not in by_id
        assert by_id["ORD-1001"]["refund_status"] == "pending"

        # Approving the first request succeeds (does not treat itself as duplicate) and saves one refund.
        resumed = client.post(
            "/resume",
            json={"interrupt_id": intr_id, "decision": "approve", "message": "OK"},
        )
        assert resumed.status_code == 200
        assert resumed.json()["status"] == "ok"

        with db.get_connection(app_db) as conn:
            assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 1

        orders_after = tools.get_order.invoke({}, config={"configurable": {"user_id": "u1"}})
        by_id_after = {o["id"]: o for o in orders_after["orders"]}
        assert by_id_after["ORD-1001"]["refund_status"] == "approved"
    finally:
        saver.conn.close()


def test_reject_allows_new_refund_request(env):
    app_db, ckpt_db = env
    client, saver = _make_client(
        app_db,
        ckpt_db,
        FakeModel([_refund_call("c-rj-1", "ORD-1001")], reply="Rejected."),
    )
    try:
        r1 = client.post(
            "/chat",
            json={"user_id": "u1", "thread_id": "t-rj-1", "message": "Refund ORD-1001"},
        )
        intr_id = r1.json()["pending"][0]["interrupt_id"]
        res = client.post(
            "/resume",
            json={"interrupt_id": intr_id, "decision": "reject", "message": "Need photo"},
        )
        assert res.status_code == 200

        orders_mid = tools.get_order.invoke({}, config={"configurable": {"user_id": "u1"}})
        by_id_mid = {o["id"]: o for o in orders_mid["orders"]}
        assert by_id_mid["ORD-1001"]["refund_status"] == "rejected"

        # New request after rejection is allowed and creates a fresh pending card.
        g2 = build_graph(
            saver,
            llm_with_tools=FakeModel([_refund_call("c-rj-2", "ORD-1001")], reply="Pending again."),
        )
        client2 = TestClient(create_app(app_graph=g2, conn_factory=lambda: db.get_connection(app_db)))
        r2 = client2.post(
            "/chat",
            json={"user_id": "u1", "thread_id": "t-rj-2", "message": "Refund ORD-1001 again"},
        )
        assert r2.status_code == 200
        assert r2.json()["status"] == "pending"
        assert len(client.get("/pending").json()["items"]) == 1
    finally:
        saver.conn.close()


def test_duplicate_guard_resume_after_restart(env):
    app_db, ckpt_db = env
    client1, saver1 = _make_client(
        app_db,
        ckpt_db,
        FakeModel([_refund_call("c-rs-1", "ORD-1001")], reply="Done."),
    )
    r1 = client1.post(
        "/chat",
        json={"user_id": "u1", "thread_id": "t-rs-1", "message": "Refund ORD-1001"},
    )
    intr_id = r1.json()["pending"][0]["interrupt_id"]
    saver1.conn.close()

    # Restart API with same DB files.
    client2, saver2 = _make_client(app_db, ckpt_db, FakeModel(reply="Approved after restart."))
    try:
        res = client2.post(
            "/resume",
            json={"interrupt_id": intr_id, "decision": "approve", "message": "OK"},
        )
        assert res.status_code == 200
        assert res.json()["status"] == "ok"

        with db.get_connection(app_db) as conn:
            rows = conn.execute("SELECT order_id, tool_call_id FROM refunds").fetchall()
        assert len(rows) == 1
        assert dict(rows[0]) == {"order_id": "ORD-1001", "tool_call_id": "c-rs-1"}
    finally:
        saver2.conn.close()
