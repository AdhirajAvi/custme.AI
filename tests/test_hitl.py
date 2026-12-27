import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from app import db, tools
from app.graph import build_graph, make_checkpointer


class FakeModel:
    """Deterministic model that emits queued tool calls on the first turn, then replies."""

    def __init__(self, tool_calls: list[dict], final_text: str = "All done."):
        self.tool_calls = tool_calls
        self.final_text = final_text
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1 and self.tool_calls:
            return AIMessage(content="", tool_calls=self.tool_calls)
        return AIMessage(content=self.final_text)


@pytest.fixture
def env(tmp_path, monkeypatch):
    app_db = tmp_path / "app.db"
    ckpt_db = tmp_path / "checkpoints.db"
    monkeypatch.setattr(db, "DB_PATH", app_db)
    monkeypatch.setattr(tools, "get_connection", lambda: db.get_connection(app_db))
    db.init_db(app_db)
    return app_db, ckpt_db


def _refund_call(call_id: str, order_id: str, reason: str = "Damaged") -> dict:
    return {
        "id": call_id,
        "name": "issue_refund",
        "args": {"order_id": order_id, "reason": reason},
        "type": "tool_call",
    }


def _tool_payloads(messages) -> dict[str, dict]:
    return {
        m.tool_call_id: json.loads(m.content)
        for m in messages
        if isinstance(m, ToolMessage)
    }


def test_refund_approve(env):
    app_db, ckpt_db = env
    saver = make_checkpointer(ckpt_db)
    model = FakeModel([_refund_call("c-approve", "ORD-1001", "Broken wheel")], "Refund completed.")
    graph = build_graph(saver, llm_with_tools=model)
    config = {"configurable": {"thread_id": "t-approve", "user_id": "u1"}}

    graph.invoke({"messages": [HumanMessage(content="Refund ORD-1001")], "memories": []}, config)
    state = graph.get_state(config)
    assert len(state.interrupts) == 1
    intr = state.interrupts[0]
    assert intr.value == {
        "type": "refund",
        "user_id": "u1",
        "order_id": "ORD-1001",
        "amount": 79.99,
        "reason": "Broken wheel",
        "tool_call_id": "c-approve",
    }

    # No DB write before resume.
    with db.get_connection(app_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0

    result = graph.invoke(
        Command(resume={intr.id: {"decision": "approve", "message": "Approved."}}),
        config,
    )
    assert not graph.get_state(config).interrupts
    assert result["messages"][-1].content == "Refund completed."
    payload = _tool_payloads(result["messages"])["c-approve"]
    assert payload["status"] == "approved"
    assert payload["order_id"] == "ORD-1001"
    assert payload["amount"] == 79.99

    with db.get_connection(app_db) as conn:
        rows = conn.execute("SELECT order_id, amount, tool_call_id FROM refunds").fetchall()
    assert len(rows) == 1
    assert dict(rows[0]) == {
        "order_id": "ORD-1001",
        "amount": 79.99,
        "tool_call_id": "c-approve",
    }


def test_refund_reject(env):
    app_db, ckpt_db = env
    saver = make_checkpointer(ckpt_db)
    model = FakeModel([_refund_call("c-reject", "ORD-1001", "Changed mind")], "Refund denied.")
    graph = build_graph(saver, llm_with_tools=model)
    config = {"configurable": {"thread_id": "t-reject", "user_id": "u1"}}

    graph.invoke({"messages": [HumanMessage(content="Refund ORD-1001")], "memories": []}, config)
    intr = graph.get_state(config).interrupts[0]

    result = graph.invoke(
        Command(resume={intr.id: {"decision": "reject", "message": "Not eligible."}}),
        config,
    )
    assert not graph.get_state(config).interrupts
    payload = _tool_payloads(result["messages"])["c-reject"]
    assert payload["status"] == "rejected"
    assert payload["message"] == "Not eligible."

    with db.get_connection(app_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0


@pytest.mark.parametrize("order_id", ["ORD-1005", "ORD-1003"])
def test_refund_ineligible_order_no_interrupt(env, order_id):
    app_db, ckpt_db = env
    saver = make_checkpointer(ckpt_db)
    model = FakeModel([_refund_call(f"c-{order_id}", order_id)], "Sorry, cannot refund.")
    graph = build_graph(saver, llm_with_tools=model)
    config = {"configurable": {"thread_id": f"t-{order_id}", "user_id": "u1"}}

    result = graph.invoke(
        {"messages": [HumanMessage(content=f"Refund {order_id}")], "memories": []},
        config,
    )
    assert not graph.get_state(config).interrupts
    payload = _tool_payloads(result["messages"])[f"c-{order_id}"]
    assert payload["status"] == "ineligible"

    with db.get_connection(app_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0


def test_refund_other_user_order_no_interrupt(env):
    app_db, ckpt_db = env
    saver = make_checkpointer(ckpt_db)
    model = FakeModel([_refund_call("c-other", "ORD-1004")], "Order not found.")
    graph = build_graph(saver, llm_with_tools=model)
    config = {"configurable": {"thread_id": "t-other", "user_id": "u1"}}

    result = graph.invoke(
        {"messages": [HumanMessage(content="Refund ORD-1004")], "memories": []},
        config,
    )
    assert not graph.get_state(config).interrupts
    payload = _tool_payloads(result["messages"])["c-other"]
    assert payload["status"] == "ineligible"
    assert "not found" in payload["error"].lower()

    with db.get_connection(app_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0


def test_two_refunds_decided_one_at_a_time_any_order_no_duplicates(env):
    app_db, ckpt_db = env
    saver = make_checkpointer(ckpt_db)
    model = FakeModel(
        [
            _refund_call("c-1", "ORD-1001", "Defective mouse"),
            _refund_call("c-2", "ORD-1002", "Sticky key"),
        ],
        "Both refund requests have been processed.",
    )
    graph = build_graph(saver, llm_with_tools=model)
    config = {"configurable": {"thread_id": "t-two", "user_id": "u1"}}

    graph.invoke(
        {"messages": [HumanMessage(content="Refund ORD-1001 and ORD-1002")], "memories": []},
        config,
    )
    pending = graph.get_state(config).interrupts
    assert len(pending) == 2
    by_order = {i.value["order_id"]: i for i in pending}
    assert set(by_order.keys()) == {"ORD-1001", "ORD-1002"}

    # Decide the SECOND order (ORD-1002) first -> approve.
    graph.invoke(
        Command(resume={by_order["ORD-1002"].id: {"decision": "approve", "message": "OK 1002"}}),
        config,
    )
    still_pending = graph.get_state(config).interrupts
    assert len(still_pending) == 1
    assert still_pending[0].value["order_id"] == "ORD-1001"
    # Chatbot must NOT have produced a final reply yet.
    assert model.calls == 1

    # Now decide the FIRST order (ORD-1001) -> approve.
    result = graph.invoke(
        Command(resume={still_pending[0].id: {"decision": "approve", "message": "OK 1001"}}),
        config,
    )
    assert not graph.get_state(config).interrupts
    # Exactly one final AI reply after both are decided.
    assert model.calls == 2
    assert result["messages"][-1].content == "Both refund requests have been processed."

    with db.get_connection(app_db) as conn:
        rows = conn.execute("SELECT order_id, tool_call_id FROM refunds ORDER BY order_id").fetchall()
    assert [dict(r) for r in rows] == [
        {"order_id": "ORD-1001", "tool_call_id": "c-1"},
        {"order_id": "ORD-1002", "tool_call_id": "c-2"},
    ]


def test_resume_after_rebuilding_graph_from_same_checkpoint(env):
    app_db, ckpt_db = env
    config = {"configurable": {"thread_id": "t-rebuild", "user_id": "u1"}}

    # First graph instance pauses on interrupt and saves to ckpt_db.
    saver1 = make_checkpointer(ckpt_db)
    model1 = FakeModel([_refund_call("c-rebuild", "ORD-1001", "Damaged")], "Resumed OK.")
    graph1 = build_graph(saver1, llm_with_tools=model1)
    graph1.invoke({"messages": [HumanMessage(content="Refund ORD-1001")], "memories": []}, config)
    assert len(graph1.get_state(config).interrupts) == 1
    saver1.conn.close()

    # Rebuild a brand-new graph from the same checkpoint file.
    saver2 = make_checkpointer(ckpt_db)
    model2 = FakeModel([], "Resumed OK.")
    graph2 = build_graph(saver2, llm_with_tools=model2)
    pending = graph2.get_state(config).interrupts
    assert len(pending) == 1
    assert pending[0].value["order_id"] == "ORD-1001"

    result = graph2.invoke(
        Command(resume={pending[0].id: {"decision": "approve", "message": "Approved after restart."}}),
        config,
    )
    assert not graph2.get_state(config).interrupts
    assert result["messages"][-1].content == "Resumed OK."
    saver2.conn.close()

    with db.get_connection(app_db) as conn:
        rows = conn.execute("SELECT order_id, tool_call_id FROM refunds").fetchall()
    assert len(rows) == 1
    assert dict(rows[0]) == {"order_id": "ORD-1001", "tool_call_id": "c-rebuild"}


def test_system_prompt_includes_today_and_refund_rule(env):
    from datetime import date

    _, ckpt_db = env
    seen_prompts = []

    class CaptureModel:
        def invoke(self, messages):
            seen_prompts.append(messages[0].content)
            return AIMessage(content="OK")

    saver = make_checkpointer(ckpt_db)
    try:
        graph = build_graph(saver, llm_with_tools=CaptureModel())
        graph.invoke(
            {"messages": [HumanMessage(content="Can I refund ORD-1001?")], "memories": []},
            {"configurable": {"thread_id": "t-prompt", "user_id": "u1"}},
        )
    finally:
        saver.conn.close()

    assert len(seen_prompts) == 1
    assert f"Today's date is {date.today().isoformat()}." in seen_prompts[0]
    assert "For a new refund request, call issue_refund; do not judge eligibility yourself." in seen_prompts[0]
    assert "For a follow-up about a refund, call get_order first" in seen_prompts[0]


def test_system_prompt_keeps_today_and_refund_rule_with_memories(env, monkeypatch):
    from datetime import date

    from app import memory as memory_module

    _, ckpt_db = env
    seen_prompts = []

    class CaptureModel:
        def invoke(self, messages):
            seen_prompts.append(messages[0].content)
            return AIMessage(content="OK")

    monkeypatch.setattr(
        memory_module,
        "search_memories",
        lambda *args, **kwargs: ["User prefers express shipping"],
    )

    saver = make_checkpointer(ckpt_db)
    try:
        graph = build_graph(saver, llm_with_tools=CaptureModel())
        graph.invoke(
            {"messages": [HumanMessage(content="Can I refund ORD-1001?")], "memories": []},
            {"configurable": {"thread_id": "t-prompt-mem", "user_id": "u1"}},
        )
    finally:
        saver.conn.close()

    assert len(seen_prompts) == 1
    assert f"Today's date is {date.today().isoformat()}." in seen_prompts[0]
    assert "For a new refund request, call issue_refund; do not judge eligibility yourself." in seen_prompts[0]
    assert "User prefers express shipping" in seen_prompts[0]
