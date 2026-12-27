import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import Command

from app import db, memory as memory_module, tools
from app.graph import build_graph, make_checkpointer


class FakeMemoryStore:
    def __init__(self, seed: dict[str, list[str]] | None = None, fail_search=False, fail_add=False):
        self.store: dict[str, list[str]] = {k: list(v) for k, v in (seed or {}).items()}
        self.search_calls: list[tuple[str, str]] = []
        self.add_calls: list[tuple[str, list[dict]]] = []
        self.fail_search = fail_search
        self.fail_add = fail_add

    def search(self, query: str, *, top_k: int = 5, filters: dict | None = None):
        if self.fail_search:
            raise RuntimeError("Qdrant down")
        uid = (filters or {}).get("user_id", "")
        self.search_calls.append((uid, query))
        return {"results": [{"memory": m} for m in self.store.get(uid, [])[:top_k]]}

    def add(self, messages: list[dict], *, user_id: str | None = None):
        if self.fail_add:
            raise RuntimeError("Mem0 add failed")
        self.add_calls.append((user_id or "", messages))


class RecordingModel:
    def __init__(self, tool_calls: list[dict] | None = None, reply: str = "Got it."):
        self.tool_calls = tool_calls or []
        self.reply = reply
        self.seen_system_prompts: list[str] = []
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        sys_msg = messages[0]
        assert isinstance(sys_msg, SystemMessage)
        self.seen_system_prompts.append(sys_msg.content)
        if self.calls == 1 and self.tool_calls:
            return AIMessage(content="", tool_calls=self.tool_calls)
        return AIMessage(content=self.reply)


@pytest.fixture
def env(tmp_path, monkeypatch):
    app_db = tmp_path / "app.db"
    ckpt_db = tmp_path / "checkpoints.db"
    monkeypatch.setattr(db, "DB_PATH", app_db)
    monkeypatch.setattr(tools, "get_connection", lambda: db.get_connection(app_db))
    monkeypatch.setattr(memory_module, "search_memories", memory_module.search_memories.__wrapped__ if hasattr(memory_module.search_memories, "__wrapped__") else _real_search)
    monkeypatch.setattr(memory_module, "add_memory", _real_add)
    db.init_db(app_db)
    return app_db, ckpt_db


def _real_search(query: str, user_id: str, top_k: int = 5, memory=None) -> list[str]:
    response = memory.search(query=query, top_k=top_k, filters={"user_id": user_id})
    items = response.get("results", []) if isinstance(response, dict) else response
    return [str(item.get("memory", "")).strip() for item in items if item.get("memory")]


def _real_add(messages: list[dict], user_id: str, memory=None) -> None:
    memory.add(messages, user_id=user_id)


def _refund_call(call_id: str, order_id: str, reason: str = "Damaged") -> dict:
    return {
        "id": call_id,
        "name": "issue_refund",
        "args": {"order_id": order_id, "reason": reason},
        "type": "tool_call",
    }


def test_user_isolation_and_memories_reach_prompt(env):
    _, ckpt_db = env
    fake_mem = FakeMemoryStore(
        seed={
            "u1": ["User prefers express shipping"],
            "u2": ["User had trouble with Laptop Sleeve zipper"],
        }
    )
    saver = make_checkpointer(ckpt_db)
    try:
        model_u1 = RecordingModel(reply="Noted for u1.")
        g = build_graph(saver, llm_with_tools=model_u1, memory=fake_mem)
        g.invoke(
            {"messages": [HumanMessage(content="How fast is shipping?")], "memories": ["STALE"]},
            {"configurable": {"thread_id": "t-u1", "user_id": "u1"}},
        )
        assert "User prefers express shipping" in model_u1.seen_system_prompts[0]
        assert "Laptop Sleeve zipper" not in model_u1.seen_system_prompts[0]
        assert "STALE" not in model_u1.seen_system_prompts[0]
        assert "background context only" in model_u1.seen_system_prompts[0].lower()

        model_u2 = RecordingModel(reply="Noted for u2.")
        g2 = build_graph(saver, llm_with_tools=model_u2, memory=fake_mem)
        g2.invoke(
            {"messages": [HumanMessage(content="Any tips?")], "memories": []},
            {"configurable": {"thread_id": "t-u2", "user_id": "u2"}},
        )
        assert "User had trouble with Laptop Sleeve zipper" in model_u2.seen_system_prompts[0]
        assert "express shipping" not in model_u2.seen_system_prompts[0]
    finally:
        saver.conn.close()


def test_memory_failure_does_not_break_chat(env):
    _, ckpt_db = env
    broken = FakeMemoryStore(fail_search=True, fail_add=True)
    saver = make_checkpointer(ckpt_db)
    try:
        model = RecordingModel(reply="Still working!")
        g = build_graph(saver, llm_with_tools=model, memory=broken)
        result = g.invoke(
            {"messages": [HumanMessage(content="Hello")], "memories": []},
            {"configurable": {"thread_id": "t-fail", "user_id": "u1"}},
        )
        assert result["messages"][-1].content == "Still working!"
        assert result["memories"] == []
    finally:
        saver.conn.close()


def test_one_save_per_turn_including_after_approval(env):
    _, ckpt_db = env
    fake_mem = FakeMemoryStore()
    saver = make_checkpointer(ckpt_db)
    try:
        model = RecordingModel([_refund_call("c-m1", "ORD-1001", "Broken")], reply="Refund approved.")
        g = build_graph(saver, llm_with_tools=model, memory=fake_mem)
        cfg = {"configurable": {"thread_id": "t-mem-ref", "user_id": "u1"}}

        g.invoke({"messages": [HumanMessage(content="Please refund ORD-1001")], "memories": []}, cfg)
        # Must NOT have saved while paused on interrupt.
        assert len(fake_mem.add_calls) == 0

        intr = g.get_state(cfg).interrupts[0]
        g.invoke(Command(resume={intr.id: {"decision": "approve", "message": "Secret admin note"}}), cfg)

        # Saved exactly ONCE, containing only the latest user message and final reply.
        assert len(fake_mem.add_calls) == 1
        uid, saved_msgs = fake_mem.add_calls[0]
        assert uid == "u1"
        assert saved_msgs == [
            {"role": "user", "content": "Please refund ORD-1001"},
            {"role": "assistant", "content": "Refund approved."},
        ]
        # Admin note must NOT be sent to Mem0.
        assert "Secret admin note" not in str(saved_msgs)
    finally:
        saver.conn.close()


def test_two_refunds_save_only_once_after_both_decided(env):
    _, ckpt_db = env
    fake_mem = FakeMemoryStore()
    saver = make_checkpointer(ckpt_db)
    try:
        model = RecordingModel(
            [_refund_call("c-m2a", "ORD-1001"), _refund_call("c-m2b", "ORD-1002")],
            reply="Both refunds handled.",
        )
        g = build_graph(saver, llm_with_tools=model, memory=fake_mem)
        cfg = {"configurable": {"thread_id": "t-mem-two", "user_id": "u1"}}

        g.invoke({"messages": [HumanMessage(content="Refund ORD-1001 and ORD-1002")], "memories": []}, cfg)
        assert len(fake_mem.add_calls) == 0

        by_order = {i.value["order_id"]: i for i in g.get_state(cfg).interrupts}
        g.invoke(Command(resume={by_order["ORD-1002"].id: {"decision": "approve", "message": "ok"}}), cfg)
        assert len(fake_mem.add_calls) == 0

        g.invoke(Command(resume={by_order["ORD-1001"].id: {"decision": "reject", "message": "no"}}), cfg)
        assert len(fake_mem.add_calls) == 1
        assert fake_mem.add_calls[0][1] == [
            {"role": "user", "content": "Refund ORD-1001 and ORD-1002"},
            {"role": "assistant", "content": "Both refunds handled."},
        ]
    finally:
        saver.conn.close()
