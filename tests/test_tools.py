import json

import pytest

from app import db, tools


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    db_path = tmp_path / "test_support.db"
    monkeypatch.setattr(db, "DB_PATH", db_path)
    monkeypatch.setattr(tools, "get_connection", lambda: db.get_connection(db_path))
    db.init_db(db_path)
    return db_path


def test_get_order_own_order(temp_db):
    config = {"configurable": {"user_id": "u1"}}
    result = tools.get_order.invoke({"order_id": "ORD-1001"}, config=config)

    assert result["id"] == "ORD-1001"
    assert result["user_id"] == "u1"
    assert result["status"] == "delivered"
    assert len(result["items"]) == 2


def test_get_order_other_user_denied(temp_db):
    config = {"configurable": {"user_id": "u1"}}
    result = tools.get_order.invoke({"order_id": "ORD-1004"}, config=config)

    assert "error" in result
    assert "not found" in result["error"].lower()


def test_get_order_u2_sees_own_order(temp_db):
    config = {"configurable": {"user_id": "u2"}}
    result = tools.get_order.invoke({"order_id": "ORD-1004"}, config=config)

    assert result["id"] == "ORD-1004"
    assert result["user_id"] == "u2"


def test_create_ticket_and_idempotency(temp_db):
    config = {"configurable": {"user_id": "u1"}}
    call = {
        "type": "tool_call",
        "name": "create_ticket",
        "id": "call-ticket-1",
        "args": {
            "subject": "Damaged mouse",
            "description": "The wireless mouse scroll wheel is broken.",
            "order_id": "ORD-1001",
        },
    }

    first = json.loads(tools.create_ticket.invoke(call, config=config).content)
    second = json.loads(tools.create_ticket.invoke(call, config=config).content)

    assert first["id"] == second["id"]
    assert first["user_id"] == "u1"
    assert first["order_id"] == "ORD-1001"
    assert first["tool_call_id"] == "call-ticket-1"

    with db.get_connection(temp_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    assert count == 1


def test_create_ticket_rejects_other_users_order(temp_db):
    config = {"configurable": {"user_id": "u1"}}
    call = {
        "type": "tool_call",
        "name": "create_ticket",
        "id": "call-ticket-2",
        "args": {
            "subject": "Issue with order",
            "description": "Trying to open a ticket for another user's order.",
            "order_id": "ORD-1004",
        },
    }

    result = json.loads(tools.create_ticket.invoke(call, config=config).content)
    assert "error" in result
    assert "not found" in result["error"].lower()

    with db.get_connection(temp_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    assert count == 0


def test_get_order_without_order_id_lists_only_users_orders(temp_db):
    config = {"configurable": {"user_id": "u1"}}
    result = tools.get_order.invoke({}, config=config)

    assert "orders" in result
    ids = {o["id"] for o in result["orders"]}
    assert ids == {"ORD-1001", "ORD-1002", "ORD-1003", "ORD-1005"}
    assert "ORD-1004" not in ids
    by_id = {o["id"]: o for o in result["orders"]}
    assert by_id["ORD-1001"]["products"] == ["Wireless Mouse", "USB-C Hub"]
    assert by_id["ORD-1001"]["refund_status"] == "none"
