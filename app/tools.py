from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool

from app.db import get_connection


def _get_user_id(config: RunnableConfig) -> str:
    user_id = config.get("configurable", {}).get("user_id")
    if not user_id:
        raise ValueError("user_id must be provided in config['configurable']")
    return str(user_id)


@tool
def get_order(order_id: str, config: RunnableConfig) -> dict:
    """Look up details and items for one of the current user's orders."""
    user_id = _get_user_id(config)
    with get_connection() as conn:
        order = conn.execute(
            """
            SELECT id, user_id, status, total_amount, created_at, delivered_at
            FROM orders
            WHERE id = ? AND user_id = ?
            """,
            (order_id, user_id),
        ).fetchone()

        if order is None:
            return {"error": f"Order {order_id} not found."}

        items = conn.execute(
            """
            SELECT product_name, quantity, unit_price
            FROM order_items
            WHERE order_id = ?
            """,
            (order_id,),
        ).fetchall()

    result = dict(order)
    result["items"] = [dict(item) for item in items]
    return result


@tool
def create_ticket(
    subject: str,
    description: str,
    config: RunnableConfig,
    tool_call_id: Annotated[str, InjectedToolCallId],
    order_id: str | None = None,
) -> dict:
    """Create a support ticket for the current user, optionally linked to an order."""
    user_id = _get_user_id(config)
    with get_connection() as conn:
        existing = conn.execute(
            """
            SELECT id, tool_call_id, user_id, order_id, subject, description, status, created_at
            FROM tickets
            WHERE tool_call_id = ?
            """,
            (tool_call_id,),
        ).fetchone()
        if existing is not None:
            return dict(existing)

        if order_id is not None:
            order = conn.execute(
                "SELECT id FROM orders WHERE id = ? AND user_id = ?",
                (order_id, user_id),
            ).fetchone()
            if order is None:
                return {"error": f"Order {order_id} not found."}

        cursor = conn.execute(
            """
            INSERT INTO tickets (tool_call_id, user_id, order_id, subject, description)
            VALUES (?, ?, ?, ?, ?)
            """,
            (tool_call_id, user_id, order_id, subject, description),
        )
        row = conn.execute(
            """
            SELECT id, tool_call_id, user_id, order_id, subject, description, status, created_at
            FROM tickets
            WHERE id = ?
            """,
            (cursor.lastrowid,),
        ).fetchone()

    return dict(row)


TOOLS = [get_order, create_ticket]
