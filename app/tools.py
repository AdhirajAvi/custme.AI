from datetime import date
from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.types import interrupt

from app.db import get_connection
from app.kg import query_graph_raw
from app.rag import search_docs_raw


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


def _check_refund_eligibility(
    conn, user_id: str, order_id: str
) -> tuple[dict | None, str | None]:
    order = conn.execute(
        """
        SELECT id, user_id, status, total_amount, delivered_at
        FROM orders
        WHERE id = ? AND user_id = ?
        """,
        (order_id, user_id),
    ).fetchone()
    if order is None:
        return None, f"Order {order_id} not found."
    if order["status"] != "delivered" or not order["delivered_at"]:
        return None, f"Order {order_id} is not delivered yet (status: {order['status']})."

    delivered_date = date.fromisoformat(order["delivered_at"][:10])
    days_since_delivery = (date.today() - delivered_date).days
    if days_since_delivery > 7:
        return (
            None,
            f"Order {order_id} was delivered {days_since_delivery} days ago, outside the 7-day refund window.",
        )

    existing_refund = conn.execute(
        "SELECT id FROM refunds WHERE order_id = ?",
        (order_id,),
    ).fetchone()
    if existing_refund is not None:
        return None, f"Order {order_id} has already been refunded."

    return dict(order), None


@tool
def issue_refund(
    order_id: str,
    reason: str,
    config: RunnableConfig,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> dict:
    """Issue a full refund for an eligible order after human admin approval."""
    user_id = _get_user_id(config)

    # Read-only check before interrupt: never write to the DB before interrupt().
    with get_connection() as conn:
        order, error = _check_refund_eligibility(conn, user_id, order_id)
    if error is not None or order is None:
        return {"status": "ineligible", "order_id": order_id, "error": error}

    amount = order["total_amount"]
    response = interrupt(
        {
            "type": "refund",
            "user_id": user_id,
            "order_id": order_id,
            "amount": amount,
            "reason": reason,
        }
    )

    decision = str(response.get("decision", "")).strip().lower()
    message = str(response.get("message", "")).strip()
    if decision != "approve":
        return {
            "status": "rejected",
            "order_id": order_id,
            "amount": amount,
            "message": message or "Refund rejected by admin.",
        }

    # Re-check idempotency and eligibility before writing.
    with get_connection() as conn:
        existing_by_call = conn.execute(
            """
            SELECT id, tool_call_id, user_id, order_id, amount, reason, status, created_at
            FROM refunds
            WHERE tool_call_id = ?
            """,
            (tool_call_id,),
        ).fetchone()
        if existing_by_call is not None:
            result = dict(existing_by_call)
            result["message"] = message
            return result

        order, error = _check_refund_eligibility(conn, user_id, order_id)
        if error is not None or order is None:
            return {"status": "ineligible", "order_id": order_id, "error": error}

        cursor = conn.execute(
            """
            INSERT INTO refunds (tool_call_id, user_id, order_id, amount, reason, status)
            VALUES (?, ?, ?, ?, ?, 'approved')
            """,
            (tool_call_id, user_id, order_id, order["total_amount"], reason),
        )
        row = conn.execute(
            """
            SELECT id, tool_call_id, user_id, order_id, amount, reason, status, created_at
            FROM refunds
            WHERE id = ?
            """,
            (cursor.lastrowid,),
        ).fetchone()

    result = dict(row)
    result["message"] = message
    return result


@tool
def human_assistance(query: str, config: RunnableConfig) -> str:
    """Ask a human support admin for help when other tools cannot solve the query."""
    user_id = _get_user_id(config)
    response = interrupt({"type": "help", "user_id": user_id, "query": query})
    if isinstance(response, dict):
        return str(response.get("message", response))
    return str(response)


@tool
def search_docs(query: str) -> dict:
    """Search support policy, shipping, warranty, troubleshooting, and account FAQ documents.

    Use this tool for general company policies, refund rules, shipping times,
    warranty terms, troubleshooting steps, and account FAQs. Returns the top 4
    matching chunks with text, source filename, and similarity score.
    """
    return search_docs_raw(query, top_k=4)


@tool
def query_graph(product: str, symptom: str | None = None) -> dict:
    """Look up a product's components, known issues, fixes, and warranty/refund policies.

    Use this tool for structured product-relationship questions such as which
    components a product has, what fixes a known symptom, or which policies
    cover a specific product. Pass an optional symptom keyword to narrow issues.
    """
    return query_graph_raw(product=product, symptom=symptom)


TOOLS = [search_docs, query_graph, get_order, create_ticket, issue_refund, human_assistance]
