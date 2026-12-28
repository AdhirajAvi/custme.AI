import logging
import sqlite3
from datetime import date
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, Send

from app import memory as memory_module
from app.config import GEMINI_API_KEY, GEMINI_MODEL
from app.db import init_db
from app.state import State
from app.tools import TOOLS

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DB_PATH = BASE_DIR / "data" / "checkpoints.db"

SYSTEM_PROMPT = (
    "You are a helpful customer support assistant. "
    "Ask the customer for missing details such as the order ID. "
    "If an order is not found, ask the customer to check the ID; do not escalate for that alone. "
    "For a new refund request, call issue_refund; do not judge eligibility yourself. "
    "If a customer requests refunds for multiple orders in one message, call issue_refund once per order in the same turn. "
    "For a follow-up about a refund, call get_order first (without order_id if not given); "
    "if only one order has a refund_status other than none, report that order directly without asking which; "
    "if the order's refund_status is pending, say it awaits admin review and do not call issue_refund; "
    "if several orders could match, ask which order. "
    "If a customer asks about their own past issues or preferences and none appear in their background memories, "
    "say you have no record of it; do not present general product issues as their history. "
    "When nothing is found, say you don't have that information; do not guess what the store sells. "
    "Answer from tool results and admit when nothing relevant is found. "
    "Use human_assistance only when other tools cannot solve the query. "
    "Never claim a refund is processed, paid, or happened; only say what the tools return. "
    "Never invent order details or ticket IDs."
)


def make_llm():
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
    ).bind_tools(TOOLS)


def _message_text(msg) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def _latest_human_text(messages: list) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return _message_text(msg)
    return ""


def _latest_ai_text(messages: list) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            text = _message_text(msg)
            if text:
                return text
    return ""


def build_graph(checkpointer, llm_with_tools=None, memory=None):
    model = llm_with_tools if llm_with_tools is not None else make_llm()

    def load_memory(state: State, config: RunnableConfig) -> dict:
        user_id = config.get("configurable", {}).get("user_id")
        query = _latest_human_text(state["messages"])
        if not user_id or not query:
            return {"memories": []}
        try:
            results = memory_module.search_memories(query, user_id=str(user_id), memory=memory)
        except Exception as exc:
            logger.warning("load_memory failed for user_id=%s: %s", user_id, exc)
            results = []
        # Replace old memories with the latest search results.
        return {"memories": list(results)}

    def chatbot(state: State) -> dict:
        system_content = f"Today's date is {date.today().isoformat()}.\n\n{SYSTEM_PROMPT}"
        memories = state.get("memories") or []
        if memories:
            bullet_list = "\n".join(f"- {m}" for m in memories)
            system_content = (
                f"{system_content}\n\n"
                "Customer background memories (background context only; "
                "order and refund facts must still come from tools):\n"
                f"{bullet_list}"
            )
        messages = [SystemMessage(content=system_content), *state["messages"]]
        return {"messages": [model.invoke(messages)]}

    def save_memory(state: State, config: RunnableConfig) -> dict:
        user_id = config.get("configurable", {}).get("user_id")
        user_text = _latest_human_text(state["messages"])
        reply_text = _latest_ai_text(state["messages"])
        if user_id and user_text and reply_text:
            try:
                memory_module.add_memory(
                    [
                        {"role": "user", "content": user_text},
                        {"role": "assistant", "content": reply_text},
                    ],
                    user_id=str(user_id),
                    memory=memory,
                )
            except Exception as exc:
                logger.warning("save_memory failed for user_id=%s: %s", user_id, exc)
        return {}

    def route_tools(state: State):
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", None)
        if tool_calls:
            return [Send("tools", [call]) for call in tool_calls]
        return "save_memory"

    builder = StateGraph(State)
    builder.add_node("load_memory", load_memory)
    builder.add_node("chatbot", chatbot)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("save_memory", save_memory)

    builder.add_edge(START, "load_memory")
    builder.add_edge("load_memory", "chatbot")
    builder.add_conditional_edges("chatbot", route_tools, ["tools", "save_memory"])
    builder.add_edge("tools", "chatbot")
    builder.add_edge("save_memory", END)

    return builder.compile(checkpointer=checkpointer)


def make_checkpointer(db_path: Path | str | None = None) -> SqliteSaver:
    path = Path(db_path) if db_path is not None else CHECKPOINT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


checkpointer = make_checkpointer()
graph = build_graph(checkpointer)


def handle_interrupts(app_graph, config: dict) -> dict | None:
    result = None
    while True:
        state = app_graph.get_state(config)
        pending = state.interrupts
        if not pending:
            return result

        intr = pending[0]
        print(f"\n[ADMIN NEEDED] Interrupt ID: {intr.id}")
        print("Payload:", intr.value)
        if isinstance(intr.value, dict) and intr.value.get("type") == "refund":
            decision = input("Decision [approve/reject]: ").strip().lower()
            message = input("Admin message: ").strip()
            value = {"decision": decision, "message": message}
        else:
            value = input("Admin reply: ").strip()
        result = app_graph.invoke(Command(resume={intr.id: value}), config=config)


def main() -> None:
    init_db()
    user_id = input("User ID [u1]: ").strip() or "u1"
    thread_id = input("Thread ID [cli-1]: ").strip() or "cli-1"
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}

    # Resume any pending interrupt before accepting a new customer message.
    resumed = handle_interrupts(graph, config)
    if resumed is not None:
        print("Agent:", resumed["messages"][-1].text)

    print("Customer support chat ready. Type 'quit' to exit.")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_input.lower() in {"quit", "exit"}:
            break
        if not user_input:
            continue

        result = graph.invoke(
            {"messages": [HumanMessage(content=user_input)], "memories": []},
            config=config,
        )
        resumed = handle_interrupts(graph, config)
        final = resumed if resumed is not None else result
        print("Agent:", final["messages"][-1].text)


if __name__ == "__main__":
    main()
