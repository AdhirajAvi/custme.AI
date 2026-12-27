import sqlite3
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, Send

from app.config import GEMINI_API_KEY, GEMINI_MODEL
from app.db import init_db
from app.state import State
from app.tools import TOOLS

BASE_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DB_PATH = BASE_DIR / "data" / "checkpoints.db"

SYSTEM_PROMPT = (
    "You are a helpful customer support assistant. "
    "Ask the customer for missing details such as the order ID. "
    "If an order is not found, ask the customer to check the ID; do not escalate for that alone. "
    "When nothing is found, say you don't have that information; do not guess what the store sells. "
    "Answer from tool results and admit when nothing relevant is found. "
    "Use human_assistance only when other tools cannot solve the query. "
    "Never claim a refund happened unless the tool result says so. "
    "Never invent order details or ticket IDs."
)


def make_llm():
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
    ).bind_tools(TOOLS)


def build_graph(checkpointer, llm_with_tools=None):
    model = llm_with_tools if llm_with_tools is not None else make_llm()

    def chatbot(state: State) -> dict:
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [model.invoke(messages)]}

    def route_tools(state: State):
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", None)
        if tool_calls:
            return [Send("tools", [call]) for call in tool_calls]
        return END

    builder = StateGraph(State)
    builder.add_node("chatbot", chatbot)
    builder.add_node("tools", ToolNode(TOOLS))

    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", route_tools, ["tools", END])
    builder.add_edge("tools", "chatbot")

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
