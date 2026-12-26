from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.config import GEMINI_API_KEY, GEMINI_MODEL
from app.db import init_db
from app.state import State
from app.tools import TOOLS

SYSTEM_PROMPT = (
    "You are a helpful customer support assistant. "
    "Use the available tools to look up orders and create support tickets. "
    "Never invent order details or ticket IDs."
)

llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GEMINI_API_KEY,
)
llm_with_tools = llm.bind_tools(TOOLS)


def chatbot(state: State) -> dict:
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    return {"messages": [llm_with_tools.invoke(messages)]}


builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(TOOLS))

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)


def main() -> None:
    init_db()
    user_id = input("User ID [u1]: ").strip() or "u1"
    thread_id = input("Thread ID [cli-1]: ").strip() or "cli-1"
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}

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
        print("Agent:", result["messages"][-1].text)


if __name__ == "__main__":
    main()
