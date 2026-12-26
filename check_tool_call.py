from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import GEMINI_API_KEY, GEMINI_MODEL


@tool
def get_order(order_id: str) -> str:
    """Look up an order by its order ID (e.g. ORD-1001)."""
    return f"Stub result for {order_id}"


def main() -> None:
    if not GEMINI_API_KEY:
        raise SystemExit(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
    ).bind_tools([get_order])

    response = llm.invoke("Where is my order ORD-1001?")
    print("Model:", GEMINI_MODEL)
    print("Tool calls:", response.tool_calls)

    assert response.tool_calls, "Expected at least one tool call from Gemini."
    print("PASS: Gemini returned a tool call.")


if __name__ == "__main__":
    main()
