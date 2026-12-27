import logging
from pathlib import Path

from app.config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    MEM0_COLLECTION,
    QDRANT_URL,
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MEM0_HISTORY_DB_PATH = BASE_DIR / "data" / "mem0_history.db"

MEMORY_INSTRUCTIONS = (
    "Only store durable customer preferences (e.g. shipping speed, contact preferences) "
    "and past product problems. Do NOT store order status, refund status, payment details, "
    "or admin notes."
)

_memory_instance = None


def build_mem0_config() -> dict:
    MEM0_HISTORY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return {
        "llm": {
            "provider": "gemini",
            "config": {
                "model": GEMINI_MODEL,
                "api_key": GEMINI_API_KEY,
                "temperature": 0.1,
            },
        },
        "embedder": {
            "provider": "gemini",
            "config": {
                "model": EMBEDDING_MODEL,
                "api_key": GEMINI_API_KEY,
                "embedding_dims": EMBEDDING_DIM,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": MEM0_COLLECTION,
                "url": QDRANT_URL,
                "embedding_model_dims": EMBEDDING_DIM,
            },
        },
        "history_db_path": str(MEM0_HISTORY_DB_PATH),
        "custom_instructions": MEMORY_INSTRUCTIONS,
    }


def get_memory():
    global _memory_instance
    if _memory_instance is None:
        from mem0 import Memory

        _memory_instance = Memory.from_config(build_mem0_config())
    return _memory_instance


def search_memories(query: str, user_id: str, top_k: int = 5, memory=None) -> list[str]:
    """Search memories for a specific user_id. Returns empty list on failure."""
    try:
        mem = memory if memory is not None else get_memory()
        response = mem.search(
            query=query,
            top_k=top_k,
            filters={"user_id": user_id},
        )
        items = response.get("results", []) if isinstance(response, dict) else response
        return [str(item.get("memory", "")).strip() for item in items if item.get("memory")]
    except Exception as exc:
        logger.warning("Mem0 search failed for user_id=%s: %s", user_id, exc)
        return []


def add_memory(messages: list[dict], user_id: str, memory=None) -> None:
    """Save conversation messages for a specific user_id. Logs and ignores failures."""
    try:
        mem = memory if memory is not None else get_memory()
        mem.add(messages, user_id=user_id)
    except Exception as exc:
        logger.warning("Mem0 add failed for user_id=%s: %s", user_id, exc)
