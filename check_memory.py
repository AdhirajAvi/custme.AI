from app.config import EMBEDDING_DIM, GEMINI_API_KEY, MEM0_COLLECTION
from app.memory import MEM0_HISTORY_DB_PATH, get_memory, search_memories


def main() -> None:
    if not GEMINI_API_KEY:
        raise SystemExit("GEMINI_API_KEY is not set in .env.")

    mem = get_memory()
    print(f"Collection: {MEM0_COLLECTION} (dim={EMBEDDING_DIM})")
    print(f"History DB: {MEM0_HISTORY_DB_PATH}")

    added = mem.add(
        [
            {
                "role": "user",
                "content": "I prefer express shipping and I previously had trouble with my Wireless Mouse scroll wheel.",
            }
        ],
        user_id="u1",
    )
    print("Added for u1:", added)

    u1_hits = search_memories("What shipping speed do I prefer?", user_id="u1", memory=mem)
    u2_hits = search_memories("What shipping speed do I prefer?", user_id="u2", memory=mem)

    print("Search as u1:", u1_hits)
    print("Search as u2:", u2_hits)

    assert u1_hits, "Expected u1 to retrieve its own memory."
    assert not u2_hits, "Expected u2 to NOT see u1's memory."
    print("PASS: u1 sees its memory and u2 is isolated.")


if __name__ == "__main__":
    main()
