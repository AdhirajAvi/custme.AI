import json
from pathlib import Path

from app.rag import search_docs_raw

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.jsonl"


def main() -> None:
    rows = [
        json.loads(line)
        for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rag_rows = [r for r in rows if "expected_source" in r]
    if not rag_rows:
        raise SystemExit("No RAG questions with expected_source found.")

    hits = 0
    rr_sum = 0.0

    for row in rag_rows:
        expected = row["expected_source"]
        response = search_docs_raw(row["question"], top_k=4)
        if "error" in response:
            raise SystemExit(response["error"])

        sources = [item["source"] for item in response["results"]]
        rank = None
        for idx, src in enumerate(sources, start=1):
            if src == expected:
                rank = idx
                break

        if rank is not None:
            hits += 1
            rr_sum += 1.0 / rank
            print(f"[HIT  rank={rank}] {row['id']}: expected={expected} got={sources}")
        else:
            print(f"[MISS      ] {row['id']}: expected={expected} got={sources}")

    n = len(rag_rows)
    print(f"\nRecall@4: {hits / n:.2f} ({hits}/{n})")
    print(f"MRR:      {rr_sum / n:.2f}")


if __name__ == "__main__":
    main()
