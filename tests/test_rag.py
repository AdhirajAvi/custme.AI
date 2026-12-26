from types import SimpleNamespace

from app import ingest, rag, tools


class FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t)), 1.0, 0.5, 0.25] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0, 0.5, 0.25]


class FakeQdrantClient:
    def __init__(self):
        self.collections: set[str] = set()
        self.points: dict[str, dict] = {}

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(self, collection_name: str, vectors_config) -> None:
        self.collections.add(collection_name)

    def upsert(self, collection_name: str, points: list) -> None:
        for p in points:
            self.points[p.id] = {"id": p.id, "vector": p.vector, "payload": p.payload}

    def query_points(self, collection_name: str, query: list[float], limit: int = 4):
        items = list(self.points.values())[:limit]
        pts = [
            SimpleNamespace(id=item["id"], score=0.95 - i * 0.05, payload=item["payload"])
            for i, item in enumerate(items)
        ]
        return SimpleNamespace(points=pts)


class BrokenQdrantClient:
    def query_points(self, collection_name: str, query: list[float], limit: int = 4):
        raise ConnectionError("Connection refused")


def test_split_by_heading():
    md = "# Refund Policy\n\n## Window\nWithin 7 days.\n\n## Approval\nAdmin required.\n"
    chunks = ingest.split_by_heading(md, source="refund_policy.md")

    assert len(chunks) == 2
    assert chunks[0]["source"] == "refund_policy.md"
    assert "7 days" in chunks[0]["text"]
    assert chunks[1]["heading"] == "Approval"
    assert "Admin required" in chunks[1]["text"]


def test_ingest_is_idempotent():
    client = FakeQdrantClient()
    embeddings = FakeEmbeddings()

    first_count = ingest.ingest_docs(client=client, embeddings=embeddings, vector_size=4)
    stored_after_first = len(client.points)

    second_count = ingest.ingest_docs(client=client, embeddings=embeddings, vector_size=4)
    stored_after_second = len(client.points)

    assert first_count > 0
    assert first_count == second_count
    assert stored_after_first == first_count
    assert stored_after_second == stored_after_first


def test_search_docs_returns_top_4_with_fields():
    client = FakeQdrantClient()
    embeddings = FakeEmbeddings()
    ingest.ingest_docs(client=client, embeddings=embeddings, vector_size=4)

    result = rag.search_docs_raw("refund window", top_k=4, client=client, embeddings=embeddings)

    assert "results" in result
    assert len(result["results"]) == 4
    for item in result["results"]:
        assert set(item.keys()) == {"text", "source", "score"}
        assert isinstance(item["score"], float)


def test_search_docs_handles_service_down(monkeypatch):
    monkeypatch.setattr(
        rag,
        "search_docs_raw",
        rag.search_docs_raw,
    )
    result = rag.search_docs_raw(
        "refund window",
        client=BrokenQdrantClient(),
        embeddings=FakeEmbeddings(),
    )
    assert "error" in result
    assert "unavailable" in result["error"].lower()


def test_search_docs_tool_in_tools_list():
    names = [t.name for t in tools.TOOLS]
    assert "search_docs" in names
