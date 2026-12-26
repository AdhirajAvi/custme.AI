from langchain_google_genai import GoogleGenerativeAIEmbeddings
from qdrant_client import QdrantClient

from app.config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    GEMINI_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_URL,
)


def _make_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY,
        output_dimensionality=EMBEDDING_DIM,
    )


def search_docs_raw(
    query: str,
    top_k: int = 4,
    client: QdrantClient | None = None,
    embeddings=None,
    collection_name: str = QDRANT_COLLECTION,
) -> dict:
    """Query Qdrant for the top_k matching documentation chunks."""
    try:
        qdrant = client if client is not None else QdrantClient(url=QDRANT_URL)
        embedder = embeddings if embeddings is not None else _make_embeddings()
        query_vector = embedder.embed_query(query)
        response = qdrant.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
        )
        results = [
            {
                "text": (point.payload or {}).get("text", ""),
                "source": (point.payload or {}).get("source", ""),
                "score": round(float(point.score), 4),
            }
            for point in response.points
        ]
        return {"results": results}
    except Exception as exc:
        return {"error": f"Document search service unavailable: {exc}"}
