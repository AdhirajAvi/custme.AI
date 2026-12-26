import re
import uuid
from pathlib import Path

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    GEMINI_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_URL,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "data" / "docs"
HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$")


def split_by_heading(text: str, source: str) -> list[dict]:
    """Split a markdown document into chunks by heading."""
    doc_title = ""
    current_heading = ""
    buffer: list[str] = []
    chunks: list[dict] = []

    def flush() -> None:
        body = "\n".join(line for line in buffer).strip()
        if not body:
            return
        header = current_heading or doc_title or source
        full_text = f"{doc_title} - {header}\n{body}" if doc_title and header != doc_title else f"{header}\n{body}"
        chunk_index = len(chunks)
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{chunk_index}:{header}"))
        chunks.append(
            {
                "id": point_id,
                "source": source,
                "heading": header,
                "text": full_text,
            }
        )

    for raw_line in text.splitlines():
        match = HEADING_RE.match(raw_line.strip())
        if match:
            level = len(match.group(1))
            title = match.group(2).strip()
            if level == 1:
                flush()
                buffer.clear()
                doc_title = title
                current_heading = ""
            else:
                flush()
                buffer.clear()
                current_heading = title
        else:
            buffer.append(raw_line)

    flush()
    return chunks


def load_chunks(docs_dir: Path | None = None) -> list[dict]:
    target = docs_dir if docs_dir is not None else DOCS_DIR
    all_chunks: list[dict] = []
    for path in sorted(target.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        all_chunks.extend(split_by_heading(content, source=path.name))
    return all_chunks


def make_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY,
        output_dimensionality=EMBEDDING_DIM,
    )


def ingest_docs(
    docs_dir: Path | None = None,
    client: QdrantClient | None = None,
    embeddings=None,
    collection_name: str = QDRANT_COLLECTION,
    vector_size: int = EMBEDDING_DIM,
) -> int:
    chunks = load_chunks(docs_dir)
    if not chunks:
        return 0

    qdrant = client if client is not None else QdrantClient(url=QDRANT_URL)
    embedder = embeddings if embeddings is not None else make_embeddings()

    if not qdrant.collection_exists(collection_name):
        qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    vectors = embedder.embed_documents([c["text"] for c in chunks])
    points = [
        PointStruct(
            id=chunk["id"],
            vector=vector,
            payload={
                "text": chunk["text"],
                "source": chunk["source"],
                "heading": chunk["heading"],
            },
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    qdrant.upsert(collection_name=collection_name, points=points)
    return len(points)


def main() -> None:
    if not GEMINI_API_KEY:
        raise SystemExit("GEMINI_API_KEY is not set in .env.")
    count = ingest_docs()
    print(f"Upserted {count} chunks into Qdrant collection '{QDRANT_COLLECTION}'.")


if __name__ == "__main__":
    main()
