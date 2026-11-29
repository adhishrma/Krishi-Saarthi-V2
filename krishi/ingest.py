"""Day 1: PDFs -> chunks -> multilingual embeddings -> Qdrant (local, no server needed)."""

import uuid
from functools import lru_cache
from pathlib import Path

from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from krishi.chunking import Chunk, chunk_pages
from krishi.config import get_settings


@lru_cache
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(get_settings().embed_model)


@lru_cache
def get_client() -> QdrantClient:
    return QdrantClient(path=get_settings().qdrant_path)


def embed(texts: list[str], kind: str) -> list[list[float]]:
    # e5 models expect "query: " / "passage: " prefixes
    prefixed = [f"{kind}: {t}" for t in texts]
    return get_embedder().encode(prefixed, normalize_embeddings=True, batch_size=32).tolist()


def read_pdf(path: Path) -> list[str]:
    reader = PdfReader(str(path))
    return [page.extract_text() or "" for page in reader.pages]


def ensure_collection(dim: int) -> None:
    s, client = get_settings(), get_client()
    if not client.collection_exists(s.collection):
        client.create_collection(s.collection, VectorParams(size=dim, distance=Distance.COSINE))


def ingest_dir(folder: str | Path) -> int:
    s, client = get_settings(), get_client()
    pdfs = sorted(Path(folder).glob("**/*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {folder}")

    total = 0
    for pdf in pdfs:
        chunks: list[Chunk] = chunk_pages(read_pdf(pdf), source=pdf.name)
        if not chunks:
            print(f"  skipped {pdf.name}: no extractable text (scanned? needs OCR)")
            continue
        vectors = embed([c.text for c in chunks], kind="passage")
        ensure_collection(len(vectors[0]))
        points = [
            PointStruct(
                # deterministic id -> re-ingesting the same file updates instead of duplicating
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.source}:{c.page}:{i}")),
                vector=v,
                payload={"text": c.text, "source": c.source, "page": c.page},
            )
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ]
        client.upsert(s.collection, points)
        total += len(points)
        print(f"  {pdf.name}: {len(points)} chunks")
    return total
