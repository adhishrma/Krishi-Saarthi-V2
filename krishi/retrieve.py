from dataclasses import dataclass

from krishi.config import get_settings
from krishi.ingest import embed, get_client


@dataclass
class Hit:
    text: str
    source: str
    page: int
    score: float


def search(question: str, k: int | None = None, min_score: float = 0.75) -> list[Hit]:
    """Top-k chunks above a similarity floor (tune min_score on your eval set)."""
    s = get_settings()
    vector = embed([question], kind="query")[0]
    result = get_client().query_points(s.collection, query=vector, limit=k or s.top_k)
    return [
        Hit(p.payload["text"], p.payload["source"], p.payload["page"], p.score)
        for p in result.points
        if p.score >= min_score
    ]
