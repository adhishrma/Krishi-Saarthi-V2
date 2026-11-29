"""Day 2: retrieve -> grounded prompt -> cited answer, refusing when context is missing."""

from dataclasses import asdict, dataclass, field

from krishi.llm import chat
from krishi.retrieve import Hit, search

SYSTEM = """You are Krishi AI, an agricultural advisor for Indian farmers.
Rules:
- Answer ONLY from the numbered context. Cite sources inline like [1] or [2].
- If the context does not contain the answer, say you don't know and suggest contacting
  the local Krishi Vigyan Kendra (KVK). Never invent pesticide names or doses.
- Reply in the same language as the question (Hindi or English). Keep it short and practical:
  what to do, how much, when.
"""

NO_CONTEXT_ANSWER = (
    "I don't have a verified advisory for this question. Please contact your nearest "
    "Krishi Vigyan Kendra (KVK) or call the Kisan Call Centre at 1800-180-1551."
)


@dataclass
class Answer:
    answer: str
    sources: list[dict] = field(default_factory=list)
    model: str | None = None
    latency_ms: int = 0
    cost_usd: float = 0.0


def build_prompt(question: str, hits: list[Hit]) -> list[dict]:
    context = "\n\n".join(
        f"[{i}] ({h.source}, p.{h.page})\n{h.text}" for i, h in enumerate(hits, start=1)
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


def ask(question: str) -> Answer:
    hits = search(question)
    if not hits:  # refuse without spending an LLM call
        return Answer(answer=NO_CONTEXT_ANSWER)
    result = chat(build_prompt(question, hits))
    return Answer(
        answer=result.text,
        sources=[{"n": i, **asdict(h)} for i, h in enumerate(hits, start=1)],
        model=result.model,
        latency_ms=result.latency_ms,
        cost_usd=round(result.cost_usd, 6),
    )
