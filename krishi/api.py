from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from krishi import __version__
from krishi.rag import ask

app = FastAPI(title="Krishi AI", version=__version__)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/ask")
def ask_endpoint(q: Question) -> dict:
    try:
        return asdict(ask(q.question))
    except Exception as exc:  # surface a clean failure path instead of a stack trace
        raise HTTPException(status_code=503, detail=f"Answer service unavailable: {exc}") from exc
