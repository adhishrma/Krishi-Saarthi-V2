# 🌾 Krishi AI v2 — Multilingual Farmer Advisory Agent

> RAG + tool-using agent + fine-tuned Gemma 3 E2B that answers Indian farmers' crop, pest and disease questions in Hindi and English — with cited sources, evals, and cost tracking.

**Status:** Day 2 of 7 — ingestion and cited RAG working. Agent tools, model routing, evals and demo coming next.

[Live demo](#) · [Fine-tuned model on Hugging Face](#) · [2-min walkthrough](#)

## Why

Most agricultural advice lives in long government PDFs that farmers never read. Krishi AI turns those advisories into short, sourced answers in the farmer's own language, and runs on a small model that's cheap to host.

## Architecture

```
            ┌──────────────┐
 question → │  FastAPI /ask │
            └──────┬───────┘
                   ▼
         ┌──────────────────┐     ┌─────────────────────┐
         │ Retriever         │────▶│ Qdrant (local)       │
         │ multilingual-e5   │     │ advisory chunks      │
         └──────┬───────────┘     └─────────────────────┘
                ▼
         ┌──────────────────┐
         │ LLM (OpenAI-compat│  → Gemma 3 E2B fine-tune (Ollama/vLLM)
         │  client)          │  → or Claude / GPT for hard questions
         └──────┬───────────┘
                ▼
      answer + [1][2] citations + latency/cost log
```

Planned: weather + mandi price tools (Day 3), model router (Day 4), eval harness (Day 5), HF Spaces demo + Langfuse tracing (Day 6).

## Quickstart

```bash
git clone https://github.com/<you>/krishi-ai && cd krishi-ai
uv sync            # or: pip install -e ".[dev]"
cp .env.example .env   # set LLM_BASE_URL / LLM_API_KEY / LLM_MODEL

# 1. Drop advisory PDFs into data/raw/ (see data/SOURCES.md)
uv run krishi ingest data/raw

# 2. Ask a question
uv run krishi ask "गेहूं में पीला रतुआ रोग का इलाज क्या है?"

# 3. Or run the API
uv run uvicorn krishi.api:app --reload
curl -X POST localhost:8000/ask -H "content-type: application/json" \
     -d '{"question":"How to control fall armyworm in maize?"}'
```

Any OpenAI-compatible endpoint works: Ollama serving your Gemma fine-tune (`http://localhost:11434/v1`), vLLM, OpenAI, or an OpenRouter route to Claude.

## Results

| Setup | Accuracy | Cites source | Says "I don't know" correctly | p50 latency | Cost / 1k queries |
| --- | --- | --- | --- | --- | --- |
| Gemma 3 E2B base | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ |
| Gemma 3 E2B fine-tune | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ |
| Fine-tune + RAG | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ |

Filled in on Day 5 from `evals/questions.jsonl`.

## Project layout

```
krishi/
  config.py    settings from .env
  chunking.py  PDF text → overlapping chunks (no heavy deps, unit-tested)
  ingest.py    PDFs → embeddings → Qdrant
  retrieve.py  top-k search
  llm.py       OpenAI-compatible client with retries, timing, token cost
  rag.py       prompt building + cited answers + refusal when context is missing
  api.py       FastAPI app
  cli.py       `krishi ingest` / `krishi ask`
evals/         test questions (Day 5)
tests/         pytest
```

## Roadmap

- [x] Day 1 — PDF ingestion and vector store
- [x] Day 2 — RAG with citations and refusal
- [ ] Day 3 — Agent tools: weather forecast, mandi prices, with retries and fallback
- [ ] Day 4 — Route between Gemma and a larger model, log cost per answer
- [ ] Day 5 — Eval harness + results table
- [ ] Day 6 — Gradio demo on HF Spaces, Langfuse tracing
- [ ] Day 7 — Docs, Loom walkthrough

## Author

**Adhikansh Sharma** — AI engineer, founder of BuzzBee360. [LinkedIn](https://www.linkedin.com/in/theadhikansh)
