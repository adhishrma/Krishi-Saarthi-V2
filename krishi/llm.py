"""OpenAI-compatible chat client with retries, timing and cost accounting."""

import time
from dataclasses import dataclass
from functools import lru_cache

from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from krishi.config import get_settings


@dataclass
class LLMResult:
    text: str
    model: str
    latency_ms: int
    tokens_in: int
    tokens_out: int
    cost_usd: float


@lru_cache
def get_llm() -> OpenAI:
    s = get_settings()
    return OpenAI(base_url=s.llm_base_url, api_key=s.llm_api_key, timeout=60)


@retry(
    retry=retry_if_exception_type((APIConnectionError, APITimeoutError, RateLimitError)),
    wait=wait_exponential(min=1, max=10),
    stop=stop_after_attempt(3),
    reraise=True,
)
def chat(messages: list[dict], model: str | None = None, temperature: float = 0.2) -> LLMResult:
    s = get_settings()
    model = model or s.llm_model
    start = time.perf_counter()
    resp = get_llm().chat.completions.create(
        model=model, messages=messages, temperature=temperature
    )
    latency = int((time.perf_counter() - start) * 1000)
    usage = resp.usage
    t_in = usage.prompt_tokens if usage else 0
    t_out = usage.completion_tokens if usage else 0
    cost = (t_in * s.llm_price_in + t_out * s.llm_price_out) / 1_000_000
    return LLMResult(resp.choices[0].message.content or "", model, latency, t_in, t_out, cost)
