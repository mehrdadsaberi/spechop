"""One async chat client for any OpenAI-compatible endpoint (OpenAI API, vLLM, ...)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from openai import AsyncOpenAI


@dataclass
class LLMConfig:
    """Which model to call and how. The same settings are used in sequential and SpecHop runs."""
    model: str
    base_url: Optional[str] = None        # None -> $OPENAI_BASE_URL or the OpenAI API; e.g. "http://localhost:8000/v1" for vLLM
    api_key: Optional[str] = None         # None -> $OPENAI_API_KEY (or "EMPTY" for local servers)
    reasoning_effort: Optional[str] = None  # for reasoning models ("none"/"low"/...); other than "none", omits temperature
    temperature: float = 0.0
    seed: int = 0
    timeout_s: float = 120.0
    max_retries: int = 3


class LLM:
    """Async chat client for one model on an OpenAI-compatible endpoint."""

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        api_key = cfg.api_key or os.getenv("OPENAI_API_KEY") or ("EMPTY" if cfg.base_url else None)
        if api_key is None:
            raise RuntimeError(f"No API key for model {cfg.model!r}: set OPENAI_API_KEY or pass api_key.")
        self.client = AsyncOpenAI(
            api_key=api_key, base_url=cfg.base_url,
            timeout=cfg.timeout_s, max_retries=cfg.max_retries,
        )

    async def chat(self, messages: list[dict], max_tokens: int) -> str:
        """Send one chat request and return the reply text (stripped)."""
        # max_completion_tokens (not max_tokens): newer OpenAI models reject max_tokens; vLLM accepts both
        kwargs = {"model": self.cfg.model, "messages": messages, "max_completion_tokens": max_tokens}
        effort = self.cfg.reasoning_effort
        if effort is not None:
            kwargs["reasoning_effort"] = effort
        if effort in (None, "none"):
            # Greedy decoding + fixed seed. Hosted APIs are still not bit-exact at temperature 0
            # (batching / GPU numerics), so repeated runs can occasionally differ.
            kwargs["temperature"] = self.cfg.temperature
            kwargs["seed"] = self.cfg.seed
        else:
            kwargs["max_completion_tokens"] += 2048  # hidden reasoning tokens count against the budget
        resp = await self.client.chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or "").strip()

    async def close(self) -> None:
        """Close the HTTP connections."""
        await self.client.close()
