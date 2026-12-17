import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# USD per 1M tokens (input, output) - approximate, used for cost tracking only
PRICES = {"anthropic": (3.0, 15.0), "openai": (0.15, 0.60), "fake": (0.0, 0.0)}


@dataclass
class LLMResult:
    parsed: Any
    input_tokens: int
    output_tokens: int
    model: str
    provider: str

    @property
    def cost_usd(self) -> float:
        pi, po = PRICES.get(self.provider, (0, 0))
        return (self.input_tokens * pi + self.output_tokens * po) / 1_000_000


class LLM(Protocol):
    provider: str
    model: str

    def structured(self, schema: type[T], *, role: str, system: str, prompt: str, context: dict) -> LLMResult: ...


class FallbackLLM:
    """Try each provider in order, with retries; first success wins."""

    def __init__(self, chain: list[LLM], retries: int = 2):
        self.chain, self.retries = chain, retries
        self.provider, self.model = chain[0].provider, chain[0].model

    def structured(self, schema, *, role, system, prompt, context) -> LLMResult:
        last: Exception | None = None
        for llm in self.chain:
            for attempt in range(self.retries + 1):
                try:
                    return llm.structured(schema, role=role, system=system, prompt=prompt, context=context)
                except Exception as e:  # noqa: BLE001
                    last = e
                    log.warning("LLM %s failed (attempt %d): %s", llm.provider, attempt + 1, type(e).__name__)
                    if "per day" in str(e) or "(RPD)" in str(e):  # daily quota: retrying is pointless
                        break
                    if "RateLimit" in type(e).__name__:  # free tiers: wait for the window to reopen
                        time.sleep(min(6 * 2**attempt, 30))
                    else:
                        time.sleep(min(2**attempt * 0.2, 2))
        raise RuntimeError(f"all LLM providers failed: {last}")
