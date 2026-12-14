from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable


# Official paid-tier pricing per 1M tokens (USD) for gemini-3.5-flash-lite (ai.google.dev); overridable via env
INPUT_COST_PER_1M = float(os.environ.get("GEMINI_INPUT_COST_PER_1M", "0.30"))
OUTPUT_COST_PER_1M = float(os.environ.get("GEMINI_OUTPUT_COST_PER_1M", "2.50"))


@dataclass
class UsageStats:
    model_name: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def add(self, inp: int, out: int, tot: int) -> None:
        self.calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.total_tokens += tot

    @property
    def estimated_cost_usd(self) -> float:
        return (
            self.input_tokens / 1_000_000 * INPUT_COST_PER_1M
            + self.output_tokens / 1_000_000 * OUTPUT_COST_PER_1M
        )


class RateLimitedCaller:
    """Enforces RPM limit (default 5 RPM = 12.5s interval) and tracks token usage."""

    def __init__(self, rpm: float = 4.8) -> None:
        self.min_interval = 60.0 / rpm
        self._last_call = 0.0
        self.by_model: dict[str, UsageStats] = {}

    def call_with_retry(self, model_name: str, fn: Callable[[], Any], max_retries: int = 5) -> Any:
        for attempt in range(max_retries):
            elapsed = time.monotonic() - self._last_call
            if self._last_call > 0 and elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_call = time.monotonic()
            try:
                resp = fn()
                um = getattr(resp, "usage_metadata", None)
                if um is not None:
                    inp = getattr(um, "prompt_token_count", 0) or 0
                    out = getattr(um, "candidates_token_count", 0) or 0
                    tot = getattr(um, "total_token_count", inp + out) or (inp + out)
                    if model_name not in self.by_model:
                        self.by_model[model_name] = UsageStats(model_name=model_name)
                    self.by_model[model_name].add(inp, out, tot)
                return resp
            except Exception as exc:
                msg = str(exc).lower()
                if attempt < max_retries - 1 and any(k in msg for k in ("429", "503", "500", "unavailable", "rate", "quota", "resource", "internal")):
                    time.sleep(15.0 * (attempt + 1))
                    continue
                raise
