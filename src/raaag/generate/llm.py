"""LLM interfaces, a scripted fake, and the configured OpenRouter client."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

import httpx

RETRYABLE_STATUS_CODES = {429, 502, 503, 504}


@dataclass(frozen=True)
class LLMResult:
    """Text and basic usage data returned by an LLM provider."""

    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int


class LLMClient(Protocol):
    """Complete one chat prompt."""

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> LLMResult:
        """Return a provider response, raising on transport or API failures."""


class LLMClientError(RuntimeError):
    """Raised when an LLM provider request fails."""


class FakeLLMClient:
    """Return scripted responses without network access."""

    def __init__(self, responses: Sequence[str]) -> None:
        if not responses:
            raise ValueError("FakeLLMClient requires at least one scripted response")
        self.responses = list(responses)
        self.calls: list[tuple[str, str, int, float]] = []

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> LLMResult:
        """Return the next scripted response."""
        self.calls.append((system, user, max_tokens, temperature))
        if len(self.calls) > len(self.responses):
            raise LLMClientError("fake LLM response script exhausted")
        response = self.responses[len(self.calls) - 1]
        return LLMResult(response, 0, 0, 0)


class OpenRouterLLMClient:
    """Call the configured OpenRouter chat-completions endpoint."""

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1/chat/completions",
        timeout_seconds: float = 60.0,
        disable_reasoning: bool = True,
        max_retries: int = 4,
        retry_base_seconds: float = 2.0,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        self.model = model or os.environ.get("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free")
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.disable_reasoning = disable_reasoning
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> LLMResult:
        """Request JSON-formatted output and return provider usage data."""
        if not self.api_key:
            raise LLMClientError("OPENROUTER_API_KEY is required for generation")
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        if self.disable_reasoning:
            payload["reasoning"] = {"enabled": False}
        started = perf_counter()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/aymane5554/RAAAG",
            "X-Title": "RAAAG",
        }
        try:
            response: httpx.Response | None = None
            for attempt in range(self.max_retries + 1):
                response = httpx.post(
                    self.base_url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                if (
                    response.status_code not in RETRYABLE_STATUS_CODES
                    or attempt >= self.max_retries
                ):
                    break
                time.sleep(self._retry_delay(response, attempt))
            assert response is not None
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
            if not isinstance(content, str):
                finish_reason = choice.get("finish_reason")
                raise LLMClientError(
                    f"OpenRouter returned a non-text response "
                    f"(type={type(content).__name__}, finish_reason={finish_reason!r})"
                )
            usage = data.get("usage", {})
            return LLMResult(
                text=content,
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
                latency_ms=round((perf_counter() - started) * 1000),
            )
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
            raise LLMClientError(f"OpenRouter request failed: {error}") from error

    def _retry_delay(self, response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after is not None:
            try:
                return min(max(float(retry_after), 0.0), 60.0)
            except ValueError:
                pass
        return min(self.retry_base_seconds * float(2**attempt), 60.0)
