"""LLM interfaces, a scripted fake, and the configured OpenRouter client."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

import httpx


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
        model: str = "nvidia/nemotron-3.5-lightning:free",
        *,
        api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1/chat/completions",
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model = os.environ.get("LLM_MODEL", model)
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds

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
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        started = perf_counter()
        try:
            response = httpx.post(
                self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/aymane5554/RAAAG",
                    "X-Title": "RAAAG",
                },
                json=payload,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise LLMClientError("OpenRouter returned a non-text response")
            usage = data.get("usage", {})
            return LLMResult(
                text=content,
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
                latency_ms=round((perf_counter() - started) * 1000),
            )
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
            raise LLMClientError(f"OpenRouter request failed: {error}") from error
