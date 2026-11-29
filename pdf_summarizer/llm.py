"""A small wrapper around any OpenAI-compatible chat API.

The same code talks to OpenAI's cloud models *or* to a free local model served
by Ollama, because Ollama exposes an OpenAI-compatible endpoint. Only the
base URL, API key and model name change.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULTS = {
    "openai": {"model": "gpt-6-luna", "base_url": None},
    "ollama": {"model": "llama3.2", "base_url": "http://localhost:11434/v1"},
}


class LLM(Protocol):
    """Anything with a `complete` method can be used, which makes testing easy."""

    def complete(self, system: str, user: str, *, json_mode: bool = False, max_tokens: int = 800) -> str: ...


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.2

    @classmethod
    def from_env(cls, **overrides: Any) -> LLMConfig:
        values = {
            "provider": os.getenv("LLM_PROVIDER", "openai").lower(),
            "model": os.getenv("LLM_MODEL"),
            "api_key": os.getenv("OPENAI_API_KEY"),
            "base_url": os.getenv("LLM_BASE_URL"),
        }
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)


class ChatLLM:
    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig.from_env()
        provider = self.config.provider
        if provider not in DEFAULTS:
            raise ValueError(f"Unknown LLM provider '{provider}'. Use 'openai' or 'ollama'.")

        self.model = self.config.model or DEFAULTS[provider]["model"]
        base_url = self.config.base_url or DEFAULTS[provider]["base_url"]
        api_key = self.config.api_key
        if provider == "ollama":
            api_key = api_key or "ollama"  # Ollama ignores the key, but the SDK requires one
        elif not api_key:
            raise ValueError("OPENAI_API_KEY is not set. Add it to .env, or use LLM_PROVIDER=ollama for free.")

        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def complete(self, system: str, user: str, *, json_mode: bool = False, max_tokens: int = 800) -> str:
        kwargs: dict[str, Any] = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        # Newer OpenAI models want `max_completion_tokens`; Ollama's compatible API uses `max_tokens`.
        token_param = "max_tokens" if self.config.provider == "ollama" else "max_completion_tokens"
        kwargs[token_param] = max_tokens
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.config.temperature,
            **kwargs,
        )
        return (response.choices[0].message.content or "").strip()


def parse_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from a model reply, tolerating ```json fences or extra prose."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"Model did not return JSON: {text[:200]}") from None
        return json.loads(match.group(0))
