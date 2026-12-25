"""Any OpenAI-compatible chat endpoint: llama.cpp's server, Ollama, LM Studio, OpenAI, OpenRouter."""
from __future__ import annotations

import json

import httpx

from .base import OnText, Provider, ProviderError, strip_think


def chat(base_url: str, model: str, prompt: str, system: str | None, temperature: float, max_tokens: int,
         on_text: OnText | None, api_key: str | None = None, extra: dict | None = None,
         timeout: float = 600) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": model, "messages": messages, "temperature": temperature, "top_p": 0.9,
            "max_tokens": max_tokens, "stream": True, **(extra or {})}
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    text = ""
    try:
        with httpx.Client(timeout=httpx.Timeout(30, read=timeout)) as c:
            with c.stream("POST", base_url.rstrip("/") + "/chat/completions", json=body, headers=headers) as r:
                if r.status_code != 200:
                    raise ProviderError(f"Model server answered HTTP {r.status_code}: {r.read().decode(errors='replace')[:300]}")
                for line in r.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        delta = json.loads(data)["choices"][0].get("delta", {})
                    except (ValueError, KeyError, IndexError):
                        continue
                    piece = delta.get("content") or ""
                    if piece:
                        text += piece
                        if on_text:
                            on_text(strip_think(text))
    except httpx.HTTPError as e:
        raise ProviderError(f"Could not reach the model server at {base_url}: {e}") from e
    return strip_think(text)


class OpenAICompatible(Provider):
    name = "openai"
    needs_key = True

    def __init__(self, base_url: str, model: str, api_key: str | None, label: str, name: str = "openai",
                 extra: dict | None = None):
        self.base_url, self.model, self.api_key, self.label, self.name = base_url, model, api_key, label, name
        self.extra = extra or {}

    def generate(self, prompt, system=None, temperature=0.7, max_tokens=1024, on_text=None, grammar=None):
        return chat(self.base_url, self.model, prompt, system, temperature, max_tokens, on_text, self.api_key,
                    extra=self.extra)
