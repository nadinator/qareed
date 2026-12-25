"""Claude through the Anthropic Messages API (needs ANTHROPIC_API_KEY)."""
from __future__ import annotations

import json

import httpx

from .base import Provider, ProviderError


class Claude(Provider):
    name = "claude"
    needs_key = True

    def __init__(self, api_key: str, model: str):
        self.api_key, self.model = api_key, model
        self.label = f"Claude ({model}, Anthropic API)"

    def generate(self, prompt, system=None, temperature=0.7, max_tokens=1024, on_text=None, grammar=None):
        body = {"model": self.model, "max_tokens": max_tokens, "temperature": min(temperature, 1.0), "stream": True,
                "messages": [{"role": "user", "content": prompt}]}
        if system:
            body["system"] = system
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        text = ""
        try:
            with httpx.Client(timeout=httpx.Timeout(30, read=300)) as c:
                with c.stream("POST", "https://api.anthropic.com/v1/messages", json=body, headers=headers) as r:
                    if r.status_code != 200:
                        raise ProviderError(f"Anthropic API answered HTTP {r.status_code}: {r.read().decode(errors='replace')[:300]}")
                    for line in r.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        try:
                            ev = json.loads(line[5:])
                        except ValueError:
                            continue
                        if ev.get("type") == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                            text += ev["delta"]["text"]
                            if on_text:
                                on_text(text)
        except httpx.HTTPError as e:
            raise ProviderError(f"Could not reach the Anthropic API: {e}") from e
        return text.strip()
