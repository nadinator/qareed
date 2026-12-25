"""Claude through the Anthropic Messages API (needs ANTHROPIC_API_KEY).

Claude 5.5 models think before answering (adaptive thinking is on by default) and reject sampling settings
such as temperature, so none are sent. Thinking tokens are billed as output and count against max_tokens,
which is therefore set well above the length of a poem. QAREED_CLAUDE_EFFORT (low, medium, high) trades
thinking depth for cost; unset, each model uses its own default.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from .base import Provider, ProviderError

API = "https://api.anthropic.com/v1/messages"
MAX_TOKENS = 16000          # thinking plus the answer; a poem itself is a few hundred tokens
RETRY = {429, 500, 502, 503, 529}


class Claude(Provider):
    name = "claude"
    needs_key = True

    def __init__(self, api_key: str, model: str, title: str | None = None, name: str = "claude",
                 price: tuple[float, float] | None = None, transport: httpx.BaseTransport | None = None):
        self.api_key, self.model, self.name = api_key, model, name
        self.label = f"{title or model} (Anthropic API)"
        self.price = price                  # dollars per million input and output tokens, when known
        self.transport = transport          # tests pass a mock transport
        self.effort = os.environ.get("QAREED_CLAUDE_EFFORT", "").strip().lower() or None
        self.usage = {"input": 0, "output": 0, "calls": 0}
        self._lock = threading.Lock()

    def cost(self, usage: dict | None = None) -> float | None:
        u = usage or self.usage
        if not self.price:
            return None
        return (u["input"] * self.price[0] + u["output"] * self.price[1]) / 1e6

    def generate(self, prompt, system=None, temperature=0.7, max_tokens=1024, on_text=None, grammar=None):
        body = {"model": self.model, "max_tokens": MAX_TOKENS, "stream": True,
                "messages": [{"role": "user", "content": prompt}]}
        if system:
            body["system"] = system
        if self.effort:
            body["output_config"] = {"effort": self.effort}
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        for attempt in range(3):
            try:
                return self._call(body, headers, on_text)
            except _Retry as e:
                if attempt == 2:
                    raise ProviderError(str(e)) from None
                time.sleep(3 * (attempt + 1))
        raise ProviderError("the Anthropic API did not answer")

    def _call(self, body: dict, headers: dict, on_text) -> str:
        text, used_in, used_out = "", 0, 0
        try:
            with httpx.Client(timeout=httpx.Timeout(30, read=300), transport=self.transport) as c:
                with c.stream("POST", API, json=body, headers=headers) as r:
                    if r.status_code != 200:
                        detail = r.read().decode(errors="replace")
                        try:
                            detail = json.loads(detail)["error"]["message"]
                        except (ValueError, KeyError, TypeError):
                            pass
                        if r.status_code == 401:
                            raise ProviderError("Anthropic rejected the API key. Check that it was copied in full and is still active.")
                        msg = f"Anthropic API answered HTTP {r.status_code}: {str(detail)[:300]}"
                        if r.status_code in RETRY:
                            raise _Retry(msg)
                        raise ProviderError(msg)
                    for line in r.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        try:
                            ev = json.loads(line[5:])
                        except ValueError:
                            continue
                        kind = ev.get("type")
                        if kind == "message_start":
                            u = ev.get("message", {}).get("usage", {})
                            used_in = (u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
                                       + u.get("cache_read_input_tokens", 0))
                        elif kind == "message_delta":
                            used_out = ev.get("usage", {}).get("output_tokens", used_out)
                        elif kind == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                            text += ev["delta"]["text"]
                            if on_text:
                                on_text(text)
                        elif kind == "error":
                            err = ev.get("error", {})
                            msg = f"Anthropic API error: {err.get('message') or err.get('type') or ev}"
                            if err.get("type") in ("overloaded_error", "api_error", "rate_limit_error"):
                                raise _Retry(msg)
                            raise ProviderError(msg)
        except httpx.HTTPError as e:
            raise ProviderError(f"Could not reach the Anthropic API: {e}") from e
        finally:
            with self._lock:
                self.usage["input"] += used_in
                self.usage["output"] += used_out
                self.usage["calls"] += 1
        return text.strip()

    def samples(self, prompt, n, system=None, temperature=0.9, max_tokens=300, grammar=None):
        """The n candidates are asked for at the same time: each takes as long as one."""
        if n <= 1:
            return [self.generate(prompt, system, temperature, max_tokens)]
        with ThreadPoolExecutor(max_workers=n) as pool:
            jobs = [pool.submit(self.generate, prompt, system, temperature, max_tokens) for _ in range(n)]
            out = []
            for j in jobs:
                try:
                    out.append(j.result())
                except ProviderError:
                    if not out and j is jobs[-1]:
                        raise
            return out


class _Retry(Exception):
    pass
