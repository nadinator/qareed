"""Fanar, the Arabic AI platform built by the Qatar Computing Research Institute (QCRI). Needs a Fanar API key.

Two of its models share the work. Fanar-Diwan, trained on classical poetry, writes the verses. It takes a request
in plain Arabic and returns a poem, and nothing else, so Fanar-C-2-27B, the general chat model, does the rest:
vowel marks when Diwan's poem comes without them, rewriting verses that break the meter, the blind test and the critic.
"""
from __future__ import annotations

import threading
import time

import httpx

from .base import Provider, ProviderError, parallel, strip_think

ACCESS = "https://api.fanar.qa/request"
RETRY = {429, 500, 502, 503, 504}


class NoPoetryModel(ProviderError):
    """The key works but can't use Fanar-Diwan."""


class Fanar(Provider):
    name = "fanar"
    needs_key = True
    thinking = "optional"

    def __init__(self, api_key: str, base_url: str, poet: str, model: str,
                 transport: httpx.BaseTransport | None = None):
        self.api_key, self.base_url, self.poet, self.model = api_key, base_url.rstrip("/"), poet, model
        self.label = f"{poet} with {model} (Fanar API, QCRI)"
        self.transport = transport                    # tests pass a mock transport
        self.calls = 0
        self._lock = threading.Lock()

    def _post(self, path: str, body: dict) -> dict:
        for attempt in range(3):
            with self._lock:
                self.calls += 1
            try:
                with httpx.Client(timeout=httpx.Timeout(30, read=300), transport=self.transport) as c:
                    r = c.post(self.base_url + path, json=body, headers={"Authorization": f"Bearer {self.api_key}"})
            except httpx.HTTPError as e:
                raise ProviderError(f"Could not reach the Fanar API: {type(e).__name__}") from None
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError:
                    raise ProviderError("The Fanar API sent an answer that isn't JSON.") from None
            if r.status_code in RETRY and attempt < 2:
                time.sleep(self._wait(r, attempt))
                continue
            break
        if r.status_code == 401:
            raise ProviderError("Fanar rejected the API key. Check that it was copied in full; "
                                "keys stop working after 90 days without use.")
        detail = self._detail(r)
        if path.startswith("/poems") and r.status_code in (403, 404):
            raise NoPoetryModel(f"this Fanar key can't use {self.poet}: {detail}")
        if r.status_code == 429:
            raise ProviderError("The Fanar API's request limit was reached. Wait a minute and try again.")
        raise ProviderError(f"Fanar API answered HTTP {r.status_code}: {detail}")

    @staticmethod
    def _wait(r: httpx.Response, attempt: int) -> float:
        try:
            return min(max(float(r.headers.get("x-ratelimit-reset", "")), 1), 30)
        except ValueError:
            return 4 * (attempt + 1)

    def _detail(self, r: httpx.Response) -> str:
        try:
            e = r.json()
            e = e.get("error", e) if isinstance(e, dict) else e
            text = (e.get("message") or e.get("detail") or e) if isinstance(e, dict) else e
        except ValueError:
            text = r.text
        return str(text).replace(self.api_key, "[key]")[:300]

    def draft_poem(self, request: str) -> str:
        """A poem from Fanar-Diwan, as text. How it lays out the verses is up to the caller to read."""
        d = self._post("/poems/generations", {"model": self.poet, "prompt": request})
        poem = d.get("poem") if isinstance(d, dict) else None
        if isinstance(poem, list):
            poem = "\n".join(str(p) for p in poem)
        if not poem or not str(poem).strip():
            raise ProviderError(f"{self.poet} returned no poem.")
        return str(poem)

    def generate(self, prompt, system=None, temperature=0.7, max_tokens=1024, on_text=None, grammar=None, think=0):
        body = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens + think,
                "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]}
        if think:
            body["enable_thinking"] = True
        d = self._post("/chat/completions", body)
        try:
            text = strip_think(d["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError):
            raise ProviderError("The Fanar API sent an answer in an unexpected shape.") from None
        if on_text:
            on_text(text)
        return text

    def samples(self, prompt, n, system=None, temperature=0.9, max_tokens=300, grammar=None, think=0):
        return parallel([lambda: self.generate(prompt, system, temperature, max_tokens, think=think)] * n)
