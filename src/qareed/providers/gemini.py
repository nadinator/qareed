"""Google's Gemini models through the Gemini API. A key from Google AI Studio works without a billing account.

The free tier is strict: about 20 requests a day and 5 a minute for each of the strong models. So this provider
sets `few_calls`, which makes the pipeline repair all broken verses of a round in one request, and it moves to the
next model in its list when one has no requests left today. The blind test and the critic use other models
(`aide`), whose allowance is separate, so they don't eat into the poems.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Callable

import httpx

from .base import Provider, ProviderError, strip_think

log = logging.getLogger("qareed")
TICK = 60                    # while Google is silent (thinking), a log line this often


def _mins(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds >= 90 else f"{seconds:.0f} s"

MAX_TOKENS = 16000           # Gemini thinks before it answers and the thinking counts; the poem is a few hundred
EFFORT = "medium"            # how long it thinks; "high" can run for many minutes without sending anything
WAIT = 240                   # seconds of silence before giving up on a model and trying the next
TITLES = {"gemini-4-hydrogen": "Gemini 4 Hydrogen", "gemini-3.8-flash": "Gemini 3.8 Flash", "gemini-3.7-flash": "Gemini 3.7 Flash",
          "gemini-3.6-flash": "Gemini 3.6 Flash", "gemini-3.5-flash": "Gemini 3.5 Flash"}
BUSY = {500, 502, 503, 504}
REST = 3600                  # seconds before a model that ran out is tried again
BUSY_REST = 900              # seconds before a model Google called overloaded is tried again


def title(model: str) -> str:
    return TITLES.get(model, model)


class _NextModel(Exception):
    """This model can't answer now; another one might."""


class Gemini(Provider):
    name = "gemini"
    needs_key = True
    thinking = "always"
    few_calls = True

    def __init__(self, api_key: str, base_url: str, models: list[str], aides: list[str] | None = None,
                 effort: str | None = None, transport: httpx.BaseTransport | None = None):
        self.api_key, self.base_url, self.models, self.effort = api_key, base_url.rstrip("/"), models, effort or EFFORT
        self.transport = transport                     # tests pass a mock transport
        self.model = models[0]                         # the one that answered last
        self.on_note: Callable[[str], None] | None = None
        self.calls = 0
        self.history: list[tuple[str, str, float]] = []     # (model, outcome, seconds) per request, for the poem summary
        self._resting: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()
        self.aide = Gemini(api_key, base_url, aides, None, effort, transport) if aides else self

    @property
    def label(self) -> str:
        return f"{title(self.model)} (Google Gemini API)"

    def generate(self, prompt, system=None, temperature=0.7, max_tokens=1024, on_text=None, grammar=None, think=0):
        body = {"messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}],
                "max_tokens": MAX_TOKENS, "stream": True}          # no temperature: Google advises the default for thinking models
        if self.effort:
            body["reasoning_effort"] = self.effort
        why = []
        for model in self.models:
            until, cause = self._resting.get(model, (0, ""))
            if until > time.time():
                log.info("gemini › %s%s · skipped: %s, tried again in %s", model, f" · {self.step}" if self.step else "",
                         cause, _mins(until - time.time()))
                why.append(f"{title(model)}: skipped for now ({cause})")
                continue
            try:
                text = self._ask(model, body, on_text)
                self.model = model
                return text
            except _NextModel as e:
                why.append(f"{title(model)}: {e}")
                later = [m for m in self.models[self.models.index(model) + 1:] if self._resting.get(m, (0, ""))[0] <= time.time()]
                if later and self.on_note:
                    self.on_note(f"{title(model)}: {e}. Trying {title(later[0])}.")
        log.warning("gemini › no model could answer (%s)", "; ".join(why))
        raise ProviderError("No Gemini model could answer. " + "; ".join(why)
                            + ". Free requests come back at midnight Pacific time (10 or 11 in the morning in Doha).")

    def _ask(self, model: str, body: dict, on_text) -> str:
        chars = sum(len(m["content"]) for m in body["messages"])
        tag = f"gemini › {model}" + (f" · {self.step}" if self.step else "")
        for attempt in range(4):
            with self._lock:
                self.calls += 1
            log.info("%s · request: %s-character prompt, effort %s, up to %s tokens%s", tag, f"{chars:,}",
                     body.get("reasoning_effort", "default"), f"{body['max_tokens']:,}", f", try {attempt + 1}" if attempt else "")
            t0 = time.time()
            silent = _Watch(tag, t0)                       # logs every minute until the first text arrives
            try:
                with httpx.Client(timeout=httpx.Timeout(30, read=WAIT), transport=self.transport) as c:
                    with c.stream("POST", self.base_url + "/chat/completions", json={"model": model, **body},
                                  headers={"Authorization": f"Bearer {self.api_key}"}) as r:
                        if r.status_code == 200:
                            return self._read(r, on_text, tag, t0, silent, model)
                        status, raw = r.status_code, r.read().decode(errors="replace")
            except httpx.ReadTimeout:                      # connected, but silent: thinking too long, or stuck
                self._done(model, "silent", t0)
                log.warning("%s · nothing received for %s (read timeout) → next model", tag, _mins(WAIT))
                raise _NextModel(f"no answer within {WAIT // 60} minutes") from None
            except httpx.HTTPError as e:
                self._done(model, "no connection", t0)
                log.warning("%s · could not connect after %.1f s (%s)", tag, time.time() - t0, type(e).__name__)
                raise ProviderError(f"Could not reach the Gemini API from this machine ({type(e).__name__}). "
                                    "Check its internet connection.") from None
            finally:
                silent.stop()
            took = time.time() - t0
            detail = self._detail(raw)
            said = f"{tag} · HTTP {status} after {took:.1f} s: {detail[:160]}"
            if status == 429:
                if "PerDay" in raw or re.search(r"limit:\s*0\b", raw):
                    self._rest(model, REST, "no free requests left today")
                    self._done(model, "daily limit", t0)
                    log.warning("%s → daily limit reached, skipped for %s", said, _mins(REST))
                    raise _NextModel("no free requests left today")
                if attempt < 3:
                    wait = self._delay(raw)
                    self._done(model, "per-minute limit", t0)
                    log.info("%s → per-minute limit, waiting %.0f s, then try %d of 4", said, wait, attempt + 2)
                    if self.on_note and wait >= 5:
                        self.on_note(f"Google allows only a few requests a minute on the free tier. Waiting {wait:.0f} seconds.")
                    time.sleep(wait)
                    continue
                self._done(model, "per-minute limit", t0)
                log.warning("%s → still limited after 4 tries, next model", said)
                raise _NextModel("too many requests a minute")
            if status in BUSY:                  # overloaded at Google: can take minutes to say so, so don't wait again
                self._rest(model, BUSY_REST, "busy at Google")
                self._done(model, "busy", t0)
                log.warning("%s → busy, skipped for %s", said, _mins(BUSY_REST))
                raise _NextModel("busy at Google right now")
            if status == 404:
                self._done(model, "not found", t0)
                log.warning("%s → this key can't use the model, next model", said)
                raise _NextModel("not available to this key")
            self._done(model, f"HTTP {status}", t0)
            log.warning("%s", said)
            if "API key not valid" in raw or "API_KEY_INVALID" in raw or "invalid Authorization" in raw or status == 401:
                raise ProviderError("Google rejected the API key. Check that it was copied in full from Google AI Studio.")
            raise ProviderError(f"Gemini API answered HTTP {status}: {detail}")
        raise _NextModel("no answer")

    def _rest(self, model: str, seconds: float, cause: str) -> None:
        self._resting[model] = (time.time() + seconds, cause)

    def _done(self, model: str, outcome: str, t0: float) -> None:
        with self._lock:
            self.history.append((model, outcome, round(time.time() - t0, 1)))

    def _read(self, r: httpx.Response, on_text, tag: str, t0: float, silent: "_Watch", model: str) -> str:
        text, reason, usage, first = "", None, None, None
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
                choice = (chunk.get("choices") or [{}])[0]
            except (ValueError, AttributeError, IndexError):
                continue
            usage = chunk.get("usage") or usage
            reason = choice.get("finish_reason") or reason
            piece = (choice.get("delta") or {}).get("content") or ""
            if piece:
                if first is None:
                    first = time.time() - t0
                    silent.stop()
                    log.info("%s · first text after %.1f s", tag, first)
                text += piece
                if on_text:
                    on_text(strip_think(text))
        took = time.time() - t0
        text = strip_think(text)
        if not text:
            self._done(model, "empty", t0)
            log.warning("%s · finished after %.1f s with no text (finish: %s) → next model", tag, took, reason)
            raise _NextModel("it used all its room for thinking" if reason == "length" else "it sent an empty answer")
        self._done(model, "ok", t0)
        log.info("%s · done in %.1f s: %s characters, finish %s%s", tag, took, f"{len(text):,}", reason, _usage(usage))
        log.debug("%s · answer: %s", tag, text[:600].replace("\n", " / "))
        return text

    def summary(self, since: int = 0) -> str:
        """The requests since history[since], e.g. "gemini-3.8-flash: 2 ok; gemini-4-hydrogen: 1 busy"."""
        from collections import Counter, defaultdict
        by: dict[str, Counter] = defaultdict(Counter)
        for model, outcome, _ in self.history[since:]:
            by[model][outcome] += 1
        return "; ".join(f"{m}: " + ", ".join(f"{n} {o}" for o, n in c.items()) for m, c in by.items())


    @staticmethod
    def _delay(raw: str) -> float:
        m = re.search(r'"retryDelay":\s*"([\d.]+)s"', raw) or re.search(r"retry in ([\d.]+)s", raw)
        return min(float(m[1]) + 1, 65) if m else 20

    def _detail(self, raw: str) -> str:
        try:
            d = json.loads(raw)
            d = d[0] if isinstance(d, list) and d else d
            raw = d["error"]["message"]
        except (ValueError, KeyError, TypeError, IndexError):
            pass
        return str(raw).replace(self.api_key, "[key]")[:300]


def _usage(u: dict | None) -> str:
    if not u:
        return ""
    think = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return (f", tokens: {u.get('prompt_tokens', 0):,} in, {u.get('completion_tokens', 0):,} out"
            + (f" ({think:,} of them thinking)" if think else ""))


class _Watch:
    """Logs once a minute while a request waits for its first text, so a long silence shows in the log."""

    def __init__(self, tag: str, t0: float):
        self.tag, self.t0, self.done = tag, t0, threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self.done.wait(TICK):
            log.info("%s · still waiting, %s so far (Google sends nothing while the model thinks)",
                     self.tag, _mins(time.time() - self.t0))

    def stop(self) -> None:
        self.done.set()
