"""One interface for every model: local llama.cpp, Ollama, OpenAI-compatible APIs, Claude, mock."""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

Progress = Callable[[str, int, int | None], None]          # (what, done, total)
OnText = Callable[[str], None]                              # receives the whole answer so far

THINK = re.compile(r"<think>[\s\S]*?</think>|<think>[\s\S]*$")


def strip_think(text: str) -> str:
    return THINK.sub("", text or "").strip()


class ProviderError(RuntimeError):
    """A provider could not start or answer; the message says what to do."""


class Provider(ABC):
    name = "base"
    label = "base"
    needs_key = False
    thinking = None                     # None: can't think first; "optional": generate(think=N); "always": it always does
    on_token: Callable[[str], None] | None = None      # called with "think" or "text" for each piece that arrives
    step = ""                           # the part of the poem being worked on, for logs ("draft", "repair round 1"...)

    def describe(self) -> str:
        return self.label

    def prepare(self, progress: Progress | None = None) -> None:
        """Download or start whatever the provider needs. Safe to call more than once."""

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None, temperature: float = 0.7,
                 max_tokens: int = 1024, on_text: OnText | None = None, grammar: str | None = None, think: int = 0) -> str:
        """grammar: a GBNF grammar the answer must follow. Providers that can't enforce one ignore it.
        think: tokens the model may think before answering, for providers whose thinking is "optional"."""
        ...

    def samples(self, prompt: str, n: int, system: str | None = None, temperature: float = 0.9,
                max_tokens: int = 300, grammar: str | None = None, think: int = 0) -> list[str]:
        extra = {"think": think} if think else {}
        return [self.generate(prompt, system, temperature, max_tokens, grammar=grammar, **extra) for _ in range(n)]

    def close(self) -> None:
        pass


def parallel(calls: list[Callable[[], str]]) -> list[str]:
    """Run API calls at the same time. One that fails is dropped, unless all of them do."""
    with ThreadPoolExecutor(max_workers=len(calls)) as pool:
        out, failed = [], None
        for job in [pool.submit(c) for c in calls]:
            try:
                out.append(job.result())
            except ProviderError as e:
                failed = e
    if not out and failed:
        raise failed
    return out
