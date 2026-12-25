"""One interface for every model: local llama.cpp, Ollama, OpenAI-compatible APIs, Claude, mock."""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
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

    def describe(self) -> str:
        return self.label

    def prepare(self, progress: Progress | None = None) -> None:
        """Download or start whatever the provider needs. Safe to call more than once."""

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None, temperature: float = 0.7,
                 max_tokens: int = 1024, on_text: OnText | None = None, grammar: str | None = None) -> str:
        """grammar: a GBNF grammar the answer must follow. Providers that can't enforce one ignore it."""
        ...

    def samples(self, prompt: str, n: int, system: str | None = None, temperature: float = 0.9,
                max_tokens: int = 300, grammar: str | None = None) -> list[str]:
        return [self.generate(prompt, system, temperature, max_tokens, grammar=grammar) for _ in range(n)]

    def close(self) -> None:
        pass
