"""A scripted model for tests and offline demos: it answers from canned verses."""
from __future__ import annotations

import json
from importlib import resources

from .base import Provider


class Mock(Provider):
    name = "mock"
    label = "Mock model (canned answers, for tests)"

    def __init__(self, script=None):
        self.script = script
        self.calls: list[str] = []

    def generate(self, prompt, system=None, temperature=0.7, max_tokens=1024, on_text=None, grammar=None, think=0):
        self.calls.append(prompt)
        if self.script:
            text = self.script(prompt)
        else:
            poem = json.loads(resources.files("qareed.data").joinpath("sample_poem.json").read_text(encoding="utf-8"))
            if "Vocalize" in prompt or "اشكل" in prompt.split("\n")[0]:
                text = "\n".join(f"{a} | {b}" for a, b in poem["verses"])
            elif "أصلح" in prompt:
                text = " | ".join(poem["verses"][0])
            else:
                text = f"العنوان: {poem['title']}\n" + "\n".join(f"{a} | {b}" for a, b in poem["verses"])
        if on_text:
            on_text(text)
        return text
