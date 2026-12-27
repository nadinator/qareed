"""Qareed's own model: the fine-tuned GGUF from `qareed train export`, run with llama.cpp like the other local models.

It writes poems from the short request it was trained on, not from instructions. So instead of being asked to
repair a verse, it writes the verse again several times, continuing from the verses before it, and the checker
keeps the best one. It can't do the blind re-vocalization test or the critique, which need a model that follows
instructions.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import httpx

from .. import config
from ..engine import LETTER_NAMES, Request
from ..train import fmt
from .base import ProviderError, parallel
from .llamacpp import LlamaCpp


class OwnModel(LlamaCpp):
    thinking = None
    instructions = False          # no blind test, critic or vowel step
    k = int(os.environ.get("QAREED_OWN_K", "8"))   # first halves tried per broken verse (QAREED_OWN_K)
    slots = 4                     # candidates are written four at a time

    def __init__(self, path: Path | None = None):
        path = path or fmt.latest_model()
        if not path:
            raise ProviderError("Qareed's own model isn't trained yet. Run .\\train.ps1 (Windows) or ./train.sh, "
                                "or set QAREED_OWN_MODEL to a .gguf file.")
        super().__init__(config.LocalModel(name="own", title=path.stem, repo="", quant="", download_gb=0,
                                           memory_gb=4, small=True))
        self.name = "own"
        self.model_path = path
        m = re.search(r"qwen[\d.]*-[\d.]+b", path.stem, re.I)
        self.label = f"Qareed's own model ({m[0].replace('qwen', 'Qwen').replace('b', 'B')} fine-tuned)" if m else f"Qareed's own model ({path.stem})"

    def describe(self) -> str:
        return self.label

    def complete(self, text: str, n_predict: int, temperature: float, stop: list[str]) -> str:
        self.prepare()
        try:
            r = httpx.post(f"http://127.0.0.1:{self.port}/completion", timeout=600, json={
                "prompt": text, "n_predict": n_predict, "temperature": temperature, "top_p": 0.95, "top_k": 50,
                "min_p": 0.05, "repeat_penalty": 1.0, "stop": stop, "cache_prompt": True})
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise ProviderError(f"The model server did not answer: {e}") from e
        return r.json().get("content", "")

    def request_prompt(self, q: Request, count: int, rawi: str | None = None) -> str:
        letter = rawi or q.rawi
        return fmt.prompt(q.meter or "taweel", count, q.form, LETTER_NAMES.get(letter) if letter else None, None, q.topic)

    def write_poem(self, q: Request, count: int, before: list[list[str]] | None = None, rawi: str | None = None) -> str:
        """The whole poem in one go, or the rest of it after `before`. A meter line comes first when the request
        named none, so the pipeline checks the poem against the meter the model was given."""
        before = before or []
        head = "".join(fmt.verse_line(v) + "\n" for v in before)
        text = self.complete(self.request_prompt(q, count + len(before), rawi) + head, 95 * count + 40, 0.8, fmt.STOP)
        return ("" if q.meter or before else "البحر: الطويل\n") + text

    def resample_verse(self, q: Request, verses: list[list[str]], i: int, k: int, rawi: str | None = None) -> list[str]:
        """New versions of verse i, written after the verses before it, half by half: k first halves, of which the
        checker keeps those that scan best, then k second halves after each. A half-verse that scans is far more
        likely than a whole verse that scans, so this finds good verses with far fewer tries."""
        from ..engine import hemistich_cost
        meter, form = q.meter or "taweel", q.form
        head = self.request_prompt(q, len(verses), rawi) + "".join(fmt.verse_line(v) + "\n" for v in verses[:i])
        firsts = parallel([lambda: self.complete(head, 70, 0.9, fmt.STOP + ["|", "\n"])] * k)
        firsts = sorted({f.strip() for f in firsts if f.strip()}, key=lambda h: hemistich_cost(h, meter, 0, form, i == 0))
        out = []
        for h1 in firsts[:2]:                                   # the two best openings
            seconds = parallel([lambda h1=h1: self.complete(f"{head}{h1} | ", 70, 0.9, fmt.STOP + ["\n", "|"])] * (k // 2 or 1))
            out += [f"{h1} | {s.strip()}" for s in seconds if s.strip()]
        return out
