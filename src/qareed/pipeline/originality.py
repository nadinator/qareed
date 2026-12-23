"""Corpus-overlap check: a Bloom filter of the 55,440 MetRec verses (hemistichs and word 4-grams).
It stores hashes only, so no corpus text ships with the program."""
from __future__ import annotations

import base64
import json
import re
from functools import lru_cache
from importlib import resources


def _norm(t: str) -> str:
    t = re.sub("[\u064b-\u0652\u0670\u0640]", "", t)
    t = re.sub("[أإآٱ]", "ا", t).replace("ة", "ه").replace("ى", "ي")
    t = re.sub("[ؤئ]", "ء", t)
    return re.sub(r"\s+", " ", re.sub("[^\u0621-\u064a\\s]", " ", t)).strip()


def _fnv(s: str, seed: int) -> int:
    h = seed
    for ch in s:
        h = ((h ^ ord(ch)) * 0x01000193) & 0xFFFFFFFF
    return h


@lru_cache(maxsize=1)
def _bloom():
    j = json.loads(resources.files("qareed.data").joinpath("corpus_bloom.json").read_text())
    return j["m"], j["k"], base64.b64decode(j["bits"]), j["verses"]


def corpus_size() -> int:
    return _bloom()[3]


def _has(s: str) -> bool:
    m, k, bits, _ = _bloom()
    a, b = _fnv(s, 0x811C9DC5), _fnv(s, 0x01234567) | 1
    return all(bits[j >> 3] >> (j & 7) & 1 for j in ((a + i * b) % m for i in range(k)))


def check(verse: list[str]) -> dict:
    """flagged: a hemistich is in the corpus verbatim, or half of its word 4-grams are."""
    exact, hit, tot = False, 0, 0
    for h in verse:
        n = _norm(h)
        if not n:
            continue
        exact |= _has("H" + n)
        w = n.split(" ")
        for i in range(len(w) - 3):
            tot += 1
            hit += _has("G" + " ".join(w[i:i + 4]))
    ratio = hit / tot if tot else 0.0
    return {"exact": exact, "ratio": ratio, "flagged": exact or (tot >= 2 and ratio >= 0.5)}
