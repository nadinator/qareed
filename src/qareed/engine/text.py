"""Unicode cleanup and letter parsing for vocalized Arabic."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

FATHA, DAMMA, KASRA = "\u064e", "\u064f", "\u0650"
SUKUN, SHADDA = "\u0652", "\u0651"
FATHATAN, DAMMATAN, KASRATAN = "\u064b", "\u064c", "\u064d"
DAGGER, MADDAH = "\u0670", "\u0653"
VOWELS = {FATHA, DAMMA, KASRA}
TANWEEN = {FATHATAN: FATHA, DAMMATAN: DAMMA, KASRATAN: KASRA}
MARKS_RE = re.compile("[\u064b-\u0655\u0670]")
PRESENTATION_FORMS = re.compile("[\ufb50-\ufdff\ufe70-\ufeff]+")


def normalize(text: str) -> str:
    """Return letters, diacritics and single spaces only.

    NFC first: it composes letter + hamza/madda pairs (و+ٔ -> ؤ, ي+ٔ -> ئ, ا+ٓ -> آ ...).
    NFC also puts stacked marks in canonical order (fatha before shadda); the parser below
    does not depend on mark order. Presentation forms from PDFs (ﻻ, ﷲ) are folded with NFKC,
    applied only to those code points so nothing else is changed.
    """
    t = unicodedata.normalize("NFC", str(text or ""))
    t = PRESENTATION_FORMS.sub(lambda m: unicodedata.normalize("NFKC", m.group()), t)
    t = re.sub("[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u0640]", "", t)   # invisibles, tatweel
    t = re.sub("[\u06d6-\u06ed\u0656-\u065f]", "", t)                             # Quranic and extra marks
    t = t.replace("\u06cc", "ي").replace("\u06a9", "ك").replace("\u06c1", "ه")
    t = re.sub("[^\u0621-\u063a\u0641-\u0655\u0670\u0671\\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def strip_marks(text: str) -> str:
    return MARKS_RE.sub("", normalize(text))


@dataclass
class Letter:
    c: str
    v: str | None = None    # short vowel
    sk: bool = False        # sukun
    sh: bool = False        # shadda
    tn: str | None = None   # tanween
    dg: bool = False        # dagger alif (hidden long a)
    i: int = -1             # position among the word's written letters (-1: added by a spelling rule)

    def marked(self) -> bool:
        return bool(self.v or self.sk or self.sh or self.tn or self.dg)


def is_letter(ch: str) -> bool:
    return "\u0621" <= ch <= "\u063a" or "\u0641" <= ch <= "\u064a" or ch == "\u0671"


def parse_word(word: str) -> list[Letter]:
    """Attach each diacritic to the letter before it (order of stacked marks does not matter)."""
    out: list[Letter] = []
    for ch in word:
        if is_letter(ch):
            out.append(Letter(ch))
        elif out:
            x = out[-1]
            if ch in VOWELS:
                x.v = ch
            elif ch == SUKUN:
                x.sk = True
            elif ch == SHADDA:
                x.sh = True
            elif ch in TANWEEN:
                x.tn = ch
            elif ch == DAGGER:
                x.dg = True
            elif ch == MADDAH and x.c == "ا":
                x.c = "آ"
    # A vowel or shadda typed after the alif of lam-alif (لاَ) belongs to the letter before it.
    for i in range(1, len(out)):
        a, p = out[i], out[i - 1]
        if a.c != "ا":
            continue
        if a.v:
            if not p.v and not p.tn:
                p.v = a.v
            a.v = None
        if a.sh:
            p.sh = True
            a.sh = False
        a.sk = False
    for k, x in enumerate(out):
        x.i = k
    return out


def letter_spans(word: str) -> list[tuple[int, int]]:
    """(start, end) of each written letter in the word, its marks included; matches parse_word's letters."""
    starts = [k for k, ch in enumerate(word) if is_letter(ch)]
    return [(s, starts[n + 1] if n + 1 < len(starts) else len(word)) for n, s in enumerate(starts)]
