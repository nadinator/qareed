"""Arudi writing: turn a vocalized hemistich into units (1 = mutaharrik, 0 = sakin)."""
from __future__ import annotations

import re
from copy import copy
from dataclasses import dataclass

from .text import (DAMMA, FATHA, FATHATAN, KASRA, TANWEEN, Letter, letter_spans, normalize, parse_word)

SUN = set("تثدذرزسشصضطظلن")
LONG_FOR = {DAMMA: "و", KASRA: "ي", FATHA: "ا"}


@dataclass
class Unit:
    ch: str                    # the letter as pronounced
    v: int                     # 1 mutaharrik, 0 sakin
    vowel: str | None = None
    kind: str = "c"            # c | madd | lin | tanween | gem | hamza | ishba | sila
    opt: bool = False          # may be dropped at no cost (optional lengthening)
    w: int = 0                 # word index
    guessed: bool = False      # the letter carried no mark; v is a guess
    src: int = -1              # the written letter it comes from (position in its word); -1 for added sounds


def _skel(L: list[Letter]) -> str:
    return "".join(x.c for x in L)


def _insert_alif_after(L: list[Letter], idx: int) -> None:
    if idx < 0 or idx >= len(L):
        return
    if L[idx].dg or (idx + 1 < len(L) and L[idx + 1].c == "ا"):
        return
    if not L[idx].v and not L[idx].sh:
        L[idx].v = FATHA
    L.insert(idx + 1, Letter("ا"))


def lexicon(L: list[Letter]) -> list[Letter]:
    """Spellings that hide a long vowel or carry a silent letter."""
    s = _skel(L)
    if m := re.fullmatch(r"(و|ف)?(هذا|هذه|هذان|هذين|هؤلاء|هكذا)", s):
        _insert_alif_after(L, 1 if m[1] else 0)
    elif m := re.fullmatch(r"(و|ف|ك)?(ذلك|ذلكم|ذلكما)", s):
        _insert_alif_after(L, 1 if m[1] else 0)
    elif m := re.fullmatch(r"(و|ف)?(لكن|لكنه|لكنها|لكنهم|لكني|لكنني|لكننا|لكنك|لكنكم|لكنما)", s):
        i = 1 if m[1] else 0
        if not L[i].v or L[i].v == FATHA:
            _insert_alif_after(L, i)
    elif re.fullmatch(r"(و|ف|ب|ت)?(ا)?لله(م)?", s) or re.fullmatch(r"(و|ف)?لله", s):
        i = s.rfind("لله") + 1                      # the second lam
        L[i].sh = True
        L[i].v = L[i].v or FATHA
        _insert_alif_after(L, i)
    elif re.fullmatch(r"(و|ف|ب|ل|ك)?(ال)?إله(ي|ك|كم|نا|ه|ها|هم|ان)?", s):
        _insert_alif_after(L, s.find("إله") + 1)
    elif re.fullmatch(r"(و|ف|ب|ل)?(ال)?رحمن", s):
        _insert_alif_after(L, s.rfind("م"))
    elif re.fullmatch(r"(و|ف)?أولئك(م)?", s):
        i = s.find("أولئك")
        del L[i + 1]
        _insert_alif_after(L, i + 1)
    elif re.fullmatch(r"(و|ف)?(أولو|أولي|أولات)", s):
        i = s.find("أول")
        if not L[i].v or L[i].v == DAMMA:
            del L[i + 1]
    elif re.fullmatch(r"(و|ف|ب|ل)?عمرو", s) and not L[-1].v:
        w = L.pop()
        if w.tn and not L[-1].tn:
            L[-1].tn = w.tn
    elif re.fullmatch(r"(و|ف|ب|ل)?(مائة|مائتا|مائتين|مائتان)", s):
        del L[s.find("مائ") + 1]
    elif re.fullmatch(r"(و|ف)?(الذي|التي|الذين)", s):
        i = s.find("ال") + 1
        L[i].sh = True
        L[i].v = L[i].v or FATHA
    return L


def _proclitic(x: Letter) -> bool:
    return x.c in "وفبكل" and x.v in (None, FATHA, KASRA) and not (x.sk or x.sh or x.tn)


def _strict_proclitic(y: Letter) -> bool:
    return ((y.c in "وفك" and y.v in (None, FATHA)) or (y.c == "ب" and y.v in (None, KASRA))
            or (y.c == "ل" and y.v != DAMMA))


def _sakinish(x: Letter) -> bool:
    return not x.v and not x.tn and not x.dg and (x.sk or not x.sh)


def hemistich_units(text: str, darb: bool = False) -> tuple[list[Unit], float]:
    """Return (units, diacritization coverage) for one hemistich.

    darb=True for the second hemistich: its final lengthening (ishba') is required, not optional.
    """
    words = [w for w in normalize(text).split(" ") if w]
    units: list[Unit] = []
    consonants = marked_count = 0
    for wi, w in enumerate(words):
        L = lexicon(parse_word(w))
        n = len(L)
        if not n:
            continue
        last_word = wi == len(words) - 1
        w_start = len(units)
        wasl_here = False
        skip, silent, gem = [False] * n, [False] * n, [False] * n

        # hamzat al-wasl and the definite article
        for i in range(min(n, 2)):
            x = L[i]
            pos0, pos1 = i == 0, i == 1 and _proclitic(L[0])
            if not (pos0 or pos1):
                continue
            nn = L[i + 2] if i + 2 < n else None
            forced_vowel = (nn is not None and not nn.marked() and i + 1 < n and not L[i + 1].marked()
                            and (nn.c == "ا" or (nn.c == "ى" and i + 2 == n - 1)))
            is_w = x.c == "ٱ" or (x.c == "ا" and not x.tn and not x.sh and n - i >= 3 and not forced_vowel
                                  and (_sakinish(L[i + 1]) or L[i + 1].sh))
            if not is_w:
                continue
            skip[i] = True
            if pos0:
                wasl_here = True
            if i + 1 >= n:                    # a lone or word-final hamzat al-wasl: nothing follows it
                break
            lam = L[i + 1]
            if lam.c == "ل" and not lam.v and not lam.sh and not lam.tn and n - i >= 3 and L[i + 2].c in SUN:
                silent[i + 1] = True          # the sun letter swallows the lam ...
                gem[i + 2] = True             # ... and is doubled
            break

        # li-l- + noun: لِلشَّمْسِ
        j = -1
        if n >= 3 and L[0].c == "ل" and L[1].c == "ل" and L[0].v in (None, KASRA) and not L[1].v and not L[1].sh:
            j = 1
        elif (n >= 4 and _proclitic(L[0]) and L[1].c == "ل" and L[2].c == "ل" and not L[2].v and not L[2].sh
              and L[1].v in (None, KASRA)):
            j = 2
        if j < 0 and n >= 3 and L[0].c == "ل" and L[1].c == "ل" and L[2].sh and L[2].c in SUN and L[2].c != "ل":
            j = 1
            L[0].v = L[0].v or KASRA
            L[1].v = None
        if j > 0 and j + 1 < n and L[j + 1].c in SUN:
            silent[j] = True
            gem[j + 1] = True

        # wasl at the start of a hemistich is pronounced as a hamza
        if wasl_here and not units:
            units.append(Unit("ا", 1, FATHA if n > 1 and L[1].c == "ل" else KASRA, "hamza", w=wi, src=L[0].i))
            wasl_here = False
        # wasl inside a hemistich: two sakins meet across the words
        if wasl_here and units:
            while units and units[-1].opt and units[-1].w == wi - 1:
                units.pop()
            u = units[-1] if units else None
            if u is not None and u.v == 0:
                if u.kind == "madd":
                    units.pop()                                    # فِي البَيْتِ -> فِلْبَيْتِ
                else:
                    u.v, u.vowel, u.kind = 1, (DAMMA if u.ch == "م" else KASRA), "c"   # مَنِ الـ

        tag: tuple[int, int] | None = None            # (first unit, written letter) of the letter just read
        for i in range(n):
            if tag:
                _tag(units, *tag)
                tag = None
            if skip[i] or silent[i]:
                continue
            x = L[i]
            tag = (len(units), x.i)
            ch = x.c
            if ch == "ٱ":
                continue
            prev = units[-1] if units else None
            same = prev is not None and prev.w == wi
            if ch == "آ":
                units += [Unit("ء", 1, FATHA, w=wi), Unit("ا", 0, None, "madd", w=wi)]
                consonants += 1
                marked_count += 1
                continue
            is_long = ch in "اى"
            if not is_long:
                consonants += 1
                if x.marked() or gem[i]:
                    marked_count += 1
            if is_long and x.tn:                                   # tanween on the alif: كِتَاباً
                if prev is not None and same and prev.v == 0 and prev.kind != "madd":
                    prev.v, prev.vowel = 1, FATHA
                if not (prev is not None and same and prev.v == 1):
                    units.append(Unit("ا", 1, FATHA, w=wi))
                units.append(Unit("ن", 0, None, "tanween", w=wi))
                continue
            if ch == "ة":
                ch = "ت"
            doubled = x.sh or gem[i]
            if doubled and not x.v and not x.tn and (x.sk or (i == n - 1 and last_word)):
                units.append(Unit(ch, 0, w=wi))                     # pausal geminate: المُحِبّْ
                continue
            if doubled:
                units.append(Unit(ch, 0, None, "gem", w=wi))        # first half of the geminate
            if x.tn:
                units += [Unit(ch, 1, TANWEEN[x.tn], w=wi), Unit("ن", 0, None, "tanween", w=wi)]
                if x.tn == FATHATAN and i == n - 2 and L[n - 1].c in "اى":
                    skip[n - 1] = True
                continue
            if x.v:
                units.append(Unit(ch, 1, x.v, w=wi))
                if x.dg:
                    units.append(Unit("ا", 0, None, "madd", w=wi))
                continue
            if doubled:                                            # shadda written without a vowel
                units.append(Unit(ch, 1, None, w=wi))
                if x.dg:
                    units.append(Unit("ا", 0, None, "madd", w=wi))
                continue
            if x.dg:
                units += [Unit(ch, 1, FATHA, w=wi), Unit("ا", 0, None, "madd", w=wi)]
                continue
            if x.sk:
                if x.c == "ة":
                    ch = "ه"
                units.append(Unit(ch, 0, None, "lin" if ch in "وي" else "c", w=wi))
                continue
            # ----- unmarked letter -----
            if is_long:
                if ch == "ا" and i == n - 1 and i > 0 and L[i - 1].c == "و" and prev is not None and same and prev.v == 0:
                    continue                                       # silent alif of waw al-jama'a: كَتَبُوا
                if same and prev is not None and prev.v == 0 and prev.kind not in ("madd", "tanween"):
                    prev.v, prev.vowel = 1, FATHA
                units.append(Unit(ch, 0, None, "madd", w=wi))
                continue
            if ch in "وي":
                jama = (ch == "و" and i > 0 and i + 1 == n - 1 and L[i - 1].v in (None, DAMMA) and not L[i - 1].sk)
                nxa = i + 1 < n and L[i + 1].c == "ا" and not L[i + 1].tn and not jama
                if nxa and i > 0:                                  # waw/ya before an alif: جِيَاد
                    if same and prev is not None and prev.v == 0 and prev.kind == "madd":
                        prev.kind = "c"
                    units.append(Unit(ch, 1, FATHA, w=wi, guessed=True))
                    continue
                if i == 0:
                    units.append(Unit(ch, 1, FATHA if ch == "و" else None, w=wi))
                    continue
                if same and prev is not None and prev.v == 1:
                    match = (not prev.vowel or (ch == "و" and prev.vowel == DAMMA) or (ch == "ي" and prev.vowel == KASRA))
                    units.append(Unit(ch, 0, None, "madd" if match else "lin", w=wi))
                else:
                    units.append(Unit(ch, 1, None, w=wi))
                continue
            nx = L[i + 1] if i + 1 < n else None
            after = L[i + 2] if i + 2 < n else None
            next_is_madd = nx is not None and not nx.marked() and (
                nx.c == "ا" or (nx.c == "ى" and i + 1 == n - 1)
                or (nx.c in "وي" and not (after is not None and after.c == "ا")))
            before_sakin = nx is not None and (nx.sh or nx.sk)     # no two sakins in a row
            if (i == 0 or (same and prev is not None and prev.v == 0 and i < n - 1) or next_is_madd or before_sakin
                    or (x.c in "أإ" and i == 1 and _strict_proclitic(L[0]))):
                v = 1
            elif i == n - 1 and x.c == "ة":
                v = 0 if last_word else 1
            elif i == n - 1 and same and prev is not None and prev.v == 0:
                v = 0 if last_word else 1
            elif i == n - 1 and x.c == "ه" and not last_word:
                v = 1
            else:
                v = 0
            if x.c == "ة" and v == 0:
                ch = "ه"
            units.append(Unit(ch, v, None, "c", w=wi, guessed=True))

        if tag:
            _tag(units, *tag)

        # optional lengthenings inside the hemistich (sila)
        last = units[-1] if units else None
        if not last_word and last is not None and last.w == wi and len(units) - w_start >= 2:
            before = units[-2]
            s = _skel(L)
            if last.v == 1 and last.ch == "ه" and before.w == wi and (last.vowel in (DAMMA, KASRA) or last.guessed):
                units.append(Unit(LONG_FOR.get(last.vowel, "و"), 0, None, "sila", opt=True, w=wi))
            elif last.v == 1 and last.ch == "م" and last.vowel == DAMMA and before.v == 1 and before.ch in "كهت":
                units.append(Unit("و", 0, None, "sila", opt=True, w=wi))
            elif last.kind == "madd" and re.fullmatch(r"(و|ف)?أنا", s):
                last.opt = True

    # ishba': the final vowel of a hemistich is sung long
    if units and units[-1].v == 1:
        units.append(Unit(LONG_FOR.get(units[-1].vowel, "ا"), 0, None, "ishba", opt=not darb, w=units[-1].w))
    return units, (marked_count / consonants if consonants else 0.0)


def _tag(units: list[Unit], start: int, src: int) -> None:
    for u in units[start:]:
        if u.src < 0:
            u.src = src


def foot_text(text: str, units: list[Unit], idxs: list[int]) -> str:
    """The part of the hemistich, as written, that a foot covers.

    Feet cut across words, so a word may be split between two feet; the cut is marked with a tatweel (ـ).
    A letter that sounds on both sides of a cut (a shadda, a long vowel) is shown in both feet.
    """
    words = [w for w in normalize(text).split(" ") if w]
    sel = sorted(k for k in idxs if 0 <= k < len(units))
    if not sel:
        return ""
    src, first, last = [], {}, {}
    for k, u in enumerate(units):                    # added sounds belong to the letter before them
        s = u.src if u.src >= 0 else (src[k - 1] if k and units[k - 1].w == u.w else -1)
        src.append(s)
        first.setdefault(u.w, k)
        last[u.w] = k
    pieces = []
    for w in dict.fromkeys(units[k].w for k in sel):
        if not 0 <= w < len(words):
            continue
        ks = [k for k in sel if units[k].w == w]
        word, spans = words[w], letter_spans(words[w])
        if not spans:
            continue
        end = len(spans) - 1
        lo = 0 if ks[0] == first[w] or src[ks[0]] < 0 else min(src[ks[0]], end)
        hi = end if ks[-1] == last[w] or src[ks[-1]] < 0 else min(src[ks[-1]], end)
        piece = word[spans[lo][0]:spans[max(lo, hi)][1]]
        pieces.append(("ـ" if lo > 0 else "") + piece + ("ـ" if hi < end else ""))
    return " ".join(pieces)


def readings(units: list[Unit], text: str, darb: bool, licences: bool = False) -> list[list[Unit]]:
    """Alternative legal readings of one hemistich; the matcher keeps the cheapest.

    Always: a final pronoun ha / ta marbuta may take a pausal sukun (رَغْبَتِهِ -> رَغْبَتِهْ),
    and an unmarked final letter may be sakin or voweled + lengthened.
    licences=True (used when scanning a blind re-vocalization): any final vowel may be read with
    a pausal sukun, and tanween inside the hemistich may be dropped, as poets are allowed to do.
    """
    out = [units]
    core = [u for u in units if u.kind != "ishba"]
    clean = normalize(text)
    if core and core[-1].v == 1 and (licences or core[-1].ch == "ه" or (core[-1].ch == "ت" and re.search("ة[\u064b-\u0652]*$", clean))):
        alt = [copy(u) for u in core]
        alt[-1].v, alt[-1].kind = 0, "c"
        if alt[-1].ch == "ت":
            alt[-1].ch = "ه"
        out.append(alt)
    last = units[-1] if units else None
    if last is not None and last.guessed and last.v == 0:
        alt = [copy(u) for u in units]
        alt[-1].v = 1
        alt.append(Unit("ي", 0, None, "ishba", opt=not darb, w=alt[-1].w))
        out.append(alt)
    if licences:
        extra = []
        for r in out:
            if any(u.kind == "tanween" for u in r[:-2]):
                alt = [copy(u) for u in r]
                for u in alt[:-2]:
                    if u.kind == "tanween":
                        u.opt = True
                extra.append(alt)
        out += extra
    return out


def arudi_writing(units: list[Unit], with_optional: bool = True) -> str:
    out, w = [], None
    for u in units:
        if u.opt and not with_optional:
            continue
        if w is not None and u.w != w:
            out.append(" ")
        w = u.w
        out.append(u.ch)
    return "".join(out)


def pattern(units: list[Unit]) -> str:
    return "".join(f"({u.v})" if u.opt else str(u.v) for u in units)
