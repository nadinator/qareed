"""Rhyme (qafiya): the rawi letter and its vowel must stay the same in every verse."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .text import DAMMA, FATHA, KASRA, SUKUN, strip_marks
from .units import Unit

HAMZA = set("ءأإؤئ")
VOWEL_NAME = {DAMMA: "ضمة", FATHA: "فتحة", KASRA: "كسرة", SUKUN: "سكون", "?": "غير مشكولة"}
LETTER_NAMES = {"ء": "الهمزة", "ب": "الباء", "ت": "التاء", "ث": "الثاء", "ج": "الجيم", "ح": "الحاء", "خ": "الخاء",
                "د": "الدال", "ذ": "الذال", "ر": "الراء", "ز": "الزاي", "س": "السين", "ش": "الشين", "ص": "الصاد",
                "ض": "الضاد", "ط": "الطاء", "ظ": "الظاء", "ع": "العين", "غ": "الغين", "ف": "الفاء", "ق": "القاف",
                "ك": "الكاف", "ل": "اللام", "م": "الميم", "ن": "النون", "ه": "الهاء", "و": "الواو", "ي": "الياء", "ا": "الألف"}


def _norm(ch: str) -> str:
    return "ء" if ch in HAMZA else ("ا" if ch == "ى" else ch)


def rhyme_of(units: list[Unit], text: str) -> dict | None:
    u = [x for x in units if not x.opt or x.kind == "ishba"]
    if len(u) < 2:
        return None
    r = len(u) - 1
    wasl = None
    if u[r].kind == "ishba" or (u[r].kind == "madd" and u[r - 1].v == 1):
        wasl, r = u[r].ch, r - 1
    if u[r].kind == "tanween":
        r -= 1
    rawi = u[r]
    alt = u[r - 1] if (rawi.ch == "ه" and rawi.v == 1 and r >= 1 and u[r - 1].v == 1) else None
    p1 = u[r - 1] if r >= 1 else None
    p2 = u[r - 2] if r >= 2 else None
    ridf = None
    if p1 is not None and p1.v == 0 and p1.kind == "madd":
        ridf = "ا" if p1.ch in "اى" else "وي"
    words = strip_marks(text).split(" ")
    return {"rawi": _norm(rawi.ch), "vowel": (rawi.vowel or "?") if rawi.v == 1 else SUKUN, "wasl": wasl, "ridf": ridf,
            "tasis": bool(not ridf and p2 is not None and p2.ch == "ا" and p2.kind == "madd" and p1 is not None and p1.v == 1),
            "alt": {"rawi": _norm(alt.ch), "vowel": alt.vowel or "?"} if alt else None,
            "word": words[-1] if words else ""}


@dataclass
class RhymeReport:
    rawi: str
    rawi_name: str
    vowel: str
    vowel_name: str
    ha_wasl: bool
    consistency: float
    per: list[list[str]] = field(default_factory=list)
    codes: list[list[dict]] = field(default_factory=list)   # the same issues, structured, for the web page


def analyse_rhyme(last_hemistichs: list[tuple[list[Unit], str]], want_rawi: str | None = None) -> RhymeReport | None:
    rs = [rhyme_of(u, t) for u, t in last_hemistichs]
    valid = [r for r in rs if r]
    if not valid:
        return None
    rawi = Counter(r["rawi"] for r in valid).most_common(1)[0][0]
    use_alt = False
    if rawi == "ه" and all(r["alt"] for r in valid):      # ha al-wasl: the letter before the ha rhymes
        ar, an = Counter(r["alt"]["rawi"] for r in valid).most_common(1)[0]
        if an == len(valid) and an > 1:
            rawi, use_alt = ar, True

    def get(r):
        return r["alt"] if use_alt and r["alt"] else r

    if want_rawi and any(get(r)["rawi"] == want_rawi for r in valid):
        rawi = want_rawi
    vowels = Counter(get(r)["vowel"] for r in valid if get(r)["rawi"] == rawi)
    vowel = vowels.most_common(1)[0][0] if vowels else "?"
    alif_ridf = sum(1 for r in valid if r["ridf"] == "ا")
    per: list[list[str]] = []
    codes: list[list[dict]] = []
    for i, r in enumerate(rs):
        issues: list[str] = []
        found: list[dict] = []
        if not r:
            per.append(["لا قافية"])
            codes.append([{"kind": "none"}])
            continue
        g = get(r)
        if g["rawi"] != rawi:
            issues.append(f"الروي {LETTER_NAMES.get(g['rawi'], g['rawi'])} بدل {LETTER_NAMES.get(rawi, rawi)}")
            found.append({"kind": "rawi", "got": g["rawi"], "want": rawi})
        elif g["vowel"] != vowel and "?" not in (g["vowel"], vowel):
            issues.append(f"حركة الروي {VOWEL_NAME.get(g['vowel'], '')} بدل {VOWEL_NAME.get(vowel, '')} (إقواء)")
            found.append({"kind": "vowel", "got": g["vowel"], "want": vowel})
        if 0 < alif_ridf < len(valid) and (r["ridf"] == "ا") != (alif_ridf * 2 > len(valid)):
            issues.append("اختلاف الردف")
            found.append({"kind": "ridf"})
        dup = next((j for j in range(i) if rs[j] and rs[j]["word"] and rs[j]["word"] == r["word"]), None)
        if dup is not None:
            issues.append(f"تكرار كلمة القافية مع البيت {dup + 1} (إيطاء)")
            found.append({"kind": "repeat", "verse": dup + 1})
        per.append(issues)
        codes.append(found)
    return RhymeReport(rawi, LETTER_NAMES.get(rawi, rawi), vowel, VOWEL_NAME.get(vowel, ""), use_alt,
                       sum(1 for p in per if not p) / len(per), per, codes)
