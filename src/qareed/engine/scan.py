"""Scan verses and poems: identify the meter, report broken feet, analyse the rhyme."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .align import Foot, align
from .meters import BY_KEY, METERS, PRIOR, Form, Meter
from .rhyme import RhymeReport, analyse_rhyme
from .text import strip_marks
from .units import Unit, arudi_writing, hemistich_units, readings

SEPARATORS = re.compile(r"\s*(?:\|\|?|\*+|#|…|\.\.\.|\t|\s{3,}|٭)\s*")


def split_verse(line: str) -> list[str]:
    parts = [p for p in SEPARATORS.split(str(line).strip()) if strip_marks(p)]
    if len(parts) > 2:
        parts = [" ".join(parts[:-1]), parts[-1]]
    return parts


@dataclass
class Hemistich:
    text: str
    units: list[Unit]
    cost: float
    feet: list[Foot]
    coverage: float

    @property
    def ok(self) -> bool:
        return self.cost == 0

    def arudi(self) -> str:
        return arudi_writing(self.units)


@dataclass
class VerseScan:
    text: list[str]
    hemis: list[Hemistich]

    @property
    def cost(self) -> float:
        return sum(h.cost for h in self.hemis)

    @property
    def ok(self) -> bool:
        return self.cost == 0


@dataclass
class PoemScan:
    meter: Meter
    form: str
    verses: list[VerseScan]
    ranking: list[tuple[str, str, str, float]]     # key, arabic name, form, cost
    rhyme: RhymeReport | None
    coverage: float
    margin: float = 0.0

    @property
    def meter_accuracy(self) -> float:
        return sum(v.ok for v in self.verses) / len(self.verses) if self.verses else 0.0

    def verse_ok(self, i: int) -> bool:
        return self.verses[i].ok and (not self.rhyme or not self.rhyme.per[i])


def _prepare(verse, licences: bool):
    parts = split_verse(verse) if isinstance(verse, str) else [p for p in verse if strip_marks(p)]
    out = []
    for k, p in enumerate(parts[:2]):
        darb = k == 1 or len(parts) == 1
        units, cov = hemistich_units(p, darb=darb)
        out.append((p, readings(units, p, darb, licences), cov))
    return parts[:2], out


def _best(variants: list[list[Unit]], slots) -> tuple[float, list[Foot], list[Unit]]:
    best = None
    for u in variants:
        c, feet = align(u, slots)
        if best is None or c < best[0]:
            best = (c, feet, u)
    return best


def scan_poem(verses: list, meter: str | None = None, rawi: str | None = None, licences: bool = False,
              form: str | None = None) -> PoemScan:
    """Scan a poem. verses: list of "sadr | ajuz" strings or [sadr, ajuz] pairs.

    meter: a key such as "taweel" to check against one meter, or None to identify it.
    licences: also accept poetic licences (used for blind re-vocalizations).
    """
    prepped = [p for p in (_prepare(v, licences) for v in verses) if p[1] and p[1][0][1][0]]
    if not prepped:
        raise ValueError("no Arabic verses to scan")
    candidates = [BY_KEY[meter]] if meter else METERS
    results = []
    for m in candidates:
        best = None
        forms: list[Form] = [f for f in m.forms if not form or f.name == form] or m.forms
        for f in forms:
            total = zihaf = 0.0
            per = []
            for vi, (_, hs) in enumerate(prepped):
                res = [_best(variants, f.slots(k, vi == 0)) for k, (_, variants, _) in enumerate(hs)]
                total += sum(r[0] for r in res)
                zihaf += sum(ft.zihaf for r in res for ft in r[1])
                per.append(res)
            pen = 0.5 if f.name == "مجزوء" and len(m.forms) > 1 else 0.0
            score = (total, zihaf + pen)
            if best is None or score < best[0]:
                best = (score, f.name, per)
        results.append((best[0], PRIOR[m.key], m, best[1], best[2]))
    results.sort(key=lambda r: (r[0], r[1]))
    (_, _), _, m, form_name, per = results[0]
    verses_out = []
    for (parts, hs), res in zip(prepped, per):
        verses_out.append(VerseScan(parts, [Hemistich(t, u, c, feet, cov)
                                            for (t, _, cov), (c, feet, u) in zip(hs, res)]))
    last = [(v.hemis[-1].units, v.hemis[-1].text) for v in verses_out]
    cov = sum(sum(h.coverage for h in v.hemis) / len(v.hemis) for v in verses_out) / len(verses_out)
    ranking = [(r[2].key, r[2].ar, r[3], r[0][0]) for r in results]
    margin = ranking[1][3] - ranking[0][3] if len(ranking) > 1 else 0.0
    return PoemScan(m, form_name, verses_out, ranking, analyse_rhyme(last, rawi), cov, margin)


def hemistich_cost(text: str, meter: str, half: int, form: str | None = None, first_verse: bool = False) -> float:
    """Broken units of one half-verse in a meter (0 = it scans): half 0 is the sadr, 1 the ajuz.
    Used to pick half-verses one at a time while a poem is being written."""
    if not strip_marks(text):
        return float("inf")
    units, _ = hemistich_units(text, darb=half == 1)
    variants = readings(units, text, half == 1, False)
    m = BY_KEY[meter]
    forms = [f for f in m.forms if not form or f.name == form] or m.forms
    return min(_best(variants, f.slots(half, first_verse))[0] for f in forms)


def scan_text(text: str, meter: str | None = None) -> PoemScan:
    """Scan pasted text: one verse per line, hemistichs separated by | * # ... or 3 spaces."""
    lines = [l for l in str(text).splitlines() if strip_marks(l)]
    return scan_poem(lines, meter=meter)


def symbols(p: str) -> str:
    """1/0 pattern in Arabic prosody notation: / for mutaharrik, ٥ for sakin."""
    return p.replace("1", "/").replace("0", "٥")


def describe_errors(v: VerseScan) -> list[str]:
    out = []
    for k, h in enumerate(v.hemis):
        for j, f in enumerate(h.feet):
            if f.errors:
                out.append(f"{'العجز' if k else 'الصدر'}: التفعيلة {j + 1} المتوقعة {' أو '.join(f.allowed)} "
                           f"({symbols(f.pattern)}) جاءت {symbols(f.got) or 'ناقصة'}")
    return out
