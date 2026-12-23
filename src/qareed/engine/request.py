"""Read meter, rhyme letter, verse count and topic from an Arabic request."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .rhyme import LETTER_NAMES
from .text import strip_marks

ALIASES = [("taweel", r"الطويل|طويل"), ("madeed", r"المديد|مديد"), ("baseet", r"مخلع البسيط|البسيط|بسيط"),
           ("wafer", r"الوافر|وافر"), ("kamel", r"الكامل|كامل"), ("hazaj", r"الهزج|هزج"), ("rajaz", r"الرجز|رجز"),
           ("ramal", r"الرمل|رمل"), ("saree", r"السريع|سريع"), ("munsareh", r"المنسرح|منسرح"),
           ("khafeef", r"الخفيف|خفيف"), ("mudhare", r"المضارع|مضارع"), ("muqtadab", r"المقتضب|مقتضب"),
           ("mujtath", r"المجتث|مجتث"), ("mutakareb", r"المتقارب|متقارب"),
           ("mutadarak", r"المتدارك|متدارك|الخبب|خبب|المحدث")]
AR_NUMBERS = [("بيتين", 2), ("اثني عشر", 12), ("اثنا عشر", 12), ("ثلاثة", 3), ("أربعة", 4), ("اربعة", 4), ("خمسة", 5),
              ("ستة", 6), ("سبعة", 7), ("ثمانية", 8), ("تسعة", 9), ("عشرة", 10)]


@dataclass
class Request:
    raw: str
    meter: str | None = None
    rawi: str | None = None
    count: int | None = None
    topic: str | None = None
    majzu: bool = False
    mukhalla: bool = False

    @property
    def form(self) -> str | None:
        return "مخلع" if self.mukhalla else "مجزوء" if self.majzu else None


def parse_request(text: str) -> Request:
    st = strip_marks(text)
    meter = next((k for k, pat in ALIASES if re.search(pat, st)), None)
    rawi = None
    m = re.search(r"(?:قافيتها|قافيته|بقافية|قافيه|قافية|رويها|رويه|روي|حرف)\s+(ال[\u0621-\u064a]+)", st)
    if m:
        rawi = next((ch for ch, nm in LETTER_NAMES.items() if strip_marks(nm) == m[1]), None)
    count = None
    d = re.search(r"([0-9\u0660-\u0669]+)\s*(?:ابيات|أبيات|بيت|بيتا|بيتًا)", re.sub("[\u064b-\u0652]", "", str(text)))
    if d:
        count = int("".join(str(ord(c) - 0x660) if "\u0660" <= c <= "\u0669" else c for c in d[1]))
    elif re.search("ابيات|أبيات|بيتين", st):
        count = next((n for w, n in AR_NUMBERS if w in st), None)
    topic = None
    t = re.search(r"(?:^|\s)عن\s+(.+?)(?=\s+(?:على|علي|من\s+\S+\s+(?:أبيات|ابيات)|بقافية|قافيتها|رويها|روي)(?:\s|$)|$)", st)
    if t:
        topic = t[1].strip()
    return Request(text, meter, rawi, count, topic, "مجزوء" in st, "مخلع" in st)
