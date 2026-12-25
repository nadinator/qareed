"""Read meter, rhyme letter, verse count and topic from a request in Arabic or English."""
from __future__ import annotations

import re
import unicodedata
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


# English names of the meters, after lower-casing, dropping accents and the article: "al-Ṭawīl" -> "tawil"
EN_METERS = {"taweel": "tawil taweel", "madeed": "madid madeed", "baseet": "basit baseet", "wafer": "wafir wafer",
             "kamel": "kamil kamel", "hazaj": "hazaj", "rajaz": "rajaz", "ramal": "ramal", "saree": "sari saree",
             "munsareh": "munsarih munsareh", "khafeef": "khafif khafeef", "mudhare": "mudari mudhare mudare",
             "muqtadab": "muqtadab", "mujtath": "mujtathth mujtath mujtathh", "mutakareb": "mutaqarib mutakareb mutaqareb",
             "mutadarak": "mutadarak mutadarik khabab"}
EN_LETTERS = {"hamza": "ء", "ba": "ب", "ta": "ت", "tha": "ث", "jim": "ج", "kha": "خ", "dal": "د", "dhal": "ذ",
              "ra": "ر", "zay": "ز", "sin": "س", "shin": "ش", "sad": "ص", "dad": "ض", "za": "ظ", "ayn": "ع",
              "ghayn": "غ", "fa": "ف", "qaf": "ق", "kaf": "ك", "lam": "ل", "mim": "م", "nun": "ن", "waw": "و", "ya": "ي"}
EN_NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
              "eleven": 11, "twelve": 12}


def _plain_latin(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c)).replace("ʿ", "").replace("ʾ", "").replace("’", "").replace("'", "")
    return re.sub(r"\bal[- ]", "", t)


def _english(text: str) -> tuple[str | None, str | None, int | None, str | None, bool, bool]:
    t = _plain_latin(text)
    words = set(re.findall(r"[a-z]+", t))
    meter = next((k for k, names in EN_METERS.items() if words & set(names.split())), None)
    rawi = None
    m = re.search(r"rhym\w*(?:\s+(?:on|in|with|letter|the|a))*\s+(?:([a-z]+)\s*)?\(?\s*([\u0621-\u064a])?", t)
    if m:
        rawi = m[2] or EN_LETTERS.get(m[1] or "")
    count = None
    d = re.search(r"\b(\d+|" + "|".join(EN_NUMBERS) + r")\s+(?:verses?|lines?|couplets?|bayts?|abyat)\b", t)
    if d:
        count = int(d[1]) if d[1].isdigit() else EN_NUMBERS[d[1]]
    topic = None
    tp = re.search(r"\b(?:about|on the theme of|in praise of|for)\s+(.+?)(?=\s+(?:in|on|using|rhyming|with)\b|[,.;(]|$)", text, re.I)
    if tp:
        topic = tp[1].strip()
    return meter, rawi, count, topic, "majzu" in t or "majzoo" in t, "mukhalla" in t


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
    majzu, mukhalla = "مجزوء" in st, "مخلع" in st
    if re.search("[A-Za-z]", text):
        em, er, ec, et, ej, ek = _english(text)
        meter, rawi, count, topic = meter or em, rawi or er, count or ec, topic or et
        majzu, mukhalla = majzu or ej, mukhalla or ek
    return Request(text, meter, rawi, count, topic, majzu, mukhalla)
