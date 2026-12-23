"""The 16 Khalilian meters as data.

A meter has one or more forms (full, majzu', mukhalla'). A form lists, for each hemistich,
one slot per foot; a slot lists the (pattern, name) forms allowed there (1 = mutaharrik, 0 = sakin).
"""
from __future__ import annotations

from dataclasses import dataclass, field

Slot = list[tuple[str, str]]

FAULUN: Slot = [("11010", "فَعُولُنْ"), ("1101", "فَعُولُ")]
MAFAILUN: Slot = [("1101010", "مَفَاعِيلُنْ"), ("110110", "مَفَاعِلُنْ"), ("110101", "مَفَاعِيلُ")]
MUSTAFILUN: Slot = [("1010110", "مُسْتَفْعِلُنْ"), ("110110", "مُتَفْعِلُنْ"), ("101110", "مُسْتَعِلُنْ")]
MUSTAFILUN_R: Slot = MUSTAFILUN + [("11110", "مُتَعِلُنْ")]
FAILUN: Slot = [("10110", "فَاعِلُنْ"), ("1110", "فَعِلُنْ")]
FAILATUN: Slot = [("1011010", "فَاعِلَاتُنْ"), ("111010", "فَعِلَاتُنْ"), ("101101", "فَاعِلَاتُ"), ("11101", "فَعِلَاتُ")]
FAILATUN_K: Slot = FAILATUN[:2]
MUTAFAILUN: Slot = [("1110110", "مُتَفَاعِلُنْ"), ("1010110", "مُتْفَاعِلُنْ")]
MUFAALATUN: Slot = [("1101110", "مُفَاعَلَتُنْ"), ("1101010", "مُفَاعَلْتُنْ")]
MAFULATU: Slot = [("101101", "فَاعِلَاتُ"), ("110101", "مَفَاعِيلُ"), ("1010101", "مَفْعُولَاتُ"), ("11101", "فَعِلَاتُ")]
MUSTAF_LUN: Slot = [("1010110", "مُسْتَفْعِ لُنْ"), ("110110", "مُتَفْعِ لُنْ")]
KHABAB: Slot = [("10110", "فَاعِلُنْ"), ("1110", "فَعِلُنْ"), ("1010", "فَعْلُنْ")]


def lit(*pairs: tuple[str, str]) -> Slot:
    return list(pairs)


@dataclass
class Form:
    name: str
    h1: list[Slot]
    h2: list[Slot]
    _first: list[Slot] | None = field(default=None, repr=False)

    def slots(self, half: int, first_verse: bool) -> list[Slot]:
        if half == 1:
            return self.h2
        if not first_verse:
            return self.h1
        if self._first is None:   # tasri': in the opening verse the 'arud may take the darb's forms
            last = self.h1[-1] + [p for p in self.h2[-1] if p not in self.h1[-1]]
            self._first = self.h1[:-1] + [last]
        return self._first

    @property
    def feet(self) -> str:
        return " ".join(slot[0][1] for slot in self.h1)


@dataclass
class Meter:
    key: str
    ar: str
    feet: str
    miftah: str          # Safi al-Din al-Hilli's mnemonic line, itself in the meter
    forms: list[Form]


METERS: list[Meter] = [
    Meter("taweel", "الطويل", "فَعُولُنْ مَفَاعِيلُنْ فَعُولُنْ مَفَاعِلُنْ", "طَوِيلٌ لَهُ دُونَ البُحُورِ فَضَائِلُ", [
        Form("تام", [FAULUN, MAFAILUN, FAULUN, lit(("110110", "مَفَاعِلُنْ"))],
             [FAULUN, MAFAILUN, FAULUN, lit(("1101010", "مَفَاعِيلُنْ"), ("110110", "مَفَاعِلُنْ"), ("11010", "فَعُولُنْ"))])]),
    Meter("madeed", "المديد", "فَاعِلَاتُنْ فَاعِلُنْ فَاعِلَاتُنْ", "لِمَدِيدِ الشِّعْرِ عِنْدِي صِفَاتُ", [
        Form("مجزوء", [FAILATUN, FAILUN, FAILATUN_K + lit(("10110", "فَاعِلُنْ"), ("1110", "فَعِلُنْ"))],
             [FAILATUN, FAILUN, FAILATUN_K + lit(("101100", "فَاعِلَانْ"), ("10110", "فَاعِلُنْ"), ("1110", "فَعِلُنْ"), ("1010", "فَعْلُنْ"))])]),
    Meter("baseet", "البسيط", "مُسْتَفْعِلُنْ فَاعِلُنْ مُسْتَفْعِلُنْ فَاعِلُنْ", "إِنَّ البَسِيطَ لَدَيْهِ يُبْسَطُ الأَمَلُ", [
        Form("تام", [MUSTAFILUN, FAILUN, MUSTAFILUN, lit(("1110", "فَعِلُنْ"), ("10110", "فَاعِلُنْ"))],
             [MUSTAFILUN, FAILUN, MUSTAFILUN, lit(("1110", "فَعِلُنْ"), ("1010", "فَعْلُنْ"), ("10110", "فَاعِلُنْ"))]),
        Form("مخلع", [MUSTAFILUN, FAILUN, lit(("11010", "فَعُولُنْ"))], [MUSTAFILUN, FAILUN, lit(("11010", "فَعُولُنْ"))]),
        Form("مجزوء", [MUSTAFILUN, FAILUN, MUSTAFILUN],
             [MUSTAFILUN, FAILUN, MUSTAFILUN + lit(("10101100", "مُسْتَفْعِلَانْ"))])]),
    Meter("wafer", "الوافر", "مُفَاعَلَتُنْ مُفَاعَلَتُنْ فَعُولُنْ", "بُحُورُ الشِّعْرِ وَافِرُهَا جَمِيلُ", [
        Form("تام", [MUFAALATUN, MUFAALATUN, lit(("11010", "فَعُولُنْ"))], [MUFAALATUN, MUFAALATUN, lit(("11010", "فَعُولُنْ"))]),
        Form("مجزوء", [MUFAALATUN, MUFAALATUN], [MUFAALATUN, MUFAALATUN])]),
    Meter("kamel", "الكامل", "مُتَفَاعِلُنْ مُتَفَاعِلُنْ مُتَفَاعِلُنْ", "كَمَلَ الجَمَالُ مِنَ البُحُورِ الكَامِلُ", [
        Form("تام", [MUTAFAILUN, MUTAFAILUN, MUTAFAILUN + lit(("1110", "فَعِلُنْ"), ("1010", "فَعْلُنْ"))],
             [MUTAFAILUN, MUTAFAILUN, MUTAFAILUN + lit(("111010", "فَعِلَاتُنْ"), ("101010", "مَفْعُولُنْ"), ("1110", "فَعِلُنْ"), ("1010", "فَعْلُنْ"))]),
        Form("مجزوء", [MUTAFAILUN, MUTAFAILUN],
             [MUTAFAILUN, MUTAFAILUN + lit(("111011010", "مُتَفَاعِلَاتُنْ"), ("101011010", "مُتْفَاعِلَاتُنْ"), ("11101100", "مُتَفَاعِلَانْ"),
                                           ("10101100", "مُتْفَاعِلَانْ"), ("111010", "فَعِلَاتُنْ"), ("101010", "مَفْعُولُنْ"))])]),
    Meter("hazaj", "الهزج", "مَفَاعِيلُنْ مَفَاعِيلُنْ", "عَلَى الأَهْزَاجِ تَسْهِيلُ", [
        Form("مجزوء", [lit(("1101010", "مَفَاعِيلُنْ"), ("110101", "مَفَاعِيلُ")), lit(("1101010", "مَفَاعِيلُنْ"), ("11010", "فَعُولُنْ"))],
             [lit(("1101010", "مَفَاعِيلُنْ"), ("110101", "مَفَاعِيلُ")), lit(("1101010", "مَفَاعِيلُنْ"), ("11010", "فَعُولُنْ"))])]),
    Meter("rajaz", "الرجز", "مُسْتَفْعِلُنْ مُسْتَفْعِلُنْ مُسْتَفْعِلُنْ", "فِي أَبْحُرِ الأَرْجَازِ بَحْرٌ يَسْهُلُ", [
        Form("تام", [MUSTAFILUN_R] * 3, [MUSTAFILUN_R, MUSTAFILUN_R, MUSTAFILUN_R + lit(("101010", "مَفْعُولُنْ"), ("11010", "فَعُولُنْ"))]),
        Form("مجزوء", [MUSTAFILUN_R] * 2, [MUSTAFILUN_R, MUSTAFILUN_R + lit(("101010", "مَفْعُولُنْ"), ("11010", "فَعُولُنْ"))])]),
    Meter("ramal", "الرمل", "فَاعِلَاتُنْ فَاعِلَاتُنْ فَاعِلُنْ", "رَمَلُ الأَبْحُرِ تَرْوِيهِ الثِّقَاتُ", [
        Form("تام", [FAILATUN, FAILATUN, FAILUN],
             [FAILATUN, FAILATUN, FAILUN + lit(("101100", "فَاعِلَانْ"), ("11100", "فَعِلَانْ"), ("1011010", "فَاعِلَاتُنْ"), ("111010", "فَعِلَاتُنْ"))]),
        Form("مجزوء", [FAILATUN, FAILATUN_K + FAILUN],
             [FAILATUN, FAILATUN_K + FAILUN + lit(("101100", "فَاعِلَانْ"), ("10110100", "فَاعِلَاتَانْ"))])]),
    Meter("saree", "السريع", "مُسْتَفْعِلُنْ مُسْتَفْعِلُنْ فَاعِلُنْ", "بَحْرٌ سَرِيعٌ مَا لَهُ سَاحِلُ", [
        Form("تام", [MUSTAFILUN_R, MUSTAFILUN_R, FAILUN],
             [MUSTAFILUN_R, MUSTAFILUN_R, FAILUN + lit(("101100", "فَاعِلَانْ"), ("1010", "فَعْلُنْ"))])]),
    Meter("munsareh", "المنسرح", "مُسْتَفْعِلُنْ مَفْعُولَاتُ مُفْتَعِلُنْ", "مُنْسَرِحٌ فِيهِ يُضْرَبُ المَثَلُ", [
        Form("تام", [MUSTAFILUN, MAFULATU, lit(("101110", "مُفْتَعِلُنْ"), ("1010110", "مُسْتَفْعِلُنْ"), ("110110", "مُتَفْعِلُنْ"))],
             [MUSTAFILUN, MAFULATU, lit(("101110", "مُفْتَعِلُنْ"), ("1010110", "مُسْتَفْعِلُنْ"), ("110110", "مُتَفْعِلُنْ"), ("101010", "مَفْعُولُنْ"))])]),
    Meter("khafeef", "الخفيف", "فَاعِلَاتُنْ مُسْتَفْعِ لُنْ فَاعِلَاتُنْ", "يَا خَفِيفًا خَفَّتْ بِهِ الحَرَكَاتُ", [
        Form("تام", [FAILATUN, MUSTAF_LUN, FAILATUN_K + lit(("10110", "فَاعِلُنْ"), ("1110", "فَعِلُنْ"), ("101010", "فَالَاتُنْ"))],
             [FAILATUN, MUSTAF_LUN, FAILATUN_K + lit(("10110", "فَاعِلُنْ"), ("1110", "فَعِلُنْ"), ("101010", "فَالَاتُنْ"))]),
        Form("مجزوء", [FAILATUN_K, MUSTAF_LUN], [FAILATUN_K, MUSTAF_LUN + lit(("11010", "فَعُولُنْ"))])]),
    Meter("mudhare", "المضارع", "مَفَاعِيلُ فَاعِ لَاتُنْ", "تُعَدُّ المُضَارِعَاتُ", [
        Form("مجزوء", [lit(("110101", "مَفَاعِيلُ"), ("110110", "مَفَاعِلُنْ")), lit(("1011010", "فَاعِ لَاتُنْ"))],
             [lit(("110101", "مَفَاعِيلُ"), ("110110", "مَفَاعِلُنْ")), lit(("1011010", "فَاعِ لَاتُنْ"))])]),
    Meter("muqtadab", "المقتضب", "مَفْعُولَاتُ مُفْتَعِلُنْ", "اقْتَضِبْ كَمَا سَأَلُوا", [
        Form("مجزوء", [lit(("101101", "فَاعِلَاتُ"), ("110101", "مَفَاعِيلُ")), lit(("101110", "مُفْتَعِلُنْ"), ("110110", "مُتَفْعِلُنْ"))],
             [lit(("101101", "فَاعِلَاتُ"), ("110101", "مَفَاعِيلُ")), lit(("101110", "مُفْتَعِلُنْ"), ("110110", "مُتَفْعِلُنْ"))])]),
    Meter("mujtath", "المجتث", "مُسْتَفْعِ لُنْ فَاعِلَاتُنْ", "إِنْ جُثَّتِ الحَرَكَاتُ", [
        Form("مجزوء", [MUSTAF_LUN, FAILATUN_K], [MUSTAF_LUN, FAILATUN_K + lit(("101010", "فَالَاتُنْ"))])]),
    Meter("mutakareb", "المتقارب", "فَعُولُنْ فَعُولُنْ فَعُولُنْ فَعُولُنْ", "عَنِ المُتَقَارَبِ قَالَ الخَلِيلُ", [
        Form("تام", [FAULUN] * 3 + [FAULUN + lit(("110", "فَعُو"))],
             [FAULUN] * 3 + [lit(("11010", "فَعُولُنْ"), ("110", "فَعُو"), ("1100", "فَعُولْ"))]),
        Form("مجزوء", [FAULUN] * 2 + [FAULUN + lit(("110", "فَعُو"))],
             [FAULUN] * 2 + [lit(("11010", "فَعُولُنْ"), ("110", "فَعُو"), ("1100", "فَعُولْ"))])]),
    Meter("mutadarak", "المتدارك", "فَاعِلُنْ فَاعِلُنْ فَاعِلُنْ فَاعِلُنْ", "حَرَكَاتُ المُحْدَثِ تَنْتَقِلُ", [
        Form("تام", [KHABAB] * 4, [KHABAB] * 3 + [KHABAB + lit(("101100", "فَاعِلَانْ"), ("11100", "فَعِلَانْ"))]),
        Form("مجزوء", [KHABAB] * 3, [KHABAB] * 2 + [KHABAB + lit(("101100", "فَاعِلَانْ"))])]),
]
BY_KEY = {m.key: m for m in METERS}

# Tie-break when two meters fit equally well: more common meters first.
PRIOR = {k: i for i, k in enumerate(["taweel", "kamel", "baseet", "wafer", "khafeef", "ramal", "mutakareb", "rajaz",
                                     "saree", "munsareh", "mujtath", "madeed", "hazaj", "mutadarak", "mudhare", "muqtadab"])}

# Public-domain classical verses, all verified by the engine; used as rhythm examples in prompts.
EXAMPLES = {
    "taweel": "عَلَى قَدْرِ أَهْلِ العَزْمِ تَأْتِي العَزَائِمُ | وَتَأْتِي عَلَى قَدْرِ الكِرَامِ المَكَارِمُ",
    "baseet": "الخَيْلُ وَاللَّيْلُ وَالبَيْدَاءُ تَعْرِفُنِي | وَالسَّيْفُ وَالرُّمْحُ وَالقِرْطَاسُ وَالقَلَمُ",
    "kamel": "وَإِذَا أَتَتْكَ مَذَمَّتِي مِنْ نَاقِصٍ | فَهِيَ الشَّهَادَةُ لِي بِأَنِّي كَامِلُ",
    "wafer": "إِذَا غَامَرْتَ فِي شَرَفٍ مَرُومِ | فَلَا تَقْنَعْ بِمَا دُونَ النُّجُومِ",
    "khafeef": "مَا مَضَى فَاتَ وَالمُؤَمَّلُ غَيْبٌ | وَلَكَ السَّاعَةُ الَّتِي أَنْتَ فِيهَا",
    "mutadarak": "يَا لَيْلُ الصَّبُّ مَتَى غَدُهُ | أَقِيَامُ السَّاعَةِ مَوْعِدُهُ",
    "mudhare": "دَعَانِي إِلَى سُعَادِ | دَوَاعِي هَوَى سُعَادِ",
    "muqtadab": "أَقْبَلَتْ فَلَاحَ لَهَا | عَارِضَانِ كَالبَرَدِ",
    "rajaz": "يَا رُبَّ سَارٍ بَاتَ مَا تَوَسَّدَا | إِلَّا ذِرَاعَ العَنْسِ أَوْ كَفَّ اليَدَا",
}
