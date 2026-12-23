"""The prosody engine: gold cases, normalization, licences, request parsing."""
import pytest

from qareed.engine import normalize, parse_request, scan_poem
from qareed.engine.units import hemistich_units, readings
from qareed.eval.gold import run_gold


def test_gold_set_all_pass():
    bad = [c for c in run_gold() if not c["ok"]]
    assert not bad, bad


def test_imru_al_qais_is_taweel():
    s = scan_poem(["قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ | بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"])
    assert s.meter.key == "taweel" and s.verses[0].ok
    assert s.rhyme.rawi == "ل"


def test_broken_verse_is_reported():
    s = scan_poem(["قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِنَا | بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"], meter="taweel")
    assert not s.verses[0].ok
    assert any(f.errors for f in s.verses[0].hemis[0].feet)


def test_nfc_composes_decomposed_hamza():
    # و + combining hamza above must become ؤ, not a waw followed by a space
    assert normalize("\u0648\u0654\u064e\u064a\u0654") == "ؤَئ"


def test_presentation_forms_fold():
    assert normalize("\ufefb \ufdf2") == "لا الله"


def test_shadda_order_does_not_matter():
    a = scan_poem(["قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ | بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"])
    b = scan_poem(["قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ | بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ".replace("\u0651\u0650", "\u0650\u0651")])
    assert a.verses[0].cost == b.verses[0].cost == 0


def test_licences_add_readings():
    text = "وَفِي حُبِّهَا يَحْلُو الفِدَاءُ وَيُحْمَدُ"
    units, _ = hemistich_units(text, darb=True)
    assert len(readings(units, text, True, licences=True)) >= len(readings(units, text, True))


@pytest.mark.parametrize("text,meter,rawi,count,form", [
    ("اكتب قصيدة عن حب الوطن على البحر الطويل", "taweel", None, None, None),
    ("اكتب ستة أبيات في الحكمة على البحر البسيط بقافية الراء", "baseet", "ر", 6, None),
    ("اكتب 4 أبيات عن الأم على الوافر", "wafer", None, 4, None),
    ("اكتب قصيدة عن الصداقة على مجزوء الرمل", "ramal", None, None, "مجزوء"),
    ("اكتب بيتين عن المطر", None, None, 2, None),
])
def test_request_parser(text, meter, rawi, count, form):
    q = parse_request(text)
    assert (q.meter, q.rawi, q.count, q.form) == (meter, rawi, count, form)
