"""Generate -> verify -> repair, with scripted models instead of a real one."""
import json
from importlib import resources

from qareed.pipeline import originality
from qareed.pipeline.compose import Options, compose, parse_poem, parse_verse
from qareed.providers.mock import Mock

GOOD = json.loads(resources.files("qareed.data").joinpath("sample_poem.json").read_text(encoding="utf-8"))["verses"]


def test_clean_draft_passes_without_repairs():
    r = compose("اكتب قصيدة عن حب الوطن على البحر الطويل", Mock(), Options(count=6))
    assert r.meter == "taweel" and r.stats["verse_ok"] == 6 and not r.repairs
    assert all(f["blind"] for f in r.flags)


def test_broken_verse_is_repaired():
    broken = [GOOD[0][0] + " يا", GOOD[0][1]]

    def script(p):
        first = p.split("\n")[0]
        if first.startswith("أصلح"):
            return " | ".join(GOOD[0])
        if first.startswith("اشكل"):
            return "\n".join(" | ".join(v) for v in GOOD)
        return "العنوان: تجربة\n" + "\n".join(" | ".join(v) for v in [broken] + GOOD[1:])

    r = compose("اكتب ستة أبيات عن الوطن على الطويل", Mock(script), Options(count=6))
    assert r.repairs[0]["accepted"] and r.stats["verse_ok"] == 6
    assert r.verses[0] == GOOD[0]


def test_worse_candidate_is_rejected():
    broken = [GOOD[0][0] + " يا", GOOD[0][1]]

    def script(p):
        first = p.split("\n")[0]
        if first.startswith("أصلح"):
            return "كَلَامٌ مُكَسَّرٌ يَا صَاحِبِي هُنَا وَهُنَاكَ وَهُنَالِكَ | وَفِي حُبِّهَا يَحْلُو"
        return "\n".join(" | ".join(v) for v in [broken] + GOOD[1:])

    r = compose("اكتب ستة أبيات على الطويل", Mock(script), Options(count=6, blind=False))
    assert not any(x["accepted"] for x in r.repairs)
    assert r.verses[0] == broken


def test_blind_test_flags_forced_vowels():
    def script(p):
        if p.split("\n")[0].startswith("اشكل"):          # a different, unmetrical vocalization of verse 1
            lines = [" | ".join(v) for v in GOOD]
            lines[0] = "سَلَامٌ عَلَى أَرْضٍ بِهَا الرُّوحِ تُولَدِينَ | وَفِي حُبِّهَا يَحْلُو الفِدَاءُ وَيُحْمَدُ"
            return "\n".join(lines)
        return "\n".join(" | ".join(v) for v in GOOD)

    r = compose("اكتب ستة أبيات على الطويل", Mock(script), Options(count=6))
    assert r.flags[0]["blind"] is False and r.stats["blind_review"] == 1


def test_parser_ignores_noise():
    text = "<think>x</think>\nالعنوان: وطن\nالبحر: الطويل\nالصدر | العجز\n1. " + " | ".join(GOOD[0]) + "\nHello | world here\n"
    title, meter, verses = parse_poem(text)
    assert title == "وطن" and meter == "taweel" and verses == [GOOD[0]]
    assert parse_verse("some english | text here") is None


def test_originality_finds_a_corpus_verse():
    # a MetRec training verse, with its diacritics changed: matching ignores vowels
    assert originality.check(["يَا ضَيْفَ طَيْفٍ مَا هَدَاهُ لِمَضْجَعِي", "إِلَّا لَهِيبٌ فِي الحَشَى يَتَوَقَّدُ"])["flagged"]
    assert not originality.check(GOOD[0])["flagged"]
