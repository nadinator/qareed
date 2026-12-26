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


def test_hemistichs_on_separate_lines_are_paired():
    # what Qwen3.5-2B returned on the live site: one half-verse per line, no separator
    text = "العنوان: الوطن\n" + "\n".join(h for v in GOOD[:2] for h in v)
    _, _, verses = parse_poem(text)
    assert verses == [list(GOOD[0]), list(GOOD[1])]


def test_grammars_are_sent_and_local_defaults_are_light():
    from qareed.pipeline import prompts

    seen = []

    class Local(Mock):
        name = "local"
        local = True

        def generate(self, prompt, system=None, temperature=0.7, max_tokens=1024, on_text=None, grammar=None):
            seen.append((prompt.split("\n")[0], grammar))
            return super().generate(prompt, system, temperature, max_tokens, on_text, grammar)

    events = []
    r = compose("اكتب قصيدة عن حب الوطن على البحر الطويل", Local(), Options(count=6), lambda k, d: events.append((k, d)))
    settings = next(d["settings"] for k, d in events if k == "request")
    assert settings == {"rounds": 2, "k": 2, "blind": True, "critic": False, "example": True, "think": False}
    assert seen[0][1] == prompts.grammar_poem(6) and "verse{6}" in seen[0][1]
    assert len(seen) == 2                                         # the draft and the blind test; no critic


def test_english_request_and_overrides():
    from qareed.engine import parse_request

    q = parse_request("Six verses of wisdom in al-Basīṭ (البسيط), rhyming on rāʾ (ر)")
    assert (q.meter, q.rawi, q.count) == ("baseet", "ر", 6)
    assert parse_request("A poem about friendship in majzūʾ al-Ramal").form == "مجزوء"
    events = []
    compose("a poem about the homeland", Mock(), Options(count=6, meter="taweel", rawi="د"), lambda k, d: events.append((k, d)))
    req = next(d for k, d in events if k == "request")
    assert req["meter"] == "taweel" and req["rawi"] == "د"


def test_rhyme_issues_are_structured():
    from qareed.engine import scan_poem

    s = scan_poem([GOOD[0], [GOOD[1][0], GOOD[0][1]]], meter="taweel")
    assert s.rhyme.codes[1] == [{"kind": "repeat", "verse": 1}]


def test_a_poem_of_foot_names_is_rejected():
    # what Qwen3.5-2B wrote on a local run: the meter's feet and the words صدر / عجز instead of a poem
    text = ("العنوان: الطويل\n"
            "صدرٌ فَعُولُنْ فعولُ مَفَاعِيلُنْ فعول | عجزٌ مَفَاعِيلُنْ مَفَاعِلُنْ مَفَاعِلُنْ فعولن\n"
            "مَفَاعِيلُنْ مفاعِلُنْ فعولن مفاعلن | مَفَاعِلُنْ مفاعِلن فعول فعولن")
    assert parse_poem(text)[2] == []
    assert parse_verse(" | ".join(GOOD[0])) == list(GOOD[0])        # a real verse still passes


def test_small_model_prompts_show_no_feet_or_template():
    from qareed.engine import parse_request, scan_poem
    from qareed.pipeline import prompts

    q = parse_request("اكتب قصيدة عن حب الوطن على البحر الطويل")
    p = prompts.draft_small(q, 4)
    assert "الطويل" in p and "حب الوطن" in p
    assert not any(w in p for w in ("فَعُولُنْ", "مَفَاعِيلُنْ", "الصدر", "العجز", "|", "عَلَى قَدْرِ"))
    r = prompts.repair_small(q, GOOD[0], scan_poem(GOOD, meter="taweel"), 0)
    assert "فَعُولُنْ" not in r and GOOD[0][0] in r


def test_word_ending_in_alif_wasla_does_not_crash():
    from qareed.engine import scan_poem

    s = scan_poem([["هٌٍغُش ذُإوِْهًٍ ٱُ", "طَّيٍمضَُذً صَزإٍكٍرٰثةِْ ٱ"], GOOD[1]])
    assert len(s.verses) == 2


def test_loops_and_copies_are_rejected():
    from qareed.engine import EXAMPLES
    from qareed.pipeline.compose import copies, is_degenerate

    # what Qwen3.5-2B produced as "repairs" in a local run
    assert parse_verse("أَنَا أَنَا أَنَا أَنَا أَنَا | أَنَا أَنَا أَنَا أَنَا أَنَا") is None
    assert parse_verse("أَحَسَ بِلِحْ آبِ آبِ آبِ آبِ | أَحَسَ آبِ آبِ آبِ آبِ آبِ") is None
    assert not is_degenerate(["يا لَيْلُ يا قَمَرُ يا نَجْمُ", "يا شَمْسُ يا بَدْرُ يا فَلَكُ"])   # particles may repeat
    assert copies(["عَلَى قَدْرِ أَهْلِ العَزْمِ تَأْتِي العَزَائِمُ", "وَطَنِي"], EXAMPLES["taweel"])
    assert not copies(GOOD[0], EXAMPLES["taweel"])


def test_a_draft_that_copies_the_example_is_asked_again_without_it():
    from qareed.engine import EXAMPLES

    prompts_seen = []

    def script(p):
        prompts_seen.append(p)
        if p.startswith("اشكل"):
            return "\n".join(" | ".join(v) for v in GOOD)
        if len(prompts_seen) == 1:                                 # first draft: the example, copied
            return "العنوان: نسخ\n" + EXAMPLES["taweel"]
        return "العنوان: الوطن\n" + "\n".join(" | ".join(v) for v in GOOD)

    r = compose("اكتب قصيدة عن حب الوطن على البحر الطويل", Mock(script), Options(count=6, critic=False))
    assert r.verses == [list(v) for v in GOOD]
    assert "بيت قديم" in prompts_seen[0] and "بيت قديم" not in prompts_seen[1]


def test_feet_show_the_verse_as_written():
    from qareed.engine.scan import scan_poem
    from qareed.pipeline.compose import foot_dict
    s = scan_poem([["فَيَا وَطَنِي مَهْمَا تَبَاعَدَتِ الْخُطَى", "فَحُبُّكَ بَاقٍ فِي الْحَشَا غَيْرُ زَائِلِ"]], meter="taweel")
    sadr, ajuz = s.verses[0].hemis
    assert [foot_dict(f, sadr)["text"] for f in sadr.feet] == ["فَيَا وَـ", "ـطَنِي مَهْمَا", "تَبَاعَـ", "ـدَتِ الْخُطَى"]
    texts = [foot_dict(f, ajuz)["text"] for f in ajuz.feet]
    assert texts == ["فَحُبُّـ", "ـكَ بَاقٍ فِي الْـ", "ـحَشَا غَيْـ", "ـرُ زَائِلِ"]
    assert foot_dict(ajuz.feet[0], ajuz)["letters"] == "فحبب"                 # the arudi spelling is kept too
    # every whole word of the hemistich shows up in exactly one foot
    for h in (sadr, ajuz):
        whole = [w for t in (foot_dict(f, h)["text"] for f in h.feet) for w in t.split() if "ـ" not in w]
        assert all(w in h.text.split() for w in whole)


def test_short_poems_are_topped_up():
    """Unusable verses are dropped; the model is asked for the missing ones, not left with a one-verse poem."""
    from qareed.pipeline.compose import DEFAULT_VERSES
    from qareed.providers.base import Provider
    good = ["سَلَامٌ عَلَى أَرْضٍ نَشَأْتُ بِظِلِّهَا | وَفِيهَا تَعَلَّمْتُ الْهَوَى فِي الْخَمَائِلِ",
            "إِذَا غِبْتُ عَنْهَا ظَلَّ قَلْبِي مُعَلَّقًا | بِهَا مِثْلَ طَيْرٍ حَنَّ نَحْوَ الْمَنَازِلِ",
            "نَمَتْ فِي رُبَاهَا ذِكْرَيَاتِي كَأَنَّهَا | زُهُورٌ سَقَاهَا الْوَبْلُ بَيْنَ الْجَدَاوِلِ",
            "فَيَا وَطَنِي مَهْمَا تَبَاعَدَتِ الْخُطَى | فَحُبُّكَ بَاقٍ فِي الْحَشَا غَيْرُ زَائِلِ"]
    loop = "أَنَا أَنَا أَنَا أَنَا | أَنَا أَنَا أَنَا أَنَا"
    answers = ["العنوان: سلام\n" + "\n".join([good[0], loop, loop, loop]),
               "\n".join([good[0], good[1], loop]),            # repeats a verse, one new, one loop
               "\n".join(good[2:])]
    prompts_seen, grammars = [], []

    class Script(Provider):
        name, label, local, small = "script", "script", True, False

        def generate(self, prompt, system=None, temperature=0.7, max_tokens=1024, on_text=None, grammar=None):
            prompts_seen.append(prompt)
            grammars.append(grammar)
            return answers.pop(0)

    r = compose("اكتب قصيدة عن حب الوطن على البحر الطويل", Script(), Options(rounds=0, blind=False))
    assert DEFAULT_VERSES == 4 and len(r.verses) == 4 and r.stats["verse_ok"] == 4
    assert [" | ".join(v) for v in r.verses] == good and r.title == "سلام"
    assert good[0] in prompts_seen[1] and "verse{3}" in grammars[1] and "verse{2}" in grammars[2]


FAKES = ["فاعولُنْ مَفاعيلُنْ فاعولُنْ مَفاعيلُنْ | صُمْتُ عَلى حِبلِ الوِفاءِ فُضيلُ",       # from a real run
         "فاعولُنْ مَفاعِلُنْ فاعولُنْ مَفاعِلُنْ | لُغتي حِبلٌ مَحبوبٌ منْ عيُلي",
         "أُحِبُّ بِلَادِي كُلَّهَا وَسَمَاءَهَا | فَعُولٌ مَفَاعِيلٌ فَعُولٌ مَفَاعِلٌ",         # the same rhythm, spelled with tanween
         "كَتَبْتُ فَعُولُنْ فِي كِتَابِ مَحَبَّتِي | وَأَحْبَبْتُ أَرْضِي وَالسَّمَاءَ وَأَهْلَهَا",
         "مُسْتَفْعِ لُنْ فَاعِ لَاتُنْ | أُحِبُّ بِلَادِي كُلَّهَا"]


def test_verses_made_of_foot_names_are_rejected():
    from qareed.pipeline.compose import fake_lines, parse_verse
    for line in FAKES:
        assert parse_verse(line) is None, line
    assert fake_lines("العنوان: وطن\n" + "\n".join(FAKES)) == len(FAKES)
    for real in ("يَا فَاعِلَ الخَيْرِ هَذَا فِعْلُكَ الحَسَنُ | أَبْشِرْ بِخَيْرٍ فَإِنَّ اللهَ يَجْزِيكَا",
                 "فَأُعْلِنُ حُبِّي لِلْبِلَادِ وَأَهْلِهَا | وَتُعْلِنُ أَرْضِي حُبَّهَا لِلْمَنَازِلِ"):
        assert parse_verse(real), real


def test_grammar_cannot_spell_a_foot():
    from qareed.engine.footwords import FEET, word_grammar
    rules = dict(l.split(" ::= ") for l in word_grammar().splitlines())

    def spells(word):
        at = rules["aword"]
        for ch in word:
            to = None
            for alt in rules[at].split(" | "):
                if alt != '""':
                    sym, _, nxt = alt.split(" ")
                    if sym == f'"{ch}"' or (sym[0] == "[" and ch in sym):
                        to = nxt
            if to in (None, "free"):
                return to == "free"
            at = to
        return '""' in rules[at]
    assert {"فعولن", "فاعولن", "مفاعيلن", "مستفعلن", "فاعلاتن", "وفعولن"} <= FEET
    assert not any(spells(w) for w in FEET)
    assert all(spells(w) for w in ("وطن", "فعل", "فاعل", "مفعول", "متن", "معلن", "فأعلن", "في", "من", "مستقبل", "فعلنا"))


def test_a_model_that_copies_the_feet_is_asked_again_without_them():
    from qareed.providers.base import Provider
    seen, notes = [], []

    class Copier(Provider):
        name, label, local, small, thinking = "c", "c", True, True, "optional"

        def generate(self, prompt, system=None, temperature=0.7, max_tokens=1024, on_text=None, grammar=None, think=0):
            seen.append(prompt)
            if len(seen) == 1:
                return "العنوان: فَعُولُنْ مَفَاعِيلُنْ\n" + "\n".join(FAKES[:3]) + "\n" + " | ".join(GOOD[0])
            return "\n".join(" | ".join(v) for v in GOOD[1:4])

    r = compose("اكتب قصيدة عن حب الوطن على البحر الطويل", Copier(), Options(think=True, rounds=0, blind=False),
                lambda k, d: notes.append(d["text"]) if k == "note" else None)
    assert len(r.verses) == 4 and "فعولن" not in r.title and "مفاعيلن" not in r.title
    assert any("Rejected 3 verses" in n for n in notes)
    assert "مَفَاعِيلُنْ" in seen[0] and "مَفَاعِيلُنْ" not in seen[1]        # feet for thinking, then none after copying
