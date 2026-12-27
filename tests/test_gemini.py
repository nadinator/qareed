"""Gemini on the free tier: few requests, one repair request a round, and a next model when one runs out. A fake API."""
import json

import httpx
import pytest

from qareed import providers
from qareed.engine import scan_poem
from qareed.pipeline import eta as eta_mod
from qareed.pipeline.compose import Options, compose, numbered_verses, parse_verse
from qareed.providers import gemini as gem
from qareed.providers.base import ProviderError
from qareed.providers.gemini import Gemini

KEY = "AIzaVISITORSECRET-123"
ASK = "اكتب قصيدة عن حب الوطن على البحر الطويل"
# What the Gemini chatbot wrote on 26 December 2026: verses 1 and 4 scan, the others break in the second hemistich.
DRAFT = """أُحِبُّكَ يا وَطْناً تَسَامَتْ رِبَاعُهُ | وَمَا زَالَ فِي قَلْبِي مَقَامُكَ أَرْفَعُ
بِحُبِّكَ يَا أَرْضَ الْكَرَامَةِ أَهْتَدِي | وَفِي ظِلِّكَ الْوَارِفِ الْأَمَانِي تَسْطَعُ
تَرَعْرَعْتُ فِي أَحْضَانِ مَجْدِكَ يَافِعاً | وَمِنْ مَاءِ عِزِّكَ صِرْتُ أَرْوَى وَأَكْرَعُ
إِذَا جَنَّ لَيْلٌ فَاضَ شَوْقِي لِسَهْلِهِ | وَإِنْ لَاحَ صُبْحٌ فَالدِّيَارُ تُشَعْشِعُ
سَأَبْقَى وَفِيّاً مَا حَيِيتُ لِتُرْبِهِ | وَلَا لَنْ أُبَدِّلَ عَنْ ثَرَاهُ وَأَجْزَعُ
فَيَا رَبِّ فَاحْفَظْهُ مِنَ السُّوءِ دَائِماً | وَأَدِمْ عَلَيْهِ الْخَيْرَ وَالْعِزَّ يَجْمَعُ"""
# Hand-written repairs, for the fake API to answer with.
FIX = {2: "بِحُبِّكَ يَا أَرْضَ الْكَرَامَةِ أَهْتَدِي | وَفِي ظِلِّكَ الْمَمْدُودِ نُورُكَ يَسْطَعُ",
       3: "تَرَعْرَعْتُ فِي أَحْضَانِ مَجْدِكَ يَافِعاً | وَمِنْ مَاءِ عِزٍّ فِيكَ أَرْوَى وَأَكْرَعُ",
       5: "سَأَبْقَى وَفِيّاً مَا حَيِيتُ لِتُرْبِهِ | وَلَسْتُ أَبِيعُ الْأَرْضَ لَا لَسْتُ أَجْزَعُ",
       6: "فَيَا رَبِّ فَاحْفَظْهُ مِنَ السُّوءِ دَائِماً | وَزِدْهُ مِنَ الْخَيْرِ الَّذِي الْعِزَّ يَجْمَعُ"}


def sse(text, reason="stop"):
    parts = [text[i:i + 40] for i in range(0, len(text), 40)]
    rows = [{"choices": [{"delta": {"content": p}}]} for p in parts] + [{"choices": [{"delta": {}, "finish_reason": reason}]}]
    return httpx.Response(200, text="".join(f"data: {json.dumps(r)}\n\n" for r in rows) + "data: [DONE]\n\n")


def limit(kind, delay="0.01"):
    return httpx.Response(429, json=[{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": f"quota for {KEY}", "details": [
        {"violations": [{"quotaId": f"GenerateRequests{kind}PerProjectPerModel-FreeTier"}]}, {"retryDelay": f"{delay}s"}]}}])


class Api:
    """`answers[model]` is a list of texts or responses, used in order; the last one repeats."""

    def __init__(self, **answers):
        self.answers = {k.replace("_", "-"): list(v) for k, v in answers.items()}
        self.asked, self.bodies, self.auth = [], [], set()

    def __call__(self, req):
        body = json.loads(req.content)
        assert req.url.path == "/v1beta/openai/chat/completions"
        self.auth.add(req.headers["authorization"])
        self.asked.append(body["model"])
        self.bodies.append(body)
        a = self.answers[body["model"]]
        a = a.pop(0) if len(a) > 1 else a[0]
        return sse(a) if isinstance(a, str) else a


def make(api, models=("best", "second"), aides=("lite",)):
    return Gemini(KEY, "https://g.test/v1beta/openai", list(models), list(aides), transport=httpx.MockTransport(api))


@pytest.fixture(autouse=True)
def fast(monkeypatch, tmp_path):
    waits = []
    monkeypatch.setattr(gem.time, "sleep", waits.append)
    return waits


def run(p, **o):
    events = []
    o = {"count": 6, "blind": False, "critic": False, "example": False, **o}
    r = compose(ASK, p, Options(**o), lambda k, d: events.append((k, d)))
    return r, events


def test_the_real_gemini_draft_scans_as_measured():
    s = scan_poem([parse_verse(l) for l in DRAFT.splitlines()], meter="taweel")
    assert [s.verse_ok(i) for i in range(6)] == [True, False, False, True, False, False]


def test_a_round_repairs_every_broken_verse_in_one_request():
    api = Api(best=[DRAFT, "\n".join(f"{n}) {v}" for n, v in FIX.items())])
    r, ev = run(make(api))
    assert r.stats["verse_ok"] == 6 and api.asked == ["best", "best"]                  # a draft, then one repair request
    ask = api.bodies[1]["messages"][-1]["content"]
    assert all(f"البيت {n}:" in ask for n in FIX) and "البيت 1:" not in ask and "البيت 4:" not in ask
    assert [d["verses"] for k, d in ev if k == "repair_start"] == [[1, 2, 4, 5]]
    assert sum(k == "repair_done" and d["accepted"] for k, d in ev) == 4
    assert "temperature" not in api.bodies[0] and api.bodies[0]["max_tokens"] >= 16000 and api.bodies[0]["reasoning_effort"] == "medium"
    assert api.auth == {f"Bearer {KEY}"}


def test_a_poem_never_needs_more_than_four_requests():
    api = Api(best=[DRAFT, "لا أستطيع"], lite=[DRAFT])                                 # repairs that never help
    r, _ = run(make(api), blind=True, rounds=2)
    assert api.asked == ["best", "best", "best", "lite"] and r.stats["verse_ok"] == 2     # the draft is kept


def test_worse_repairs_are_refused_and_missing_ones_are_kept():
    worse = {**FIX, 3: "تَرَعْرَعْتُ فِي أَرْضٍ جَمِيلَةٍ جِدًّا | وَشَرِبْتُ مِنْ مَائِهَا الْعَذْبِ فَأَكْرَعُ"}
    del worse[6]
    r, _ = run(make(Api(best=[DRAFT, "\n".join(f"{n}) {v}" for n, v in worse.items())])), rounds=1)
    assert r.stats["verse_ok"] == 4
    assert r.verses[2] == parse_verse(DRAFT.splitlines()[2]) and r.verses[5] == parse_verse(DRAFT.splitlines()[5])


@pytest.mark.parametrize("line", ["2) {}", "٢) {}", "**2)** {}", "2. {}", "2- {}", "{}"])
def test_numbered_answers_are_read(line):
    assert numbered_verses(line.format(FIX[2]), [1]) == {1: parse_verse(FIX[2])}


def test_numbers_that_were_not_asked_for_are_not_used():
    assert numbered_verses(f"4) {FIX[2]}\n3) {FIX[3]}", [1, 2]) == {2: parse_verse(FIX[3])}


def test_daily_limit_moves_to_the_next_model_without_waiting(fast):
    api = Api(best=[limit("PerDay")], second=[DRAFT])
    p = make(api)
    r, ev = run(p, rounds=0)
    assert api.asked == ["best", "second"] and not fast and len(r.verses) == 6
    assert any("no free requests left today" in d["text"] for k, d in ev if k == "note")
    run(p, rounds=0)
    assert api.asked == ["best", "second", "second"]                                   # doesn't ask the empty model again


def test_minute_limit_waits_as_long_as_google_says(fast):
    api = Api(best=[limit("PerMinute", "31.5"), DRAFT])
    r, ev = run(make(api), rounds=0)
    assert api.asked == ["best", "best"] and fast == [32.5]
    assert any("Waiting" in d["text"] for k, d in ev if k == "note")


def test_running_out_in_the_middle_keeps_the_draft():
    api = Api(best=[DRAFT, limit("PerDay")], second=[limit("PerDay")])
    r, ev = run(make(api))
    assert r.stats["verse_ok"] == 2 and len(r.verses) == 6
    assert any("repairs stopped" in d["text"] and "Doha" in d["text"] for k, d in ev if k == "note")


def test_errors_are_clear_and_never_show_the_key():
    bad = httpx.Response(400, json=[{"error": {"message": "API key not valid. Please pass a valid API key.", "status": "INVALID_ARGUMENT"}}])
    with pytest.raises(ProviderError, match="rejected the API key"):
        make(Api(best=[bad])).generate("x")
    with pytest.raises(ProviderError) as e:
        make(Api(best=[httpx.Response(403, json={"error": {"message": f"denied for {KEY}"}})])).generate("x")
    assert KEY not in str(e.value) and "denied" in str(e.value)
    with pytest.raises(ProviderError) as e:
        make(Api(best=[limit("PerDay")], second=[httpx.Response(404, text="no such model")])).generate("x")
    assert "no free requests left today" in str(e.value) and "not available" in str(e.value) and KEY not in str(e.value)


def test_an_answer_that_was_all_thinking_goes_to_the_next_model():
    api = Api(best=[sse("", "length")], second=["مرحبا"])
    assert make(api).generate("x") == "مرحبا" and api.asked == ["best", "second"]


def test_menu_key_and_auto_choice(monkeypatch):
    for v in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "QAREED_PROVIDER"):
        monkeypatch.delenv(v, raising=False)
    entry = next(p for p in providers.available() if p["name"] == "gemini")
    assert entry["own_key"] and not entry["ready"] and entry["thinking"] == "always"
    with pytest.raises(ProviderError, match="aistudio"):
        providers.resolve("gemini")
    with pytest.raises(ProviderError, match="Gemini API key"):
        providers.with_key("gemini", "two words")
    p = providers.with_key("gemini", KEY)
    assert p.models[0] == "gemini-3.8-flash" and p.effort == "medium" and p.aide is not p and KEY not in p.describe() + repr(p)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    assert providers.resolve(None).name == "gemini"


def test_time_estimate_counts_one_repair_request_a_round():
    e = eta_mod.Eta("t-batch", True, 6, 2, 1, False, False, batch=True, clock=lambda: 0.0)
    e.plan(); e.scanned(4, 6); e.start_round(4)
    one = e.work("repair") * e.per_token("repair")
    assert e.queue == 1 and e.left() == pytest.approx(2 * one)          # this round and the next, whatever the number of verses
    e.start("repair"); e.end()
    assert e.queue == 0


def test_a_model_that_stays_silent_is_skipped():
    def api(req):
        if json.loads(req.content)["model"] == "best":
            raise httpx.ReadTimeout("silent", request=req)
        return sse("مرحبا")
    p = make(api)
    notes = []
    p.on_note = notes.append
    assert p.generate("x") == "مرحبا" and p.model == "second" and "no answer within 4 minutes" in notes[0]


def test_no_connection_at_all_says_so():
    def api(req):
        raise httpx.ConnectTimeout("no route", request=req)
    with pytest.raises(ProviderError, match="internet connection"):
        make(api).generate("x")


def test_thinking_is_bounded():
    api = Api(best=["مرحبا"])
    make(api).generate("x")
    assert api.bodies[0]["reasoning_effort"] == "medium" and api.bodies[0]["max_tokens"] == 16000


def test_a_busy_model_is_skipped_at_once_and_for_a_while(fast):
    busy = httpx.Response(503, json=[{"error": {"code": 503, "status": "UNAVAILABLE",
                                                "message": "This model is currently experiencing high demand."}}])
    api = Api(best=[busy], second=["مرحبا"])
    p = make(api)
    assert p.generate("x") == "مرحبا" and p.generate("y") == "مرحبا"
    assert api.asked == ["best", "second", "second"] and not fast          # no waiting, no second try of the busy one


def test_the_log_shows_each_request(caplog, monkeypatch):
    import logging
    monkeypatch.setattr(gem, "TICK", 0.05)                   # the heartbeat while Google is silent
    busy = httpx.Response(503, json=[{"error": {"code": 503, "message": f"high demand {KEY}"}}])

    class Slow(Api):
        def __call__(self, req):
            if json.loads(req.content)["model"] == "second":
                import threading
                threading.Event().wait(0.2)                   # time.sleep is switched off in these tests
            return super().__call__(req)
    api = Slow(best=[busy], second=[DRAFT, "\n".join(f"{n}) {v}" for n, v in FIX.items())])
    p = make(api)
    with caplog.at_level(logging.INFO, logger="qareed"):
        r, _ = run(p, rounds=1)
    text = caplog.text
    assert "gemini › best · draft · request:" in text and "HTTP 503 after" in text and "busy, skipped for 15 min" in text
    assert "gemini › second · draft · first text after" in text and "gemini › second · draft · done in" in text
    assert "gemini › best · repair round 1 · skipped: busy at Google" in text
    assert "gemini › second · repair round 1 · done in" in text and "still waiting" in text
    assert KEY not in text
    assert p.summary() == "best: 1 busy; second: 2 ok"
