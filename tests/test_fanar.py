"""Fanar (QCRI): Fanar-Diwan writes, the chat model vocalizes and repairs. All against a fake API."""
import json

import httpx
import pytest

from qareed import providers
from qareed.engine import strip_marks
from qareed.pipeline.compose import Options, compose
from qareed.providers.base import ProviderError
from qareed.providers.fanar import Fanar

POEM = [["سَلَامٌ عَلَى أَرْضٍ نَشَأْتُ بِظِلِّهَا", "وَفِيهَا تَعَلَّمْتُ الْهَوَى فِي الْخَمَائِلِ"],
        ["إِذَا غِبْتُ عَنْهَا ظَلَّ قَلْبِي مُعَلَّقًا", "بِهَا مِثْلَ طَيْرٍ حَنَّ نَحْوَ الْمَنَازِلِ"],
        ["نَمَتْ فِي رُبَاهَا ذِكْرَيَاتِي كَأَنَّهَا", "زُهُورٌ سَقَاهَا الْوَبْلُ بَيْنَ الْجَدَاوِلِ"],
        ["فَيَا وَطَنِي مَهْمَا تَبَاعَدَتِ الْخُطَى", "فَحُبُّكَ بَاقٍ فِي الْحَشَا غَيْرُ زَائِلِ"]]
BARE = [[strip_marks(a), strip_marks(b)] for a, b in POEM]
ASK = "اكتب قصيدة عن حب الوطن على البحر الطويل"
KEY = "fanar-VISITORSECRET-123"


class Api:
    """A fake api.fanar.qa. `poem` is what Diwan returns; `chat` answers the other prompts."""

    def __init__(self, poem, chat=None, poem_status=200):
        self.poem, self.chat, self.poem_status = poem, chat or [], poem_status
        self.poems, self.chats, self.keys = [], [], set()

    def __call__(self, req):
        self.keys.add(req.headers["authorization"])
        body = json.loads(req.content)
        if req.url.path == "/v1/poems/generations":
            self.poems.append(body)
            if self.poem_status != 200:
                return httpx.Response(self.poem_status, json={"error": {"message": f"no access for {KEY}"}})
            text = self.poem.pop(0) if isinstance(self.poem, list) else self.poem
            return httpx.Response(200, json={"id": "x", "poem": text})
        assert req.url.path == "/v1/chat/completions"
        self.chats.append(body)
        text = self.chat.pop(0) if len(self.chat) > 1 else self.chat[0]
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def fanar(api):
    return Fanar(KEY, "https://api.fanar.qa/v1", "Fanar-Diwan", "Fanar-C-2-27B", transport=httpx.MockTransport(api))


def lines(poem, sep=" | "):
    return "\n".join(sep.join(v) for v in poem)


@pytest.mark.parametrize("layout", [
    lambda p: lines(p), lambda p: lines(p, " ... "), lambda p: lines(p, " * "), lambda p: lines(p, "\t"), lambda p: lines(p, "    "),
    lambda p: "\n".join(h for v in p for h in v), lambda p: "\n\n".join("\n".join(v) for v in p),
    lambda p: "حب الوطن\n\n" + "\n".join(h for v in p for h in v),
])
@pytest.mark.parametrize("poem", [POEM, BARE], ids=["vocalized", "bare"])
def test_diwan_layouts_are_read_and_vocalized(layout, poem):
    api = Api(layout(poem), [lines(POEM)])
    r = compose(ASK, fanar(api), Options(blind=False, critic=False, rounds=0))
    assert r.verses == POEM and r.stats["verse_ok"] == 4
    assert api.poems[0]["model"] == "Fanar-Diwan" and "الطويل" in api.poems[0]["prompt"] and "حب الوطن" in api.poems[0]["prompt"]
    assert len(api.chats) == (0 if poem is POEM else 3)            # vowels are only added when they are missing
    assert api.keys == {f"Bearer {KEY}"}


def test_best_reading_wins_and_changed_words_are_refused():
    wrong = [[a, b.replace("الْهَوَى", "الْهَوَا")] for a, b in POEM[:1]] + [["سَلَامٌ عَلَى دَارٍ", "وَأَهْلٍ وَجِيرَانٍ"]]
    flat = [[a.replace("نَشَأْتُ", "نَشَأَتْ"), b] for a, b in POEM[:1]] + POEM[1:]             # a reading that breaks the meter
    api = Api(lines(BARE), [lines(flat), lines(wrong), lines(POEM)])
    r = compose(ASK, fanar(api), Options(blind=False, critic=False, rounds=0))
    assert r.verses == POEM
    notes = []
    api = Api(lines(BARE), [lines(wrong)])                          # no reading keeps the words
    r = compose(ASK, fanar(api), Options(blind=False, critic=False, rounds=0), lambda k, d: notes.append(d["text"]) if k == "note" else None)
    assert [[strip_marks(h) for h in v] for v in r.verses] == BARE and any("kept without vowel marks" in n for n in notes)


def test_short_poem_is_topped_up_with_the_same_rhyme():
    api = Api([lines(POEM[:2]), lines(POEM[2:])], ["x"])
    r = compose(ASK, fanar(api), Options(blind=False, critic=False, rounds=0))
    assert len(r.verses) == 4 and "وقافيتها حرف" not in api.poems[0]["prompt"] and "وقافيتها حرف اللام" in api.poems[1]["prompt"]


def test_key_without_the_poetry_model_falls_back_to_chat():
    notes = []
    api = Api("", ["العنوان: وطن\n" + lines(POEM)], poem_status=403)
    r = compose(ASK, fanar(api), Options(blind=False, critic=False, rounds=0), lambda k, d: notes.append(d["text"]) if k == "note" else None)
    assert r.stats["verse_ok"] == 4 and len(api.poems) == 1
    assert any("can't use Fanar-Diwan" in n and KEY not in n for n in notes)


def test_errors_are_clear_and_never_show_the_key(monkeypatch):
    monkeypatch.setattr("qareed.providers.fanar.time.sleep", lambda s: None)
    for status, text in ((401, "rejected the API key"), (429, "request limit"), (500, "HTTP 500")):
        with pytest.raises(ProviderError) as e:
            fanar(Api("", poem_status=status)).draft_poem("x")
        assert text in str(e.value) and KEY not in str(e.value)


def test_visitor_can_use_their_own_fanar_key(tmp_path, monkeypatch, caplog):
    import logging
    from fastapi.testclient import TestClient
    import qareed.providers.fanar as fm
    from qareed.providers.mock import Mock
    from qareed.server.app import create_app
    monkeypatch.delenv("FANAR_API_KEY", raising=False)
    monkeypatch.setenv("QAREED_RESULTS", str(tmp_path))
    caplog.set_level(logging.DEBUG)
    api, real = Api(lines(POEM), [lines(POEM)]), fm.Fanar.__init__
    monkeypatch.setattr(fm.Fanar, "__init__", lambda self, *a, **k: real(self, *a, **{**k, "transport": httpx.MockTransport(api)}))
    c = TestClient(create_app(Mock()))
    entry = next(p for p in c.get("/api/info").json()["providers"] if p["name"] == "fanar")
    assert entry["own_key"] and not entry["ready"]
    body = {"request": ASK, "provider": "fanar", "critic": False}
    r = c.post("/api/generate", json=body)
    assert r.status_code == 400 and "Fanar API key" in r.text
    r = c.post("/api/generate", json={**body, "api_key": "has spaces in it"})
    assert r.status_code == 400 and not api.poems
    r = c.post("/api/generate", json={**body, "api_key": KEY})
    assert "event: done" in r.text and api.keys == {f"Bearer {KEY}"}
    assert "VISITORSECRET" not in r.text + caplog.text and "fanar" not in providers._cache
    assert not any(b"VISITORSECRET" in f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())
