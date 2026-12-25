"""The web API, with the mock model."""
import json

from fastapi.testclient import TestClient

from qareed.providers.mock import Mock
from qareed.server.app import create_app


def client():
    return TestClient(create_app(Mock()))


def test_page_and_static():
    c = client()
    assert c.get("/").status_code == 200
    assert c.get("/static/app.js").status_code == 200


def test_scan_endpoint():
    c = client()
    r = c.post("/api/scan", json={"text": "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ | بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"})
    assert r.status_code == 200 and r.json()["meter"] == "taweel"
    assert c.post("/api/scan", json={"text": "hello"}).status_code == 400


def test_generate_streams_events(tmp_path, monkeypatch):
    monkeypatch.setenv("QAREED_RESULTS", str(tmp_path))
    c = client()
    kinds, done = [], None
    with c.stream("POST", "/api/generate", json={"request": "اكتب قصيدة عن الوطن على البحر الطويل", "verses": 3}) as r:
        for line in r.iter_lines():
            if line.startswith("event:"):
                kinds.append(line[7:])
            elif line.startswith("data:") and kinds and kinds[-1] == "done":
                done = json.loads(line[5:])
    assert kinds[0] == "request" and kinds[-1] == "done"
    assert done["stats"]["verse_ok"] == 3
    assert list(tmp_path.glob("*.html"))


def test_page_uses_relative_urls():
    # relative URLs let the site run under a path such as /arabic-poetry/ as well as at the root
    c = client()
    page = c.get("/").text + c.get("/static/app.js").text
    assert '"/api' not in page and '"/static' not in page


def test_access_code_and_hourly_cap(monkeypatch):
    monkeypatch.setenv("QAREED_ACCESS_CODE", "s3cret")
    monkeypatch.setenv("QAREED_MAX_PER_HOUR", "1")
    c = client()
    body = {"request": "اكتب بيتين عن الوطن على البحر الطويل", "verses": 2}
    assert c.get("/api/info").json()["needs_code"] is True
    assert c.post("/api/generate", json=body).status_code == 401
    assert c.post("/api/generate", json=body, headers={"X-Access-Code": "nope"}).status_code == 401
    with c.stream("POST", "/api/generate", json=body, headers={"X-Access-Code": "s3cret"}) as r:
        assert r.status_code == 200
        list(r.iter_lines())
    assert c.post("/api/generate", json=body, headers={"X-Access-Code": "s3cret"}).status_code == 429


def test_generate_accepts_page_options():
    c = client()
    info = c.get("/api/info").json()
    assert info["sample"]["verses"] and info["meters"][0]["foot_names"] and "م" in info["letters"]
    body = {"request": "A poem about the homeland", "meter": "taweel", "rawi": "د", "verses": 6, "rounds": 0,
            "style": "modern", "example": False, "blind": False, "critic": False}
    r = c.post("/api/generate", json=body)
    assert r.status_code == 200 and "event: done" in r.text and "Writing the draft" in r.text
    assert c.post("/api/generate", json={**body, "meter": "nope"}).status_code == 400


def test_server_refuses_models_it_does_not_offer(monkeypatch):
    from qareed import config

    monkeypatch.setattr(config, "memory_gb", lambda: 8.3)
    c = client()
    names = {p["name"]: p["ready"] for p in c.get("/api/info").json()["providers"]}
    assert names["qwen-4b"] and not names["qwen-35b"]
    r = c.post("/api/generate", json={"request": "اكتب قصيدة عن الوطن", "provider": "qwen-35b"})
    assert r.status_code == 400


GOOD_KEY = "sk-ant-api03-VISITORSECRET_abc-123"


def _fake_anthropic(monkeypatch, status=200):
    """Route the Claude provider to a fake API that answers with the mock model; returns the requests it saw."""
    import httpx
    import qareed.providers.anthropic as an
    seen, mock = [], Mock()

    def handler(req):
        b = json.loads(req.content)
        seen.append(req.headers["x-api-key"])
        if status != 200:
            return httpx.Response(status, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})
        evs = [{"type": "message_start", "message": {"usage": {"input_tokens": 100}}},
               {"type": "content_block_delta", "delta": {"type": "text_delta", "text": mock.generate(b["messages"][0]["content"], b.get("system"))}},
               {"type": "message_delta", "usage": {"output_tokens": 500}}]
        return httpx.Response(200, content="".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in evs).encode())

    real = an.Claude.__init__
    monkeypatch.setattr(an.Claude, "__init__", lambda self, *a, **k: real(self, *a, **{**k, "transport": httpx.MockTransport(handler)}))
    return seen


def test_visitor_key_is_used_once_and_kept_nowhere(tmp_path, monkeypatch, caplog):
    import logging
    from qareed import providers
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("QAREED_RESULTS", str(tmp_path))
    seen = _fake_anthropic(monkeypatch)
    providers._cache.pop("claude", None)
    caplog.set_level(logging.DEBUG)
    c = client()
    claude = next(p for p in c.get("/api/info").json()["providers"] if p["name"] == "claude")
    assert claude["own_key"] and not claude["ready"]
    body = {"request": "اكتب قصيدة عن الوطن على البحر الطويل", "provider": "claude"}
    r = c.post("/api/generate", json={**body, "api_key": GOOD_KEY})
    assert "event: done" in r.text and seen and set(seen) == {GOOD_KEY}
    assert "VISITORSECRET" not in r.text + caplog.text + c.get("/api/info").text
    saved = [f for f in tmp_path.rglob("*") if f.is_file()]
    assert saved and not any(b"VISITORSECRET" in f.read_bytes() for f in saved)
    assert "claude" not in providers._cache                       # the next visitor can't use it
    n = len(seen)
    r = c.post("/api/generate", json=body)
    assert r.status_code == 400 and "enter your Anthropic API key" in r.text and len(seen) == n


def test_bad_visitor_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("QAREED_RESULTS", str(tmp_path))
    seen = _fake_anthropic(monkeypatch, status=401)
    c = client()
    body = {"request": "اكتب قصيدة عن الوطن على البحر الطويل", "provider": "claude-haiku"}
    for bad in ("hello", "sk-ant-مفتاح-غير-صالح", "sk-ant-abc\r\nX-Evil: 1234567"):
        r = c.post("/api/generate", json={**body, "api_key": bad})
        assert r.status_code == 400 and not seen
    r = c.post("/api/generate", json={**body, "api_key": GOOD_KEY})
    assert "event: error" in r.text and "rejected the API key" in r.text and "VISITORSECRET" not in r.text


def test_visitor_key_still_needs_the_access_code(monkeypatch):
    monkeypatch.setenv("QAREED_ACCESS_CODE", "open-sesame")
    seen = _fake_anthropic(monkeypatch)
    r = client().post("/api/generate", json={"request": "اكتب قصيدة", "provider": "claude", "api_key": GOOD_KEY})
    assert r.status_code == 401 and not seen
