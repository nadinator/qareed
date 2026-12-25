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
