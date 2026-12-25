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
