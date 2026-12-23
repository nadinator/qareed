"""HTTP API for the web page. All work (model calls, scanning, reports) happens here in Python;
the page in static/ only sends requests and draws the answers."""
from __future__ import annotations

import json
import queue
import threading
from importlib import resources

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__, report
from ..engine import BY_KEY, METERS, scan_poem, strip_marks
from ..pipeline.compose import Options, compose, scan_dict
from ..providers import ProviderError, available, resolve
from ..providers.base import Provider


class GenerateIn(BaseModel):
    request: str = Field(min_length=2, max_length=600)
    verses: int | None = Field(default=None, ge=1, le=20)
    provider: str | None = None
    critic: bool | None = None
    blind: bool = True


class ScanIn(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    meter: str | None = None


def create_app(provider: Provider | None = None) -> FastAPI:
    app = FastAPI(title="Qareed", version=__version__, docs_url="/api/docs", redoc_url=None)
    state = {"provider": provider}
    lock = threading.Lock()                       # one generation at a time: the local server has one slot
    static = resources.files("qareed.server").joinpath("static")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return static.joinpath("index.html").read_text(encoding="utf-8")

    app.mount("/static", StaticFiles(directory=str(static)), name="static")

    @app.get("/api/info")
    def info():
        p = state["provider"]
        return {"version": __version__, "provider": p.name if p else None, "label": p.describe() if p else None,
                "providers": available(), "meters": [{"key": m.key, "ar": m.ar, "feet": m.feet, "miftah": m.miftah}
                                                     for m in METERS]}

    @app.post("/api/scan")
    def scan(body: ScanIn):
        if body.meter and body.meter not in BY_KEY:
            raise HTTPException(400, f"unknown meter {body.meter}")
        lines = [l for l in body.text.splitlines() if strip_marks(l)]
        try:
            return scan_dict(scan_poem(lines, meter=body.meter))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/generate")
    def generate(body: GenerateIn):
        events: queue.Queue = queue.Queue()

        def work():
            with lock:
                try:
                    p = state["provider"]
                    if body.provider and (p is None or body.provider != p.name):
                        p = resolve(body.provider)
                        events.put(("stage", {"stage": "prepare", "label": "تجهيز النموذج"}))
                        p.prepare(lambda what, done, total: events.put(("download", {"what": what, "done": done, "total": total})))
                        state["provider"] = p
                    if p is None:
                        p = state["provider"] = resolve(None)
                        p.prepare(lambda what, done, total: events.put(("download", {"what": what, "done": done, "total": total})))
                    res = compose(body.request, p, Options(count=body.verses, critic=body.critic, blind=body.blind),
                                  lambda kind, d: kind != "done" and events.put((kind, d)))
                    r = res.to_dict()
                    _, hp = report.save(r)
                    r["report"] = str(hp)
                    events.put(("done", r))
                except ProviderError as e:
                    events.put(("error", {"message": str(e)}))
                except Exception as e:                 # report anything else to the page instead of hanging it
                    events.put(("error", {"message": f"{type(e).__name__}: {e}"}))
                finally:
                    events.put(None)

        threading.Thread(target=work, daemon=True).start()

        def stream():
            while True:
                try:
                    item = events.get(timeout=15)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                if item is None:
                    return
                kind, data = item
                if kind == "draft_text":              # send the draft at most every few chunks
                    if events.qsize() > 2:
                        continue
                yield f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app
