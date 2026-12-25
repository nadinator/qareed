"""HTTP API for the web page. All work (model calls, scanning, reports) happens here in Python;
the page in static/ only sends requests and draws the answers.

Settings for a public deployment (environment variables):
  QAREED_ACCESS_CODE   if set, generating a poem needs this code (the page takes it from ?code= in the link)
  QAREED_MAX_PER_HOUR  cap on poems per hour across all visitors (default: no cap)
  QAREED_PRELOAD       comma-separated providers to get ready at startup, e.g. "local"
"""
from __future__ import annotations

import collections
import hmac
import json
import os
import queue
import threading
import time
from importlib import resources

from fastapi import FastAPI, Header, HTTPException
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
    app = FastAPI(title="Qareed", version=__version__, docs_url=None, redoc_url=None)
    default = {"name": provider.name if provider else None}
    locks: dict[str, threading.Lock] = collections.defaultdict(threading.Lock)   # one poem at a time per model
    recent: collections.deque = collections.deque()
    static = resources.files("qareed.server").joinpath("static")
    code = os.environ.get("QAREED_ACCESS_CODE", "")
    per_hour = int(os.environ.get("QAREED_MAX_PER_HOUR", "0") or 0)

    def preload():
        for name in filter(None, (s.strip() for s in os.environ.get("QAREED_PRELOAD", "").split(","))):
            try:
                p = resolve(name)
                with locks[p.name]:
                    p.prepare()
            except ProviderError as e:
                print(f"qareed: could not preload {name}: {e}", flush=True)

    threading.Thread(target=preload, daemon=True).start()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return static.joinpath("index.html").read_text(encoding="utf-8")

    app.mount("/static", StaticFiles(directory=str(static)), name="static")

    @app.get("/api/info")
    def info():
        p = resolve(default["name"]) if default["name"] else None
        return {"version": __version__, "provider": p.name if p else None, "label": p.describe() if p else None,
                "needs_code": bool(code), "providers": available(),
                "meters": [{"key": m.key, "ar": m.ar, "feet": m.feet, "miftah": m.miftah} for m in METERS]}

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
    def generate(body: GenerateIn, x_access_code: str = Header(default="")):
        if code and not hmac.compare_digest(x_access_code.encode(), code.encode()):
            raise HTTPException(401, "access code missing or wrong")
        if per_hour:
            now = time.time()
            while recent and now - recent[0] > 3600:
                recent.popleft()
            if len(recent) >= per_hour:
                raise HTTPException(429, "too many poems this hour; try again later")
            recent.append(now)
        try:
            p = resolve(body.provider or default["name"])
        except ProviderError as e:
            raise HTTPException(400, str(e))
        events: queue.Queue = queue.Queue()

        def work():
            try:
                if locks[p.name].locked():
                    events.put(("note", {"text": "النموذج مشغول بقصيدة أخرى، طلبك في الانتظار."}))
                with locks[p.name]:
                    p.prepare(lambda what, done, total: events.put(("download", {"what": what, "done": done, "total": total})))
                    res = compose(body.request, p, Options(count=body.verses, critic=body.critic, blind=body.blind),
                                  lambda kind, d: kind != "done" and events.put((kind, d)))
                r = res.to_dict()
                _, hp = report.save(r)
                r["report"] = hp.name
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
                if kind == "draft_text" and events.qsize() > 2:   # skip stale draft updates when behind
                    continue
                yield f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app
