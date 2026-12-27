"""HTTP API for the web page. All work (model calls, scanning, reports) happens here in Python;
the page in static/ only sends requests and draws the answers.

Settings for a public deployment (environment variables):
  QAREED_ACCESS_CODE   if set, generating a poem needs this code (the page takes it from ?code= in the link)
  QAREED_MAX_PER_HOUR  cap on poems per hour across all visitors (default: no cap)
  QAREED_PRELOAD       comma-separated providers to get ready at startup, e.g. "own"
  QAREED_MENU          the models offered, in menu order, e.g. "gemini,own,fanar,claude" (default: all usable)
"""
from __future__ import annotations

import collections
import hmac
import json
import logging
import os
import queue
import threading
import time
from importlib import resources

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr

from .. import __version__, report
from ..engine import BY_KEY, LETTER_NAMES, METERS, scan_poem, strip_marks
from ..pipeline.compose import Options, compose, scan_dict
from ..providers import ProviderError, KEY_OWNER, available, resolve, with_key
from ..providers.base import Provider
from ..providers.llamacpp import gpu_requested


class GenerateIn(BaseModel):
    request: str = Field(min_length=2, max_length=600)
    verses: int | None = Field(default=None, ge=1, le=20)
    provider: str | None = None
    meter: str | None = None          # a key from /api/info; overrides the meter named in the request
    rawi: str | None = Field(default=None, max_length=1)
    rounds: int | None = Field(default=None, ge=0, le=3)
    style: str = Field(default="classic", pattern="^(classic|modern)$")
    example: bool | None = None
    blind: bool | None = None
    critic: bool | None = None
    think: bool = False               # models that can think first (Qwen) do so before the draft and each repair
    # The visitor's own key, for the Claude models and Fanar. Used for this poem only: it is never cached,
    # logged or written to the report, and SecretStr keeps it out of printed objects.
    api_key: SecretStr | None = Field(default=None, max_length=400)


class ScanIn(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    meter: str | None = None



log = logging.getLogger("qareed")      # one line per event worth knowing: requests, downloads, model start, results


def _spent(p, before: dict) -> dict | None:
    """Tokens and dollars one poem used, for API models that count them."""
    usage = getattr(p, "usage", None)
    if not usage:
        return None
    d = {k: usage.get(k, 0) - before.get(k, 0) for k in ("input", "output", "calls")}
    cost = p.cost(d) if hasattr(p, "cost") else None
    return {**d, "dollars": round(cost, 4) if cost is not None else None}


def _spent_text(spent: dict | None) -> str:
    if not spent:
        return ""
    money = f", about ${spent['dollars']:.3f}" if spent.get("dollars") is not None else ""
    return f"; {spent['calls']} API calls, {spent['input']:,} tokens in, {spent['output']:,} out{money}"


def _gb(n: float) -> str:
    return f"{n / 1e9:.1f} GB"


def meter_info(m) -> dict:
    f = m.forms[0]
    return {"key": m.key, "ar": m.ar, "feet": m.feet, "miftah": m.miftah, "forms": [x.name for x in m.forms],
            "pattern": [slot[0][0] for slot in f.h1], "foot_names": [slot[0][1] for slot in f.h1]}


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
                log.info("preloading %s", p.name)
                with locks[getattr(p, "lock_key", p.name)]:
                    p.prepare(lambda what, done, total: done == 0 and log.info("%s", what if what == "loading model into memory" else f"downloading {what}"))
                log.info("model ready: %s", p.describe())
            except ProviderError as e:
                log.warning("could not preload %s: %s", name, e)

    threading.Thread(target=preload, daemon=True).start()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return static.joinpath("index.html").read_text(encoding="utf-8")

    app.mount("/static", StaticFiles(directory=str(static)), name="static")

    sample = json.loads(resources.files("qareed.data").joinpath("sample_poem.json").read_text(encoding="utf-8"))

    def check_access(x_access_code: str):
        if code and not hmac.compare_digest(x_access_code.encode(), code.encode()):
            raise HTTPException(401, "access code missing or wrong")
        if per_hour:
            now = time.time()
            while recent and now - recent[0] > 3600:
                recent.popleft()
            if len(recent) >= per_hour:
                raise HTTPException(429, "too many requests this hour; try again later")
            recent.append(now)

    @app.get("/api/info")
    def info():
        p = resolve(default["name"]) if default["name"] else None
        return {"version": __version__, "provider": p.name if p else None, "label": p.describe() if p else None,
                "needs_code": bool(code), "providers": available(), "letters": list(LETTER_NAMES),
                "gpu": gpu_requested(),
                "meters": [meter_info(m) for m in METERS], "sample": sample}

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
        if body.meter and body.meter not in BY_KEY:
            raise HTTPException(400, f"unknown meter {body.meter}")
        if body.rawi and body.rawi not in LETTER_NAMES:
            raise HTTPException(400, f"unknown rhyme letter {body.rawi}")
        offered = {a["name"]: a for a in available()}
        chosen = offered.get(body.provider) if body.provider else None
        own_key = body.api_key.get_secret_value().strip() if body.api_key else ""
        use_own = bool(own_key and chosen and chosen.get("own_key"))
        if body.provider and not use_own and not (chosen and chosen["ready"]):
            if chosen and chosen.get("own_key"):
                raise HTTPException(400, f"enter your {KEY_OWNER[body.provider][0]} API key to use this model")
            raise HTTPException(400, f"the model '{body.provider}' is not offered on this server")
        check_access(x_access_code)
        try:
            p = with_key(body.provider, own_key) if use_own else resolve(body.provider or default["name"])
        except ProviderError as e:
            raise HTTPException(400, str(e))
        # poems on a shared model queue up; a visitor's own key has its own limits, so it waits for nobody
        lock = threading.Lock() if use_own else locks[getattr(p, "lock_key", p.name)]
        events: queue.Queue = queue.Queue()
        cancelled = threading.Event()          # set when the visitor stops or leaves; the poem then stops too

        class Cancelled(Exception):
            pass

        def on_event(kind, d):
            if cancelled.is_set():
                raise Cancelled
            if kind != "done":
                events.put((kind, d))

        def requests_made() -> str:
            """Which outside models answered this poem's requests, and how, for the log (Gemini only, for now)."""
            parts = [x.summary(since.get(id(x), 0)) for x in {id(x): x for x in (p, getattr(p, "aide", p))}.values()
                     if hasattr(x, "summary")]
            return "; ".join(filter(None, parts))

        since: dict[int, int] = {}

        def work():
            t0 = time.time()
            for x in (p, getattr(p, "aide", p)):
                if hasattr(x, "history"):
                    since[id(x)] = len(x.history)
            log.info("poem requested: model %s%s%s\n          %s", p.name, " (visitor's key)" if use_own else "",
                     ", thinking" if body.think and getattr(p, "thinking", None) == "optional" else "", " ".join(body.request.split())[:200])
            try:
                if lock.locked():
                    log.info("waiting: the model is busy with another poem")
                    events.put(("note", {"text": "The model is busy with another poem; yours starts when it finishes."}))
                with lock:
                    last, logged = [0.0], {}
                    began: dict = {}                      # when each download started, and from how many bytes

                    def progress(what, done, total):      # at most a few updates a second, however fast the download
                        now = time.time()
                        if now - last[0] >= 0.4 or (total and done >= total) or done == 0:
                            last[0] = now
                            t, b = began.setdefault(what, (now, done))
                            left = (total - done) * (now - t) / (done - b) if total and done > b and now - t > 3 else None
                            events.put(("download", {"what": what, "done": done, "total": total, "left": left}))
                        if what == "loading model into memory":
                            if done == 0:
                                log.info("loading %s into memory", p.name)
                            return
                        if "did not start" in what:
                            log.info(what)
                            return
                        step = int(done * 10 / total) if total else -1   # log every 10%
                        if logged.get(what) != step:
                            logged[what] = step
                            log.info("downloading %s: %s%s", what, _gb(done), f" of {_gb(total)} ({step * 10}%)" if total else "")

                    was_running = getattr(p, "proc", None) is not None and p.proc.poll() is None
                    p.prepare(progress)
                    if not was_running and getattr(p, "local", False):
                        log.info("model ready: %s", p.describe())
                    opts = Options(count=body.verses, critic=body.critic, blind=body.blind, rounds=body.rounds,
                                   example=body.example, style=body.style, meter=body.meter, rawi=body.rawi, think=body.think)
                    before = dict(getattr(p, "usage", {}) or {})
                    res = compose(body.request, p, opts, on_event)
                    spent = _spent(p, before)
                r = res.to_dict()
                if spent:
                    r["usage"] = spent
                _, hp = report.save(r)
                r["report"] = hp.name
                st = res.stats
                log.info("poem done in %.0f s: %d of %d verses scan, %d of %d repairs kept%s", time.time() - t0,
                         st["verse_ok"], st["verses"], st["repairs_accepted"], st["repairs_tried"],
                         _spent_text(spent))
                if made := requests_made():
                    log.info("          requests: %s", made)
                events.put(("done", r))
            except Cancelled:
                log.info("poem stopped by the visitor after %.0f s", time.time() - t0)
            except ProviderError as e:
                log.warning("poem failed after %.0f s: %s", time.time() - t0, e)
                if made := requests_made():
                    log.info("          requests: %s", made)
                events.put(("error", {"message": str(e)}))
            except Exception as e:                 # report anything else to the page instead of hanging it
                log.exception("poem failed")
                events.put(("error", {"message": f"{type(e).__name__}: {e}"}))
            finally:
                events.put(None)

        threading.Thread(target=work, daemon=True).start()

        def stream():
            try:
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
            finally:
                cancelled.set()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app
