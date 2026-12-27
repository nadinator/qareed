"""The `qareed` command.

  qareed                         interactive session (the default)
  qareed "اكتب قصيدة ..."        write one poem and exit
  qareed scan "بيت | بيت"        scan verses you supply (no model needed)
  qareed serve                   web interface on http://127.0.0.1:8765
  qareed eval | bench | doctor | setup | meters
"""
from __future__ import annotations

import getpass
import json
import os
import sys
import time
import webbrowser
from pathlib import Path
from typing import Optional

import typer
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TimeRemainingColumn, TransferSpeedColumn
from rich.table import Table
from rich.text import Text
from rich.console import Group

from . import __version__, config, report, ui
from .engine import BY_KEY, METERS, scan_poem, split_verse, strip_marks
from .pipeline.compose import Options, compose, scan_dict
from .providers import ProviderError, KEY_OWNER, available, close_all, resolve, with_key

console = ui.console
app = typer.Typer(add_completion=False, no_args_is_help=False, rich_markup_mode=None,
                  help="Qareed: an Arabic poetry generator that checks its own meter and rhyme.")
COMMANDS = {"write", "scan", "serve", "eval", "bench", "doctor", "setup", "meters", "chat", "train"}


from .train.cli import app as train_app  # noqa: E402

app.add_typer(train_app, name="train")

# ---------------------------------------------------------------- shared pieces

class Downloads:
    """Progress bars for first-run downloads; a quiet line for the model loading step."""

    def __init__(self):
        self.progress = Progress(TextColumn("  [bold]{task.description}"), BarColumn(bar_width=36, complete_style=ui.ACCENT),
                                 DownloadColumn(), TransferSpeedColumn(), TimeRemainingColumn(), console=console, transient=False)
        self.tasks: dict[str, int] = {}
        self.started = False

    def __call__(self, what: str, done: int, total: int | None):
        if "did not start" in what:
            self._stop()
            console.print(Text("  ⎿ " + what, style=ui.DIM))
            return
        if what == "loading model into memory":
            if done == 0:
                self._stop()
                console.print(ui.step(False, "loading the model into memory…"))
            return
        if not self.started:
            self.progress.start()
            self.started = True
        if what not in self.tasks:
            self.tasks[what] = self.progress.add_task(what, total=total)
        self.progress.update(self.tasks[what], completed=done, total=total)

    def _stop(self):
        if self.started:
            self.progress.stop()
            self.started = False

    def close(self):
        self._stop()


def prepare(provider) -> None:
    if getattr(provider, "local", False):
        from .providers.llamacpp import binary_cached, model_cached
        if not model_cached(provider.spec):
            console.print(ui.step(True, f"First use of {provider.spec.title}: downloading it",
                                  f"(about {provider.spec.download_gb:g} GB, once; later runs work offline)"))
        elif not binary_cached():
            console.print(ui.step(True, "First run: downloading the llama.cpp runtime", "(once)"))
    d = Downloads()
    try:
        t = time.time()
        provider.prepare(d)
        d.close()
        if getattr(provider, "local", False):
            console.print(ui.step(True, "Model ready", f"{time.time() - t:.0f}s"))
    finally:
        d.close()


def pick(name: Optional[str]):
    """resolve(), asking for a key first if a Claude model or Fanar is chosen and none is set."""
    owner, env = KEY_OWNER.get((name or "").lower(), (None, ""))
    if owner and not os.environ.get(env) and sys.stdin.isatty():
        console.print(Text(f"  This runs on your own {owner} API key. It is used until you quit and is not saved.", style=ui.DIM))
        key = getpass.getpass("  API key (hidden as you type): ").strip()
        if key:
            with_key(name.lower(), key)          # raises if it isn't shaped like a key
            os.environ[env] = key
    return resolve(name)


def get_provider(name: Optional[str]):
    try:
        p = pick(name)
        prepare(p)
        return p
    except ProviderError as e:
        fail(str(e))


def fail(msg: str):
    console.print(Panel(Text(msg), title="[bold]can't continue", border_style=ui.BAD, title_align="left"))
    raise typer.Exit(1)


class LiveRun:
    """Turns pipeline events into the live terminal view."""

    def __init__(self):
        self.status = ui.Shimmer("Reading the request")
        self.draft = ""
        self.left = ""
        self.live = Live(get_renderable=self._render, console=console, refresh_per_second=12, transient=True)
        self.round0: dict | None = None

    def _render(self):
        parts = [self.status]
        if self.left:
            parts.append(Text("  ⎿ " + self.left, style=ui.DIM))
        if self.draft:
            lines = [l for l in self.draft.splitlines() if l.strip()][-8:]
            body = Group(*[ui.ar_text(l, style=ui.DIM) for l in lines])
            parts.insert(0, Panel(body, border_style=ui.FAINT, title=Text("draft", style=ui.DIM), title_align="left"))
        return Group(*parts)

    def __enter__(self):
        self.live.__enter__()
        return self

    def __exit__(self, *a):
        self.live.__exit__(*a)

    def say(self, renderable):
        self.live.console.print(renderable)

    def __call__(self, kind: str, d: dict):
        if kind == "request":
            bits = [f"meter {ui.ar(d['meter_ar'] or '') or 'model picks'}",
                    f"rhyme {ui.ar(d['rawi_name'] or '') or 'model picks'}", f"{d['count']} verses"]
            if d.get("topic"):
                bits.append(f"topic {ui.ar(d['topic'])}")
            self.say(ui.step(True, "Request", " · ".join(bits)))
            self.say(Text(f"  ⎿ {d['provider']}", style=ui.DIM))
            self.status.set("Writing the draft")
        elif kind == "draft_text":
            self.draft = d["text"]
            self.status.detail = f"{len(self.draft)} chars"
        elif kind == "scan":
            s = d["scan"]
            self.round0 = s
            ok = sum(v["verse_ok"] for v in s["verses"])
            self.draft = ""
            self.say(ui.step(True, "Draft written and scanned",
                             f"{ok}/{len(s['verses'])} verses pass on " + ui.ar(s["meter_ar"])))
        elif kind == "stage":
            names = {"repair": "Repairing broken verses", "blind": "Blind re-vocalization test", "critic": "Asking the critic",
                     "draft": "Writing the draft"}
            self.status.set(names.get(d["stage"], d["stage"]))
            self.status.detail = ""
        elif kind == "thinking":
            self.status.detail = f"thinking, {d['tokens']} tokens"
        elif kind == "eta":
            self.left = f"about {ui.duration(d['left'])} left" if d["left"] is not None else ""
        elif kind == "repair_start":
            self.status.detail = f"{len(d['verses'])} verses together" if "verses" in d else f"verse {d['verse'] + 1}"
        elif kind == "repair_done":
            if d["accepted"]:
                self.say(Text.assemble(("  ⎿ ", ui.DIM), (f"verse {d['verse'] + 1}: ", ""), ("fixed", ui.OK),
                                       (f"  ({d['before'][0]:g} → {d['after'][0]:g} broken units)", ui.DIM)))
            else:
                self.say(Text.assemble(("  ⎿ ", ui.DIM), (f"verse {d['verse'] + 1}: ", ""), ("no better candidate, kept", ui.WARN)))
        elif kind == "note":
            self.say(Text("  ⎿ " + ui.ar(d["text"]), style=ui.DIM))


def write_poem(request: str, provider, opts: Options, as_json: bool = False):
    try:
        with LiveRun() as live:
            res = compose(request, provider, opts, live)
    except ProviderError as e:
        console.print(Text(f"✗ {e}", style=ui.BAD))
        return None
    r = res.to_dict()
    if as_json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return res
    jp, hp = report.save(r)
    console.print()
    console.print(ui.poem_view(r["scan"], r["title"], r["flags"], subtitle=f"[{ui.DIM}]{r['provider']}"))
    console.print(" ", ui.stats_line(r["stats"], r["timings"]))
    if r.get("critic") and r["critic"].get("mean"):
        c = r["critic"]
        console.print(Text.assemble(("  critic ", ui.DIM), (f"{c['mean']:.1f}/5", ui.GOLD), ("  ", ""), (ui.ar(c["comment"])[:200], ui.DIM)))
    console.print(Text.assemble(("  saved ", ui.DIM), (str(hp), f"link file://{hp.resolve()} underline")))
    console.print(" ", ui.legend())
    return res


def scan_and_show(lines: list[str], meter: Optional[str] = None):
    verses = [l for l in lines if strip_marks(l)]
    if not verses:
        console.print(Text("Nothing to scan: give one verse per line, hemistichs separated by |", style=ui.WARN))
        return
    try:
        s = scan_poem(verses, meter=meter)
    except ValueError as e:
        console.print(Text(str(e), style=ui.BAD))
        return
    d = scan_dict(s)
    console.print(ui.poem_view(d, "", None))
    t = Table.grid(padding=(0, 2))
    t.add_column(style=ui.DIM)
    t.add_column()
    for row in d["ranking"][:3]:
        t.add_row(f"cost {row['cost']:g}", ui.ar(row["ar"] + ("" if row["form"] == "تام" else " " + row["form"])))
    console.print(Text("  closest meters (broken units across the poem):", style=ui.DIM))
    console.print(t)
    for i, v in enumerate(d["verses"]):
        for e in v["errors"]:
            console.print(Text(f"  {i + 1}: ", style=ui.DIM), ui.ar_text(e, style=ui.BAD, justify="left"))
        for h in v["hemis"]:
            console.print(Text("     ", style=ui.DIM), ui.ar_text(h["arudi"], style=ui.FAINT, justify="left"))


# ---------------------------------------------------------------- commands

@app.command("write")
def cmd_write(request: list[str] = typer.Argument(..., help="the request, in Arabic"),
              provider: Optional[str] = typer.Option(None, "--provider", "-p", help="auto, local (Qwen3.5-9B), qwen-4b, qwen-27b-compact, qwen-35b-compact, qwen-27b, qwen-35b, gemini, fanar, claude, openrouter, openai, ollama, mock"),
              verses: Optional[int] = typer.Option(None, "--verses", "-n"),
              critic: Optional[bool] = typer.Option(None, "--critic/--no-critic"),
              blind: Optional[bool] = typer.Option(None, "--blind/--no-blind"),
              think: bool = typer.Option(False, "--think", help="let a Qwen model think before it writes (much slower)"),
              as_json: bool = typer.Option(False, "--json", help="print the result as JSON")):
    """Write one poem and exit."""
    p = get_provider(provider)
    try:
        res = write_poem(" ".join(request), p, Options(count=verses, critic=critic, blind=blind, think=think), as_json)
    finally:
        close_all()
    raise typer.Exit(0 if res else 1)


@app.command("scan")
def cmd_scan(text: list[str] = typer.Argument(None, help="verses; one per line, hemistichs split by |"),
             file: Optional[Path] = typer.Option(None, "--file", "-f"),
             meter: Optional[str] = typer.Option(None, "--meter", "-m", help="check against this meter (e.g. taweel)")):
    """Scan verses you supply: meter, broken feet, rhyme. No model needed."""
    if file:
        lines = file.read_text(encoding="utf-8").splitlines()
    elif text:
        lines = "\n".join(text).splitlines()
    elif not sys.stdin.isatty():
        lines = sys.stdin.read().splitlines()
    else:
        fail("Give verses as an argument, with --file, or on standard input.")
    scan_and_show(lines, meter)


@app.command("meters")
def cmd_meters():
    """The 16 Khalilian meters, their feet and al-Hilli's mnemonics."""
    t = Table(border_style=ui.FAINT, header_style=ui.DIM, expand=True)
    t.add_column("key", style=ui.DIM, no_wrap=True)
    t.add_column(ui.ar("البحر"), justify="right", style=ui.GOLD, no_wrap=True)
    t.add_column(ui.ar("التفعيلات"), justify="right", no_wrap=True)
    t.add_column(ui.ar("مفتاح الحلي"), justify="right", style=ui.DIM, no_wrap=True)
    for m in METERS:
        t.add_row(m.key, ui.ar(m.ar), ui.ar(m.feet), ui.ar(m.miftah))
    console.print(t)


@app.command("doctor")
def cmd_doctor():
    """Check this machine: Python, model providers, cache, terminal."""
    from .providers.llamacpp import binary_cached, model_cached, platform_suffix
    import platform as pf
    t = Table.grid(padding=(0, 2))
    t.add_column(no_wrap=True)
    t.add_column()
    good = lambda b: Text("✓", style=ui.OK) if b else Text("·", style=ui.DIM)
    t.add_row(good(sys.version_info >= (3, 10)), f"Python {pf.python_version()} on {pf.system()} {pf.machine()}")
    t.add_row(good(bool(platform_suffix())), f"llama.cpp build for this machine: {platform_suffix() or 'none (use Docker or Ollama)'}")
    from .providers.llamacpp import RUNTIME_LABEL, gpu_requested, has_nvidia, runtimes
    t.add_row(good(binary_cached()), "llama.cpp runtime downloaded")
    t.add_row(Text("·", style=ui.DIM), "GPU testing mode: " + ("on (--gpu); tries " + ", then ".join(RUNTIME_LABEL[r.name] for r in runtimes())
                                                                if gpu_requested() else "off (add --gpu to use this machine's GPU)")
              + ("; NVIDIA GPU found" if has_nvidia() else ""))
    for m in config.LOCAL_MODELS:
        t.add_row(good(model_cached(m)), f"{m.title} downloaded ({m.repo} {m.quant}, {m.download_gb:g} GB)")
    if config.memory_gb():
        t.add_row(Text("·", style=ui.DIM), f"memory: {config.memory_gb():.0f} GB")
    t.add_row(Text("·", style=ui.DIM), f"cache folder: {config.home()}")
    for p in available():
        t.add_row(good(p["ready"]), f"provider {p['name']}: {p['label']}" + ("" if p["ready"] else f"  ({p['note']})"))
    try:
        auto = resolve(None).name
    except ProviderError as e:
        auto = f"none ({e})"
    t.add_row(Text("→", style=ui.ACCENT), f"auto picks: {auto}")
    t.add_row(Text("·", style=ui.DIM), f"Arabic display: {ui.BIDI} (set QAREED_BIDI=native or convert if it looks wrong)")
    t.add_row(Text("·", style=ui.DIM), Text.assemble("sample: ", (ui.ar("قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ"), ui.GOLD)))
    console.print(Panel(t, title="[bold]qareed doctor", border_style=ui.FAINT, title_align="left"))


@app.command("setup")
def cmd_setup(provider: str = typer.Option("local", "--provider", "-p")):
    """Download the local runtime and model now instead of on first use."""
    p = get_provider(provider)
    console.print(ui.step(True, "Ready", p.describe()))
    close_all()


@app.command("eval")
def cmd_eval(split: str = typer.Option("test", help="test or train"),
             limit: Optional[int] = typer.Option(None, help="score only the first N verses")):
    """Measure the prosody engine: 36 gold cases, then the MetRec corpus (downloaded on first use)."""
    from .eval.gold import run_gold
    from .eval.metrec import ensure_metrec, evaluate
    g = run_gold()
    ok = sum(c["ok"] for c in g)
    console.print(ui.step(True, "Gold set", f"{ok}/{len(g)} identified and scanned without error"))
    for c in g:
        if not c["ok"]:
            console.print(Text(f"  ✗ want {c['want']} got {c['got']}: ", style=ui.BAD), ui.ar_text(c["verse"], justify="left"))
    d = Downloads()
    ensure_metrec(d)
    d.close()
    with Progress(TextColumn("  [bold]{task.description}"), BarColumn(bar_width=36, complete_style=ui.ACCENT),
                  TextColumn("{task.completed}/{task.total}"), TimeRemainingColumn(), console=console) as pr:
        task = pr.add_task(f"MetRec {split}", total=None)
        out = evaluate(split, limit, on_progress=lambda done, total: pr.update(task, completed=done, total=total))
    t = Table(border_style=ui.FAINT, header_style=ui.DIM)
    for c in ("diacritics", "verses", "meter top-1", "accepted", "false accept"):
        t.add_column(c, justify="right")
    for b, v in out["buckets"].items():
        t.add_row(b, str(v["n"]), f"{100 * v['top1']:.1f}%", f"{100 * v['accepted']:.1f}%", f"{100 * v['false_accept']:.1f}%")
    console.print(t)
    console.print(Text("  top-1: the right meter ranks first · accepted: scans with zero broken units on the right meter ·\n"
                       "  false accept: also scans with zero broken units on some wrong meter", style=ui.DIM))
    path = config.results_dir() / f"engine_eval_{split}{'' if limit is None else f'_{limit}'}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    console.print(Text(f"  saved {path}", style=ui.DIM))


BENCH = ["اكتب قصيدة من أربعة أبيات عن حب الوطن على البحر الطويل",
         "اكتب أربعة أبيات عن البحر والسفر على البحر الكامل",
         "اكتب أربعة أبيات في الحكمة على البحر البسيط",
         "اكتب أربعة أبيات عن الأم على البحر الوافر",
         "اكتب أربعة أبيات عن المطر على البحر المتقارب",
         "اكتب أربعة أبيات عن الصداقة على البحر الرمل"]


@app.command("bench")
def cmd_bench(provider: Optional[str] = typer.Option(None, "--provider", "-p"),
              n: int = typer.Option(3, "--n", help="how many of the six benchmark requests to run")):
    """Generate the benchmark requests and measure the draft against the repaired poem."""
    p = get_provider(provider)
    rows = []
    try:
        for req in BENCH[:max(1, min(n, len(BENCH)))]:
            console.print(Text.assemble(("❯ ", ui.ACCENT), ui.ar(req)))
            first = {}
            with LiveRun() as live:
                def ev(kind, d, live=live):
                    if kind == "scan":
                        first["s"] = d["scan"]
                    live(kind, d)
                try:
                    res = compose(req, p, Options(critic=False), ev)
                except ProviderError as e:
                    console.print(Text(f"  ✗ {e}", style=ui.BAD))
                    continue
            s0 = first["s"]
            rows.append({"request": req, "meter": res.meter, "verses": res.stats["verses"],
                         "draft_meter_ok": sum(v["ok"] for v in s0["verses"]),
                         "draft_verse_ok": sum(v["verse_ok"] for v in s0["verses"]),
                         **{k: res.stats[k] for k in ("meter_ok", "verse_ok", "blind_review", "corpus_overlap")},
                         "seconds": round(res.timings["total"], 1)})
            report.save(res.to_dict())
    finally:
        close_all()
    if not rows:
        fail("No benchmark request finished.")
    t = Table(border_style=ui.FAINT, header_style=ui.DIM)
    for c in ("meter", "verses", "draft on meter", "final on meter", "final meter+rhyme", "review ⚑", "seconds"):
        t.add_column(c, justify="right")
    for r in rows:
        t.add_row(ui.ar(BY_KEY[r["meter"]].ar), str(r["verses"]), str(r["draft_meter_ok"]), str(r["meter_ok"]),
                  str(r["verse_ok"]), str(r["blind_review"]), str(r["seconds"]))
    tot = lambda k: sum(r[k] for r in rows)
    t.add_row("total", str(tot("verses")), str(tot("draft_meter_ok")), str(tot("meter_ok")), str(tot("verse_ok")),
              str(tot("blind_review")), f"{tot('seconds'):.0f}", style="bold")
    console.print(t)
    path = config.results_dir() / f"bench_{p.name}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"provider": p.describe(), "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    console.print(Text(f"  saved {path}", style=ui.DIM))


@app.command("serve")
def cmd_serve(port: int = typer.Option(8765, "--port"), provider: Optional[str] = typer.Option(None, "--provider", "-p"),
              host: str = typer.Option("127.0.0.1", "--host"), open_browser: bool = typer.Option(True, "--open/--no-open")):
    """Start the web interface (the browser only renders; all work happens in this Python process)."""
    serve(port, provider, host, open_browser)


def serve(port: int, provider_name: Optional[str], host: str = "127.0.0.1", open_browser: bool = True):
    import socket
    import uvicorn
    from .server.app import create_app
    p = get_provider(provider_name)
    for candidate in [port] + list(range(port + 1, port + 20)):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", candidate)) != 0:
                port = candidate
                break
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"
    console.print(Panel(Text.assemble(("Web interface ", "bold"), (url, f"link {url} underline {ui.GOLD}"),
                                      ("\nmodel: ", ui.DIM), (p.describe(), ""), ("\nCtrl+C to stop", ui.DIM)),
                        border_style=ui.ACCENT, expand=False))
    if open_browser and not os.environ.get("QAREED_NO_BROWSER"):
        try:
            webbrowser.open(url)
        except Exception:
            pass
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S", force=True)
    if os.environ.get("QAREED_LOG", "").lower() == "debug":     # Qareed's own details only, not every library's
        logging.getLogger("qareed").setLevel(logging.DEBUG)
    if sys.stderr.isatty():                      # a log file or `docker logs` keeps the text as it is
        for h in logging.getLogger().handlers:
            plain = h.format
            h.format = lambda record, plain=plain: ui.log_lines(plain(record))
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("qareed").info("serving %s with %s%s", url, p.name, " (GPU testing mode)" if os.environ.get("QAREED_GPU") else "")
    try:
        uvicorn.run(create_app(p), host=host, port=port, log_level="warning")
    finally:
        close_all()


# ---------------------------------------------------------------- interactive session

HELP = [("/scan", "scan verses you paste (finish with an empty line)"), ("/meters", "list the 16 meters"),
        ("/verses N", "verses per poem"), ("/provider NAME", "switch model: local (Qwen3.5-9B), qwen-4b, qwen-27b-compact, qwen-35b-compact, qwen-27b, qwen-35b, gemini, fanar, claude, openrouter, openai, ollama, mock"),
        ("/critic on|off", "model critique after each poem"), ("/blind on|off", "blind re-vocalization check"),
        ("/serve", "open the web interface"), ("/open", "open the last poem's HTML report"),
        ("/doctor", "check this machine"), ("/eval", "measure the prosody engine"), ("/clear", "clear the screen"),
        ("/quit", "leave")]


@app.command("chat", hidden=True)
def interactive(provider: Optional[str] = typer.Option(None, "--provider", "-p")):
    """Interactive session."""
    console.clear()
    try:
        p = pick(provider)
    except ProviderError as e:
        fail(str(e))
    console.print(ui.banner(__version__, p.describe(), str(config.results_dir())))
    console.print()
    try:
        prepare(p)
    except ProviderError as e:
        console.print(Text(f"✗ {e}", style=ui.BAD))
        console.print(Text("  Falling back to /scan only. Fix the above, or try /provider claude with your own API key.",
                           style=ui.DIM))
        p = None
    opts = Options()
    last_html: Optional[Path] = None
    while True:
        try:
            console.print(Text("─" * min(console.width, 100), style=ui.FAINT))
            line = console.input(f"[bold {ui.ACCENT}]❯[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line[1:].partition(" ")
            cmd, arg = cmd.lower(), arg.strip()
            if cmd in ("q", "quit", "exit"):
                break
            elif cmd in ("h", "help", "?"):
                t = Table.grid(padding=(0, 3))
                t.add_column(style=ui.GOLD, no_wrap=True)
                t.add_column(style=ui.DIM)
                for c, d in HELP:
                    t.add_row(c, d)
                t.add_row("anything else", "a request in Arabic, e.g. " + ui.ar("اكتب قصيدة عن الأم على البحر الوافر"))
                console.print(t)
            elif cmd == "scan":
                lines = [arg] if arg else []
                if not arg:
                    console.print(Text("  paste verses, one per line (hemistichs split by |), then an empty line", style=ui.DIM))
                    while True:
                        try:
                            l = console.input("  ")
                        except (EOFError, KeyboardInterrupt):
                            break
                        if not l.strip():
                            break
                        lines.append(l)
                scan_and_show(lines)
            elif cmd == "meters":
                cmd_meters()
            elif cmd == "verses":
                try:
                    opts.count = max(1, min(20, int(arg)))
                    console.print(Text(f"  {opts.count} verses per poem", style=ui.DIM))
                except ValueError:
                    console.print(Text("  usage: /verses 6", style=ui.DIM))
            elif cmd in ("critic", "blind"):
                val = arg.lower() in ("on", "yes", "1", "true")
                setattr(opts, cmd, val)
                console.print(Text(f"  {cmd} {'on' if val else 'off'}", style=ui.DIM))
            elif cmd == "provider":
                if not arg:
                    for a in available():
                        console.print(Text.assemble(("  ✓ " if a["ready"] else "  · ", ui.OK if a["ready"] else ui.DIM),
                                                    (a["name"].ljust(8), "bold"), (a["label"], ""),
                                                    ("" if a["ready"] else f"  ({a['note']})", ui.DIM)))
                    continue
                try:
                    newp = pick(arg)
                    prepare(newp)
                    p = newp
                    console.print(ui.step(True, "Model", p.describe()))
                except ProviderError as e:
                    console.print(Text(f"✗ {e}", style=ui.BAD))
            elif cmd == "serve":
                console.print(Text("  starting the web interface; Ctrl+C returns here", style=ui.DIM))
                try:
                    serve(8765, p.name if p else None)
                except KeyboardInterrupt:
                    pass
                except typer.Exit:
                    pass
            elif cmd == "open":
                if last_html:
                    webbrowser.open(last_html.resolve().as_uri())
                else:
                    console.print(Text("  no poem yet", style=ui.DIM))
            elif cmd == "doctor":
                cmd_doctor()
            elif cmd == "eval":
                try:
                    cmd_eval("test", None)
                except KeyboardInterrupt:
                    console.print(Text("  stopped", style=ui.DIM))
            elif cmd == "clear":
                console.clear()
            else:
                console.print(Text(f"  unknown command /{cmd}; /help lists them", style=ui.DIM))
            continue
        if p is None:
            console.print(Text("  no model is available; /provider to pick one, or /scan to check verses", style=ui.WARN))
            continue
        if not any("\u0600" <= c <= "\u06ff" for c in line):
            console.print(Text("  write the request in Arabic, e.g. ", style=ui.DIM) + Text(ui.ar("اكتب قصيدة عن المطر على البحر الكامل"), style=ui.GOLD))
            continue
        try:
            res = write_poem(line, p, opts)
            if res:
                last_html = sorted(config.results_dir().glob("*.html"))[-1]
        except KeyboardInterrupt:
            console.print(Text("  stopped", style=ui.WARN))
    close_all()
    console.print(Text("  مع السلامة" if ui.BIDI == "native" else "  " + ui.ar("مع السلامة"), style=ui.DIM))


def main():
    if "--gpu" in sys.argv[1:]:                      # testing on a laptop: let llama.cpp use the GPU (any command)
        sys.argv.remove("--gpu")
        os.environ["QAREED_GPU"] = "1"
    args = sys.argv[1:]
    if args[:1] == ["--version"]:
        print(__version__)
        return
    takes_value = {"-p", "--provider", "-n", "--verses"}
    positional = [a for i, a in enumerate(args) if not a.startswith("-") and (i == 0 or args[i - 1] not in takes_value)]
    if not args:
        sys.argv.insert(1, "chat")
    elif args[0] in COMMANDS or args[0] in ("--help", "-h"):
        pass
    elif positional:
        sys.argv.insert(1, "write")                  # qareed [-p mock] "اكتب ..."
    else:
        sys.argv.insert(1, "chat")                   # qareed -p claude
    try:
        app()
    except KeyboardInterrupt:
        close_all()
        console.print(Text("  stopped", style=ui.DIM))
        sys.exit(130)


if __name__ == "__main__":
    main()
