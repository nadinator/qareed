"""Terminal look: theme, Arabic display, the banner, live status lines and the poem view."""
from __future__ import annotations

import math
import os
import shutil
import sys
import time
import unicodedata

from rich.cells import cell_len
from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

ACCENT = "#d97757"          # warm clay
GOLD = "#e0b25b"
OK = "#7fb77e"
BAD = "#e5636a"
WARN = "#e0b25b"
DIM = "grey58"
FAINT = "grey35"

console = Console(highlight=False, soft_wrap=False)

# ---------------------------------------------------------------- Arabic in terminals
# Most terminals print Arabic left-to-right and unjoined. Unless the terminal is known to do the
# Unicode bidi algorithm itself, Qareed shapes the letters and reorders each line before printing.
# QAREED_BIDI=native|convert overrides the guess.


def _bidi_mode() -> str:
    forced = os.environ.get("QAREED_BIDI", "").lower()
    if forced in ("native", "convert"):
        return forced
    if os.environ.get("TERM_PROGRAM") == "Apple_Terminal" or os.environ.get("KONSOLE_VERSION") \
            or os.environ.get("VTE_VERSION") or os.environ.get("MLTERM"):
        return "native"
    return "convert"


BIDI = _bidi_mode()
_reshaper = None
PAIRS = ("()", "[]", "{}", "«»", "<>")
MIRROR = str.maketrans("".join(PAIRS), "".join(p[::-1] for p in PAIRS))


def _is_mark(ch: str) -> bool:
    return unicodedata.category(ch) in ("Mn", "Me")


def _base(text: str) -> str:
    """The direction of a line is that of its first letter, as in the Unicode bidi algorithm."""
    kind = next((k for k in map(unicodedata.bidirectional, text) if k in ("L", "R", "AL")), "R")
    return "L" if kind == "L" else "R"


def _mirror(vis: list[str], base: str) -> list[str]:
    """Brackets around Arabic come out of the reordering back to front; those around English are already right."""
    for a, b in PAIRS:
        opened, closed = [], []
        for i, ch in enumerate(vis):
            if ch == a and closed:
                j = closed.pop()
                vis[i], vis[j] = b, a
            elif ch == a:
                opened.append(i)
            elif ch == b and opened:
                opened.pop()
            elif ch == b:
                closed.append(i)
        if base == "R":
            for i in opened + closed:
                vis[i] = vis[i].translate(MIRROR)
    return vis


def ar(text: str) -> str:
    """A string ready to print: unchanged on bidi-aware terminals, shaped and reordered elsewhere."""
    if BIDI == "native" or not any("\u0600" <= c <= "\u06ff" for c in text):
        return text
    global _reshaper
    try:
        import arabic_reshaper
        from bidi import get_display
    except ImportError:
        return text
    if _reshaper is None:
        _reshaper = arabic_reshaper.ArabicReshaper(configuration={"delete_harakat": False, "support_ligatures": True})
    base = _base(text)
    vis = get_display(_reshaper.reshape(text), base_dir=base)
    # reordering puts each combining mark before its letter: move it back after the letter
    out, marks = [], []
    for ch in vis:
        if _is_mark(ch):
            marks.append(ch)
        else:
            out.append(ch)
            out.extend(marks)
            marks = []
    out.extend(marks)
    return "".join(_mirror(out, base))


def log_lines(text: str, width: int | None = None) -> str:
    """A log message ready to print. Arabic is wrapped here, because a terminal would wrap a reordered line from its end."""
    if BIDI == "native":
        return text
    width = (width or shutil.get_terminal_size().columns) - 1
    out = []
    for line in text.split("\n"):
        body = line.lstrip()
        pad = line[:len(line) - len(body)]
        if _base(body) == "L" or cell_len(line) <= width:
            out.append(pad + ar(body))
            continue
        row = ""
        for word in body.split():
            if row and cell_len(f"{pad}{row} {word}") > width:
                out.append(pad + ar(row))
                row = ""
            row = f"{row} {word}" if row else word
        out.append(pad + ar(row))
    return "\n".join(out)


def rtl(segments: list[tuple[str, str]], sep: str = " ", sep_style: str = FAINT) -> Text:
    """Coloured right-to-left line from (text, style) segments given in reading order."""
    t = Text(justify="right", no_wrap=True, overflow="ellipsis")
    order = segments if BIDI == "native" else list(reversed(segments))
    for n, (s, style) in enumerate(order):
        if n:
            t.append(sep, style=sep_style)
        t.append(ar(s) if BIDI == "convert" else s, style=style)
    return t


def ar_text(s: str, style: str = "", justify: str = "right") -> Text:
    return Text(ar(s), style=style, justify=justify, no_wrap=True, overflow="ellipsis")


# ---------------------------------------------------------------- banner

LOGO = [
    "  ██████   █████  ██████  ███████ ███████ ██████  ",
    " ██    ██ ██   ██ ██   ██ ██      ██      ██   ██ ",
    " ██    ██ ███████ ██████  █████   █████   ██   ██ ",
    " ██ ▄▄ ██ ██   ██ ██   ██ ██      ██      ██   ██ ",
    "  ██████  ██   ██ ██   ██ ███████ ███████ ██████  ",
    "     ▀▀                                           ",
]


def _blend(a: str, b: str, t: float) -> str:
    pa, pb = [int(a[i:i + 2], 16) for i in (1, 3, 5)], [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(pa, pb))


def banner(version: str, provider_label: str, cwd_note: str = "") -> RenderableType:
    logo = Text()
    for row in LOGO:
        for i, ch in enumerate(row):
            logo.append(ch, style=_blend(ACCENT, GOLD, i / max(1, len(row) - 1)))
        logo.append("\n")
    logo.rstrip()
    info = Table.grid(padding=(0, 1))
    info.add_column(style=DIM)
    info.add_column()
    info.add_row("model", Text(provider_label, style="bold"))
    info.add_row("try", Text.assemble(ar("اكتب قصيدة عن حب الوطن على البحر الطويل"), style=GOLD))
    info.add_row("help", Text("/help for commands · /scan to check your own verses · Ctrl+C to stop", style=DIM))
    if cwd_note:
        info.add_row("saves", Text(cwd_note, style=DIM))
    title = Text.assemble(("✻ ", ACCENT), ("Qareed ", "bold"), (f"v{version}", DIM), ("  ·  ", FAINT),
                          (ar("قريض: مولّد الشعر العربي الموزون"), GOLD))
    return Panel(Group(logo, Text(""), info), title=title, title_align="left", border_style=ACCENT,
                 padding=(1, 2), expand=False)


# ---------------------------------------------------------------- live status line


class Shimmer:
    """A status line in the style of agent CLIs: spinner, a light sweeping over the label, elapsed time."""

    FRAMES = "✶✸✹✺✹✷"

    def __init__(self, label: str, arabic: bool = False):
        self.label, self.arabic, self.start, self.detail = label, arabic, time.time(), ""

    def set(self, label: str, arabic: bool = False, detail: str = ""):
        self.label, self.arabic, self.detail = label, arabic, detail

    def __rich__(self) -> Text:
        now = time.time() - self.start
        shown = ar(self.label) if self.arabic else self.label
        t = Text()
        t.append(self.FRAMES[int(now * 8) % len(self.FRAMES)] + " ", style=ACCENT)
        n = max(1, len(shown))
        pos = (now * 14) % (n + 12) - 6
        for i, ch in enumerate(shown):
            glow = max(0.0, 1 - abs(i - (n - 1 - pos if self.arabic else pos)) / 5)
            t.append(ch, style=_blend("#a0806c", "#fff1e6", glow))
        t.append(f"  ({math.floor(now)}s", style=DIM)
        if self.detail:
            t.append(f" · {self.detail}", style=DIM)
        t.append(" · ctrl+c to stop)", style=DIM)
        return t


def step(done: bool, label: str, note: str = "", arabic: bool = False) -> Text:
    t = Text()
    t.append("⏺ " if done else "⎿ ", style=OK if done else DIM)
    t.append(ar(label) if arabic else label, style="bold" if done else "")
    if note:
        t.append("  " + note, style=DIM)
    return t


# ---------------------------------------------------------------- poem view


def foot_segments(h: dict) -> list[tuple[str, str]]:
    segs = []
    for f in h["feet"]:
        if f["errors"]:
            segs.append((f["allowed"][0] if f["allowed"] else f["name"], f"bold underline {BAD}"))
        else:
            segs.append((f["name"], WARN if f["zihaf"] else OK))
    return segs


def poem_view(scan: dict, title: str = "", flags: list[dict] | None = None, feet: bool = True,
              subtitle: str = "") -> RenderableType:
    rows = Table.grid(padding=(0, 2), expand=True)
    rows.add_column(justify="left", width=6, no_wrap=True)
    rows.add_column(justify="right", ratio=1)
    flags = flags or []
    for i, v in enumerate(scan["verses"]):
        mark = Text("✓", style=OK) if v["verse_ok"] else Text("✗", style=BAD) if not v["ok"] else Text("~", style=WARN)
        fl = next((f for f in flags if f["verse"] == i), None)
        tags = Text()
        if fl and fl.get("blind") is False and v["ok"]:
            tags.append(" ⚑", style=WARN)
        if fl and fl["original"]["flagged"]:
            tags.append(" ≈", style=BAD)
        num = Text.assemble((f"{i + 1:>2} ", DIM), mark, tags)
        lines = []
        for k, h in enumerate(v["hemis"]):
            lines.append(ar_text(h["text"], style="bold" if k == 0 else ""))
            if feet:
                lines.append(rtl(foot_segments(h), sep=" · "))
        rows.add_row(num, Group(*lines))
        if i < len(scan["verses"]) - 1:
            rows.add_row("", Text(""))
    rh = scan.get("rhyme")
    head = [f"{scan['meter_ar']}" + ("" if scan["form"] == "تام" else f" {scan['form']}")]
    if rh:
        head.append(f"الروي {rh['rawi_name']} {rh['vowel_name']}")
    cap = rtl([(" · ".join(head), GOLD), (scan["miftah"], DIM)], sep="   ")
    title_t = Text.assemble(("✻ ", ACCENT), (ar(title), "bold")) if title else None
    return Panel(Group(cap, Text(""), rows), title=title_t, title_align="right", subtitle=subtitle,
                 subtitle_align="left", border_style=FAINT, padding=(1, 2))


def legend() -> Text:
    return Text.assemble(("✓ ", OK), ("ok  ", DIM), ("~ ", WARN), ("rhyme off  ", DIM), ("✗ ", BAD), ("broken  ", DIM),
                         ("⚑ ", WARN), ("check vowels  ", DIM), ("≈ ", BAD), ("near a corpus verse  ", DIM),
                         ("feet: ", DIM), ("regular ", OK), ("zihaf ", WARN), ("broken", BAD))


def stats_line(stats: dict, timings: dict) -> Text:
    def pct(x):
        return f"{round(100 * x)}%"
    t = Text()
    t.append(f"{stats['verse_ok']}/{stats['verses']} verses pass", style=OK if stats["verse_ok"] == stats["verses"] else WARN)
    t.append(f" · meter {pct(stats['meter_accuracy'])} · rhyme {pct(stats['rhyme_consistency'])}", style=DIM)
    if stats["repairs_tried"]:
        t.append(f" · repaired {stats['repairs_accepted']}/{stats['repairs_tried']}", style=DIM)
    if stats["blind_review"]:
        t.append(f" · {stats['blind_review']} to review ⚑", style=WARN)
    if stats["corpus_overlap"]:
        t.append(f" · {stats['corpus_overlap']} close to corpus ≈", style=BAD)
    t.append(f" · {timings.get('total', 0):.0f}s", style=DIM)
    return t


def duration(s: float) -> str:
    """A length of time as precise as an estimate deserves: 40 s, 2 min 30 s, 12 min."""
    if s < 90:
        return f"{max(5, round(s / 5) * 5)} s"
    if s < 300:
        m, r = divmod(round(s / 30) * 30, 60)
        return f"{m} min" + (f" {r} s" if r else "")
    return f"{round(s / 60)} min"


def is_tty() -> bool:
    return sys.stdout.isatty()
