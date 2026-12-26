"""How long until the poem is finished.

A poem is a list of model calls: the draft, a rewrite of every broken verse in each repair round, the blind test
and the critic. Each has an expected size in tokens. The time per token comes from, in this order: the calls
already finished in this run, the speed of the call that is running, earlier poems with the same model on this
machine, and for API models a rough default. With none of these (the first seconds of a model's first poem)
there is no estimate, and the page says so.
"""
from __future__ import annotations

import json
import time
from typing import Callable

from .. import config

VERSE = 62            # tokens in one fully vocalized verse
API_SECONDS = {"draft": 40 / 263, "repair": 30 / 186, "blind": 20 / 248, "critic": 15 / 200, "vowels": 25 / 248}    # per expected token
EVERY = 2.0           # seconds between updates while a call is running


def _file():
    return config.sub("stats") / "speeds.json"


def load(key: str) -> dict:
    try:
        d = json.loads(_file().read_text(encoding="utf-8")).get(key, {})
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def save(key: str, new: dict) -> None:
    """Average with what was known, so one odd poem doesn't dominate. Losing the file only costs an estimate."""
    try:
        f = _file()
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        old = data.get(key, {})
        data[key] = {k: round((v + old[k]) / 2 if k in old else v, 5) for k, v in new.items()} | {
            k: v for k, v in old.items() if k not in new}
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(f)
    except OSError:
        pass


class Eta:
    def __init__(self, key: str, api: bool, count: int, rounds: int, k: int, blind: bool, critic: bool,
                 think_draft: int = 0, think_repair: int = 0, vowels: bool = False, batch: bool = False, emit: Callable[[dict], None] = lambda d: None,
                 clock: Callable[[], float] = time.time):
        self.key, self.api, self.count, self.rounds, self.k = key, api, count, rounds, k
        self.blind, self.critic, self.vowels, self.emit, self.clock = blind, critic, vowels, emit, clock
        self.batch = batch                                      # one request repairs every broken verse of a round
        self.hist = load(key)
        share = self.hist.get("think_share", 0.8)               # how much of the thinking allowance gets used
        self.think = {"draft": think_draft * share, "repair": think_repair * share}
        self.fail = self.hist.get("broken", 0.5 if api else 1.0)          # share of draft verses that need repair
        self.stay = self.hist.get("still_broken", 0.5 if api else 0.9)    # share still broken after a round
        self.t0 = clock()
        self.spent: dict[str, list[float]] = {}                 # unit -> [seconds, expected tokens] of finished calls
        self.unit: str | None = None
        self.unit_t0, self.unit_work, self.unit_tokens = 0.0, 0.0, 0
        self.queue = 0                                          # verses still to repair in this round, the running one included
        self.round, self.broken, self.verses = 0, None, 0
        self.after: list[str] = []                              # single calls still to come
        self.last = 0.0

    # ---- sizes and speeds
    def work(self, unit: str, verses: int | None = None) -> float:
        n = self.count if verses is None else verses
        return {"draft": VERSE * n + 15 + self.think["draft"], "repair": VERSE * self.count if self.batch else self.k * (VERSE + self.think["repair"]),
                "blind": VERSE * n, "vowels": VERSE * n, "critic": 200}[unit]

    def _live(self) -> float | None:
        """Seconds per token of the running call, once enough tokens have come for it to mean something."""
        if self.unit and self.unit_tokens >= 25 and self.clock() - self.unit_t0 > 1.5:
            return (self.clock() - self.unit_t0) / self.unit_tokens
        return None

    def per_token(self, unit: str) -> float | None:
        if unit in self.spent:
            s, w = self.spent[unit]
            return s / w
        if (unit in self.hist) and not (self._live() and unit == self.unit):
            return self.hist[unit]
        if self._live():
            return self._live()
        if self.spent and not self.api:                         # same model, another kind of call
            return sum(s for s, _ in self.spent.values()) / sum(w for _, w in self.spent.values())
        return API_SECONDS[unit] if self.api else None

    # ---- what is left
    def left(self) -> float | None:
        total = 0.0
        if self.unit:
            rate, live = self.per_token(self.unit), self._live()
            if live:
                total += max(self.unit_work - self.unit_tokens, 0.05 * self.unit_work) * live
            elif rate is None:
                return None
            else:
                total += max(self.unit_work * rate - (self.clock() - self.unit_t0), 0.1 * self.unit_work * rate)
        broken = self.count * self.fail if self.broken is None else self.broken
        repairs = max(self.queue - (self.unit == "repair"), 0)
        rounds_left = self.rounds - self.round
        carried = broken * (self.stay if self.round else 1.0)
        for _ in range(rounds_left):
            repairs += min(1.0, carried) if self.batch else carried
            carried *= self.stay
        for unit, times in [("repair", repairs)] + [(u, 1) for u in self.after]:
            if times:
                rate = self.per_token(unit)
                if rate is None:
                    return None
                total += times * self.work(unit) * rate
        return total

    def tell(self) -> None:
        self.last = self.clock()
        left = self.left()
        self.emit({"left": None if left is None else round(left, 1), "elapsed": round(self.clock() - self.t0, 1)})

    # ---- the run reports its progress here
    def plan(self) -> None:
        self.after = [u for u, on in (("vowels", self.vowels), ("blind", self.blind), ("critic", self.critic)) if on]

    def start(self, unit: str, verses: int | None = None) -> None:
        self.unit, self.unit_t0, self.unit_tokens = unit, self.clock(), 0
        self.unit_work = self.work(unit, verses)
        if unit in self.after:
            self.after.remove(unit)
        self.tell()

    def token(self, n: int = 1) -> None:
        self.unit_tokens += n
        if self.clock() - self.last >= EVERY:
            self.tell()

    def end(self) -> None:
        if self.unit:
            s = self.spent.setdefault(self.unit, [0.0, 0.0])
            s[0] += self.clock() - self.unit_t0
            s[1] += self.unit_work
            if self.unit == "repair":
                self.queue = max(self.queue - 1, 0)
        self.unit = None

    def skip(self, unit: str) -> None:
        if unit in self.after:
            self.after.remove(unit)

    def scanned(self, broken: int, of: int) -> None:
        self.broken, self.verses, self.draft_broken = broken, of, broken

    def start_round(self, broken: int) -> None:
        self.round += 1
        self.broken = broken
        self.queue = 1 if self.batch else broken

    def no_more_repairs(self) -> None:
        self.round, self.queue = self.rounds, 0

    def remember(self, still_broken: int, think_used: float | None = None) -> None:
        new = {u: s / w for u, (s, w) in self.spent.items() if w and s > 0}
        if self.verses:
            new["broken"] = self.draft_broken / self.verses
        if self.draft_broken and self.round:
            new["still_broken"] = (still_broken / self.draft_broken) ** (1 / self.round)
        if think_used is not None:
            new["think_share"] = min(max(think_used, 0.05), 1.0)
        save(self.key, new)
