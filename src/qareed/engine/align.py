"""Approximate regular-expression matching of a unit sequence against a meter template.

States are (slot s, allowed form a, position p in that form's pattern). Reading units left to
right, the matcher may match or substitute (cost 0 or 1), delete a unit (cost 1, or 0 if the
unit is optional), insert a template symbol (cost 1), or finish a foot (cost 0). The cheapest
path that reads every unit and finishes the last slot gives the edit cost; its back-pointers
say which foot broke, what was expected and what arrived.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .meters import Slot
from .units import Unit

INF = float("inf")


@dataclass
class Foot:
    slot: int
    name: str = ""             # the allowed form that was matched, e.g. "فَعُولُنْ"
    pattern: str = ""          # its 1/0 pattern
    got: str = ""              # what the hemistich produced for this foot
    units: list[int] = field(default_factory=list)
    errors: int = 0
    allowed: list[str] = field(default_factory=list)
    zihaf: bool = False        # a licensed variant (not the slot's first form) was used


def align(units: list[Unit], slots: list[Slot]) -> tuple[float, list[Foot]]:
    states: list[tuple[int, int, int]] = []
    start: dict[tuple[int, int], int] = {}
    for s, slot in enumerate(slots):
        for a, (pat, _) in enumerate(slot):
            start[s, a] = len(states)
            states += [(s, a, p) for p in range(len(pat) + 1)]
    N, A = len(states), len(units)
    cost = [[INF] * N for _ in range(A + 1)]
    back: list[list[tuple[int, int, str] | None]] = [[None] * N for _ in range(A + 1)]

    def eps(i: int) -> None:
        row, brow = cost[i], back[i]
        for k, (s, a, p) in enumerate(states):
            c = row[k]
            if c == INF:
                continue
            if p < len(slots[s][a][0]):
                if c + 1 < row[k + 1]:
                    row[k + 1], brow[k + 1] = c + 1, (i, k, "ins")
            elif s + 1 < len(slots):
                for a2 in range(len(slots[s + 1])):
                    t = start[s + 1, a2]
                    if c < row[t]:
                        row[t], brow[t] = c, (i, k, "eps")

    for a in range(len(slots[0])):
        cost[0][start[0, a]] = 0
    eps(0)
    for i, u in enumerate(units):
        row, nrow, nback = cost[i], cost[i + 1], back[i + 1]
        dcost = 0 if u.opt else 1
        for k, (s, a, p) in enumerate(states):
            c = row[k]
            if c == INF:
                continue
            if c + dcost < nrow[k]:
                nrow[k], nback[k] = c + dcost, (i, k, "del")
            pat = slots[s][a][0]
            if p < len(pat):
                m = c + (0 if ord(pat[p]) - 48 == u.v else 1)
                if m < nrow[k + 1]:
                    nrow[k + 1], nback[k + 1] = m, (i, k, "sub")
        eps(i + 1)

    last = len(slots) - 1
    finals = [start[last, a] + len(pat) for a, (pat, _) in enumerate(slots[last])]
    k = min(finals, key=lambda f: cost[A][f])
    best = cost[A][k]

    feet = [Foot(s, allowed=[nm for _, nm in slots[s]]) for s in range(len(slots))]
    for f in feet:
        f.pattern, f.name = slots[f.slot][0]
    i = A
    while back[i][k] is not None:
        pi, pk, op = back[i][k]
        s, a, _ = states[k]
        f = feet[s]
        f.pattern, f.name = slots[s][a]
        f.zihaf = a > 0
        if op in ("sub", "del"):
            u = units[pi]
            if op == "sub" or not u.opt:
                f.units.insert(0, pi)
                f.got = str(u.v) + f.got
            if op == "sub":
                ps, pa, pp = states[pk]
                if ord(slots[ps][pa][0][pp]) - 48 != u.v:
                    f.errors += 1
            elif not u.opt:
                f.errors += 1
        elif op == "ins":
            f.errors += 1
        i, k = pi, pk
    return best, feet
