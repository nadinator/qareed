"""Evaluate the engine on MetRec's held-out test split (downloaded from GitHub on first use)."""
from __future__ import annotations

import io
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .. import config
from ..engine import scan_poem

METREC_URL = "https://raw.githubusercontent.com/zaidalyafeai/MetRec/master/baits.zip"
DIAC = re.compile("[\u064b-\u0652]")
LETTER = re.compile("[\u0621-\u064a]")


def density(t: str) -> float:
    """Diacritics per letter: about 0.8 for fully vocalized poetry, near 0 for plain text."""
    return len(DIAC.findall(t)) / max(1, len(LETTER.findall(t)))


def bucket(d: float) -> str:
    return "full" if d >= 0.70 else "partial" if d >= 0.45 else "sparse"


def ensure_metrec(progress=None) -> Path:
    folder = config.sub("metrec")
    if (folder / "test.txt").exists():
        return folder
    from ..providers.download import fetch_bytes
    data = fetch_bytes(METREC_URL, "MetRec corpus", progress)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            base = Path(name).name
            if base in ("train.txt", "test.txt", "labels.txt"):
                (folder / base).write_bytes(z.read(name))
    return folder


def load_split(folder: Path, split: str) -> list[tuple[str, str]]:
    labels = [l.strip() for l in (folder / "labels.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = []
    for line in (folder / f"{split}.txt").read_text(encoding="utf-8").splitlines():
        if " " in line:
            lab, text = line.split(" ", 1)
            rows.append((labels[int(lab)], text))
    return rows


def _score(row: tuple[str, str]) -> tuple[str, str, bool, bool, bool] | None:
    gold, text = row
    parts = [p.strip() for p in text.split("#")]
    if len(parts) != 2:
        return None
    r = scan_poem([parts])
    costs = {k: c for k, _, _, c in r.ranking}
    return (bucket(density(text)), gold, r.meter.key == gold, costs[gold] == 0,
            costs[gold] > 0 and r.ranking[0][3] == 0)


def evaluate(split: str = "test", limit: int | None = None, on_progress=None, workers: int | None = None) -> dict:
    folder = ensure_metrec()
    rows = load_split(folder, split)[:limit]
    stats: dict[str, Counter] = defaultdict(Counter)
    per_meter: dict[str, Counter] = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_score, rows, chunksize=64)):
            if on_progress:
                on_progress(i + 1, len(rows))
            if not res:
                continue
            b, gold, top1, acc, fa = res
            s = stats[b]
            s["n"] += 1; s["top1"] += top1; s["accepted"] += acc; s["false_accept"] += fa
            if b == "full":
                pm = per_meter[gold]
                pm["n"] += 1; pm["top1"] += top1; pm["accepted"] += acc
    out = {"split": split, "buckets": {}, "per_meter_full": {}}
    for b in ("full", "partial", "sparse"):
        s = stats[b]
        if s["n"]:
            out["buckets"][b] = {"n": s["n"], "top1": s["top1"] / s["n"], "accepted": s["accepted"] / s["n"],
                                 "false_accept": s["false_accept"] / s["n"]}
    for k, s in sorted(per_meter.items(), key=lambda kv: -kv[1]["n"]):
        out["per_meter_full"][k] = {"n": s["n"], "top1": s["top1"] / s["n"], "accepted": s["accepted"] / s["n"]}
    return out
