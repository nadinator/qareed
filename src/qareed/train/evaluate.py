"""Score the base model and the trained model with Qareed's checker, on requests made from held-out poems.

Three ways of writing, all scored the same way:
  base         the untrained model, asked in plain Arabic (its best chance), one poem per request
  trained      the trained model, one poem per request, nothing fixed afterwards
  + checker    the trained model writes each verse `k` times and the checker keeps the best one
Optionally a Qareed provider such as Gemini, draft only, on the first few requests.

The test poems were split off before training, so the model never saw them. The requests also include the
benchmark requests of `qareed bench`, which are written like Hamdy's example.
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

from ..engine import BY_KEY, LETTER_NAMES, Request, parse_request, scan_poem
from ..pipeline.compose import parse_poem, parse_verse, verse_score
from .data import density, digest, read
from .fmt import work_dir

BENCH = ["اكتب قصيدة عن حب الوطن على البحر الطويل",
         "اكتب أربعة أبيات عن البحر والسفر على البحر الكامل",
         "اكتب أربعة أبيات في الحكمة على البحر البسيط",
         "اكتب أربعة أبيات عن الأم على البحر الوافر",
         "اكتب أربعة أبيات عن المطر على البحر المتقارب",
         "اكتب أربعة أبيات عن الصداقة على البحر الرمل"]
COUNT = 4


def requests(data_dir: Path, n: int) -> list[dict]:
    """Up to n requests from test poems, taking the meters in turn, then the benchmark requests."""
    by = defaultdict(list)
    for e in read(data_dir / "test.jsonl"):
        by[e["meter"]].append(e)
    out, meters = [], sorted(by, key=lambda m: -len(by[m]))
    while len(out) < n and any(by.values()):
        for m in meters:
            if by[m] and len(out) < n:
                e = by[m].pop(0)
                out.append({"meter": m, "form": e["form"], "rawi": e["rawi"], "rawi_name": e["rawi_name"],
                            "topic": e.get("title") or e.get("topic"), "count": COUNT, "source": "test poem"})
    for text in BENCH:
        q = parse_request(text)
        out.append({"meter": q.meter, "form": q.form or "تام", "rawi": None, "rawi_name": None, "topic": q.topic,
                    "count": COUNT, "source": "benchmark", "text": text})
    return out


def as_request(p: dict) -> Request:
    return Request(raw=p.get("text", ""), meter=p["meter"], rawi=p["rawi"], count=p["count"], topic=p["topic"],
                   majzu=p["form"] == "مجزوء", mukhalla=p["form"] == "مخلع")


def arabic_request(p: dict) -> str:
    """The same request in plain Arabic, for models that follow instructions."""
    m = BY_KEY[p["meter"]].ar
    meter = {"مجزوء": f"مجزوء {m}", "مخلع": f"مخلع {m}"}.get(p["form"], f"البحر {m}")
    s = f"اكتب قصيدة عمودية فصيحة من {p['count']} أبيات على {meter}"
    if p["rawi_name"]:
        s += f"، قافيتها {p['rawi_name']}"
    if p["topic"]:
        s += f"، موضوعها: {p['topic']}"
    return s + (". اشكل كل حرف شكلًا تامًّا، واكتب كل بيت في سطر واحد: الشطر الأول | الشطر الثاني، دون عنوان أو شرح.")


def score(verses: list[list[str]], p: dict, seen: set[str]) -> dict:
    verses = verses[:p["count"]]
    if not verses:
        return {"verses": 0, "meter_ok": 0, "halves_ok": 0, "broken_units": 0.0, "verse_ok": 0, "copied": 0,
                "density": 0.0, "marks": []}
    s = scan_poem(verses, meter=p["meter"], rawi=p["rawi"], form=None if p["form"] == "تام" else p["form"])
    return {"verses": len(verses), "meter_ok": sum(v.ok for v in s.verses),
            "halves_ok": sum(h.ok for v in s.verses for h in v.hemis),
            "broken_units": round(sum(v.cost for v in s.verses), 1),
            "verse_ok": sum(s.verse_ok(i) for i in range(len(verses))),
            "copied": sum(digest(h) in seen for v in verses for h in v),
            "density": round(density(" ".join(h for v in verses for h in v)), 2),
            "marks": ["✓" if s.verse_ok(i) else "~" if v.ok else "✗" for i, v in enumerate(s.verses)]}


def best_of(model, p: dict, k: int) -> tuple[list[list[str]], int]:
    """Verse by verse: k candidates each, the checker keeps the best. Returns the poem and the candidates tried."""
    q, verses, tried, rawi = as_request(p), [], 0, p["rawi"]
    for i in range(p["count"]):
        texts = model.resample_verse(q, verses + [["", ""]] * (p["count"] - len(verses)), i, k, rawi)
        tried += len(texts)
        best = None
        for t in texts:
            v = parse_verse(t.strip())
            if not v:
                continue
            s = scan_poem(verses + [v], meter=p["meter"], rawi=rawi, form=None if p["form"] == "تام" else p["form"])
            sc = verse_score(s, i)
            if best is None or sc < best[0]:
                best = (sc, v, s)
        if best is None:
            break
        verses.append(best[1])
        if rawi is None and best[2].rhyme:
            rawi = best[2].rhyme.rawi                  # the first verse sets the rhyme for the rest
    return verses, tried


def total(rows: list[dict]) -> dict:
    asked = sum(r["count"] for r in rows)
    got = lambda k: sum(r["score"][k] for r in rows)
    return {"requests": len(rows), "verses_asked": asked, "verses_written": got("verses"),
            "on_meter": round(got("meter_ok") / asked, 3), "halves_on_meter": round(got("halves_ok") / (2 * asked), 3),
            "broken_units_per_verse": round(got("broken_units") / max(1, got("verses")), 2), "on_meter_and_rhyme": round(got("verse_ok") / asked, 3),
            "poems_all_correct": sum(r["score"]["verse_ok"] == r["count"] for r in rows),
            "copied_hemistichs": got("copied"),
            "vowel_marks": round(sum(r["score"]["density"] for r in rows) / max(1, len(rows)), 2),
            "seconds_per_poem": round(sum(r["seconds"] for r in rows) / max(1, len(rows)), 1)}


def run(model_path: Path, base_path: Path | None, data_dir: Path, n: int = 48, k: int = 8, compare: str | None = None,
        compare_n: int = 6, say: Callable[[str], None] = print) -> Path:
    from ..providers.base import ProviderError
    from ..providers.llamacpp import LlamaCpp, has_nvidia
    from ..providers.own import OwnModel
    from .. import config
    if has_nvidia():
        os.environ.setdefault("QAREED_GPU", "1")
    seen = set((data_dir / "seen.txt").read_text(encoding="utf-8").split()) if (data_dir / "seen.txt").exists() else set()
    reqs = requests(data_dir, n)
    say(f"{len(reqs)} requests ({sum(r['source'] == 'test poem' for r in reqs)} from held-out poems, "
        f"{sum(r['source'] == 'benchmark' for r in reqs)} benchmark requests)")
    results: dict[str, list[dict]] = {}

    def go(name: str, write: Callable[[dict], tuple[list[list[str]], dict]]) -> None:
        rows = []
        for i, p in enumerate(reqs, 1):
            t = time.time()
            try:
                verses, extra = write(p)
            except ProviderError as e:
                say(f"  {name}: request {i} failed: {e}")
                verses, extra = [], {"error": str(e)}
            rows.append({**p, "poem": verses, "score": score(verses, p, seen), "seconds": round(time.time() - t, 1), **extra})
            if i % 10 == 0 or i == len(reqs):
                say(f"  {name}: {i}/{len(reqs)}, {total(rows)['on_meter']:.0%} of verses on meter so far")
        results[name] = rows

    if base_path:
        say(f"base model: {base_path.name}")
        base = LlamaCpp(config.LocalModel(name="base", title=base_path.stem, repo="", quant="", download_gb=0, memory_gb=4))
        base.model_path = base_path
        go("base", lambda p: (parse_poem(base.generate(arabic_request(p), None, temperature=0.7,
                                                         max_tokens=110 * p["count"] + 60))[2], {}))
        base.close()
    say(f"trained model: {model_path.name}")
    own = OwnModel(model_path)
    go("trained", lambda p: (parse_poem(own.write_poem(as_request(p), p["count"]))[2], {}))
    go("trained + checker", lambda p: (lambda r: (r[0], {"candidates": r[1]}))(best_of(own, p, k)))
    own.close()
    if compare:
        from ..pipeline.compose import Options, compose
        from ..providers import resolve
        other = resolve(compare)
        sub = reqs[-compare_n:] if compare_n else reqs     # the benchmark requests: they read like real requests
        say(f"comparison: {other.describe()} on {len(sub)} requests, draft only")
        rows = []
        for p in sub:
            t = time.time()
            try:
                res = compose(arabic_request(p), other, Options(count=p["count"], meter=p["meter"], rawi=p["rawi"],
                                                                rounds=0, blind=False, critic=False))
                verses = res.verses
            except ProviderError as e:
                say(f"  {compare}: {e}")
                verses = []
            rows.append({**p, "poem": verses, "score": score(verses, p, seen), "seconds": round(time.time() - t, 1)})
        results[f"{compare} (draft)"] = rows
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = work_dir() / "eval" / stamp
    out.mkdir(parents=True, exist_ok=True)
    summary = {name: total(rows) for name, rows in results.items()}
    (out / "results.json").write_text(json.dumps({"model": model_path.name, "base": base_path.name if base_path else None,
                                                  "k": k, "summary": summary, "rows": results}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    (out / "report.md").write_text(report(model_path, base_path, summary, results, k), encoding="utf-8")
    return out


def report(model_path: Path, base_path: Path | None, summary: dict, results: dict, k: int) -> str:
    lines = [f"# Qareed's own model: evaluation", "",
             f"Trained model: `{model_path.name}`" + (f". Base model: `{base_path.name}`." if base_path else "."),
             "Every verse is scored by Qareed's checker in the meter and rhyme the request named. "
             f"\"+ checker\" means the trained model wrote {k} first halves for each verse, the checker kept the two that "
             f"scanned best, the model wrote {k // 2} second halves after each, and the checker kept the best verse.", "",
             "Half-verses on meter and broken units per verse show progress before whole verses scan.", "",
             "| | verses on meter | half-verses on meter | broken units per verse | on meter and rhyme | poems fully correct | copied half-verses | vowel marks | seconds per poem |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, t in summary.items():
        lines.append(f"| {name} | {t['on_meter']:.0%} | {t['halves_on_meter']:.0%} | {t['broken_units_per_verse']:g} | {t['on_meter_and_rhyme']:.0%} | {t['poems_all_correct']} of {t['requests']} "
                     f"| {t['copied_hemistichs']} | {t['vowel_marks']:.2f} | {t['seconds_per_poem']:g} |")
    lines += ["", "✓ scans and rhymes, ~ scans but breaks the rhyme, ✗ breaks the meter.", ""]
    for name, rows in results.items():
        lines += [f"## {name}: the benchmark requests", ""]
        for r in [r for r in rows if r["source"] == "benchmark"][:6]:
            lines.append(f"**{r.get('text') or arabic_request(r)}**  ")
            for v, m in zip(r["poem"], r["score"]["marks"]):
                lines.append(f"{m} {v[0]} | {v[1]}  ")
            lines.append("")
    return "\n".join(lines)
