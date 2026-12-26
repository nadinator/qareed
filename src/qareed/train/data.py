"""Training data: poems from the Ashaar corpus, reduced to the verses that Qareed's checker accepts.

Ashaar (arbml/ashaar on Hugging Face, 254,630 poems, research use only) lists each poem's hemistichs in order,
with a meter label and a theme. Only poems with enough vowel marks are kept, because the model should write
vocalized verse. Each poem is scanned in its labelled meter, and only runs of consecutive verses that scan and
rhyme are kept, cut into pieces of at most `max_bayts` verses. So every verse the model learns from passes the
same checker that later scores the model.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

from ..engine import BY_KEY, normalize, scan_poem, strip_marks

SOURCE = "auto"
# The original Ashaar upload, then copies of it, tried in order. fuaf24/arabic-poetry-ashaar is a duplicate of the
# first (254,630 poems). arbml/Ashaar_dataset is the Ashaar authors' own filtered version (212,499 poems, meter as a
# numbered label); its cleaning may have dropped some letters, so it comes last.
SOURCES = ("arbml/ashaar", "fuaf24/arabic-poetry-ashaar", "arbml/Ashaar_dataset")
COLUMNS = ("poem title", "poem meter", "poem verses", "poem theme", "poem url", "poet name", "poem language type")
DIAC = re.compile("[\u064b-\u0652]")
LETTER = re.compile("[\u0621-\u064a]")
# The meter labels in Ashaar are Arabic names, sometimes with "بحر" or a form in front ("مجزوء الكامل").
STEMS = [("متدارك", "mutadarak"), ("خبب", "mutadarak"), ("متقارب", "mutakareb"), ("طويل", "taweel"), ("مديد", "madeed"),
         ("بسيط", "baseet"), ("وافر", "wafer"), ("كامل", "kamel"), ("هزج", "hazaj"), ("رجز", "rajaz"), ("رمل", "ramal"),
         ("سريع", "saree"), ("منسرح", "munsareh"), ("خفيف", "khafeef"), ("مضارع", "mudhare"), ("مقتضب", "muqtadab"),
         ("مجتث", "mujtath")]
# Ashaar's themes, as topics a request would name. Themes that say nothing about the subject are left out.
THEMES = {"وطنيه": "حب الوطن", "مدح": "المدح", "رثاء": "الرثاء", "غزل": "الغزل", "رومنسيه": "الحب", "شوق": "الشوق",
          "فراق": "الفراق", "حزينه": "الحزن", "دينيه": "موضوع ديني", "هجاء": "الهجاء", "عتاب": "العتاب",
          "اعتذار": "الاعتذار", "سياسيه": "السياسة", "ذم": "الذم", "الاناشيد": "نشيد"}
NOT_CLASSICAL = ("عامي", "نبطي", "شعبي", "حر", "تفعيل")


def meter_key(label) -> str | None:
    t = strip_marks(str(label or ""))
    return next((key for stem, key in STEMS if stem in t), None)


def topic_of(theme) -> str | None:
    t = strip_marks(str(theme or "")).replace("قصيدة", "").replace("ة", "ه").strip()
    return THEMES.get(t)


def title_topic(title, first: str) -> str | None:
    """A poem title that names a subject, not one that just repeats the first words of the poem."""
    t = strip_marks(str(title or "")).strip()
    words = t.split()
    if not 1 <= len(words) <= 6 or any(ch.isdigit() for ch in t):
        return None
    plain_first = strip_marks(first).split()
    if plain_first[:len(words)] == words or (words and words[0] in plain_first[:2]):
        return None
    return t


def density(text: str) -> float:
    return len(DIAC.findall(text)) / max(1, len(LETTER.findall(text)))


def plain(h: str) -> str:
    """A hemistich without vowel marks or spelling variants, for duplicate and copy checks."""
    t = strip_marks(h)
    t = re.sub("[أإآٱ]", "ا", t).replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"\s+", " ", t).strip()


def digest(h: str) -> str:
    return hashlib.md5(plain(h).encode("utf-8")).hexdigest()[:16]


def field(row: dict, name: str):
    return row.get(name, row.get(name.replace(" ", "_")))


def candidates(rows: Iterable[dict], min_density: float, min_bayts: int, counts: Counter,
               meter_names: list[str] | None = None):
    """Cheap filters before scanning: a known meter, whole verses, classical form, enough vowel marks.
    meter_names: the label names when the meter column holds numbers."""
    for i, row in enumerate(rows):
        counts["poems"] += 1
        hemis = [normalize(h) for h in (field(row, "poem verses") or []) if isinstance(h, str)]
        hemis = [h for h in hemis if h]
        meter = field(row, "poem meter")
        if meter_names and isinstance(meter, int) and 0 <= meter < len(meter_names):
            meter = meter_names[meter]
        key = meter_key(meter)
        if not key:
            counts["no known meter"] += 1
            continue
        lang = strip_marks(str(field(row, "poem language type") or ""))
        if any(x in lang for x in NOT_CLASSICAL):
            counts["not classical Arabic"] += 1
            continue
        if len(hemis) < 2 * min_bayts or len(hemis) % 2:
            counts["too short or an odd number of hemistichs"] += 1
            continue
        if any(len(strip_marks(h).split()) < 2 for h in hemis):
            counts["a hemistich of one word"] += 1
            continue
        d = density(" ".join(hemis))
        if d < min_density:
            counts["too few vowel marks"] += 1
            continue
        verses = [[hemis[j], hemis[j + 1]] for j in range(0, len(hemis), 2)]
        yield {"id": i, "meter": key, "verses": verses, "density": round(d, 3),
               "topic": topic_of(field(row, "poem theme")), "title": title_topic(field(row, "poem title"), hemis[0]),
               "url": str(field(row, "poem url") or ""), "poet": str(field(row, "poet name") or "")}


def scan_one(item: dict) -> dict:
    """Which verses scan in the labelled meter and rhyme with the rest."""
    try:
        s = scan_poem(item["verses"], meter=item["meter"])
    except Exception:                                       # a verse the engine can't read: skip the poem
        return {**item, "ok": [False] * len(item["verses"])}
    ok = [s.verse_ok(i) for i in range(len(s.verses))]
    r = s.rhyme
    return {**item, "ok": ok, "form": s.form, "rawi": r.rawi if r else None,
            "rawi_name": r.rawi_name if r else None, "vowel_name": r.vowel_name if r else None}


def pieces(item: dict, min_bayts: int, max_bayts: int) -> list[list[list[str]]]:
    """Runs of consecutive verses that pass, cut into pieces of at most max_bayts verses (as even as possible)."""
    out, run = [], []
    for v, ok in zip(item["verses"], item["ok"] + [False]):
        if ok:
            run.append(v)
            continue
        if len(run) >= min_bayts:
            n = -(-len(run) // max_bayts)
            size = -(-len(run) // n)
            out += [run[j:j + size] for j in range(0, len(run), size) if len(run[j:j + size]) >= min_bayts]
        run = []
    if len(run) >= min_bayts:
        n = -(-len(run) // max_bayts)
        size = -(-len(run) // n)
        out += [run[j:j + size] for j in range(0, len(run), size) if len(run[j:j + size]) >= min_bayts]
    return out


def split_of(item: dict) -> str:
    """Whole poems go to one split, decided by a hash, so no test poem is seen in training."""
    h = int(hashlib.md5((item["url"] or json.dumps(item["verses"][0], ensure_ascii=False)).encode()).hexdigest(), 16) % 100
    return "test" if h == 0 else "val" if h == 1 else "train"


class _Here:
    """One worker: scan in this process."""
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, f, items, chunksize=1):
        return map(f, items)


from .hub import HUB, status  # noqa: E402


def open_source(source: str):
    """A Hugging Face dataset name, or a local .parquet / .jsonl / .json file."""
    from datasets import load_dataset
    p = Path(source)
    if p.is_dir():
        files = sorted(str(f) for f in p.glob("*.parquet"))
        if not files:
            raise RuntimeError(f"{p} has no .parquet files")
        return load_dataset("parquet", data_files=files, split="train")
    if p.exists():
        kind = {".parquet": "parquet", ".jsonl": "json", ".json": "json"}.get(p.suffix.lower())
        if not kind:
            raise RuntimeError(f"{p.name}: use a .parquet, .jsonl or .json file")
        return load_dataset(kind, data_files=str(p), split="train")
    return load_dataset(source, split="train")


def load_rows(source: str = SOURCE, say: Callable[[str], None] = print):
    """The corpus and the name it was opened from. "auto" tries SOURCES in order."""
    names = list(SOURCES) if source == "auto" else [source]
    why = []
    for n, name in enumerate(names):
        try:
            return name, open_source(name)
        except Exception as e:
            first = (str(e).strip().splitlines() or [type(e).__name__])[0][:200]
            why.append(f"{name}: {first}")
            if "gated" in str(e).lower():
                why[-1] += (f" (accept its terms at https://huggingface.co/datasets/{name} while signed in, "
                            "then run `hf auth login` in this window)")
            if n + 1 < len(names):
                say(f"{name} can't be opened ({first}); trying {names[n + 1]}")
    text = "Could not open the poetry corpus.\n" + "\n".join(why)
    if source == "auto":
        text += (f"\nHugging Face's answer to a plain request without a login: {status(names[0])}\n"
                 "You can also download the two files in your browser:\n"
                 + "\n".join(f"  {HUB}/datasets/{names[0]}/resolve/main/data/train-0000{i}-of-00002.parquet" for i in (0, 1))
                 + "\nPut them in a folder of their own and run:\n  .\\train.ps1 prepare --source <that folder>\n"
                   "then the same command as before.")
    raise RuntimeError(text)


def columns(rows) -> tuple[list[str], list[str] | None]:
    """The columns to keep (with spaces or underscores in their names), and the meter names if the meter is a number."""
    keep = [c for c in rows.column_names if c in COLUMNS or c.replace("_", " ") in COLUMNS]
    if not {"poem verses", "poem meter"} <= {c.replace("_", " ") for c in keep}:
        raise RuntimeError(f"This corpus has no poem verses and poem meter columns; its columns are: "
                           f"{', '.join(rows.column_names[:20])}")
    meter_col = next(c for c in keep if c.replace("_", " ") == "poem meter")
    names = getattr(rows.features.get(meter_col), "names", None)
    return keep, names


LEVELS = (0.7, 0.65, 0.6, 0.55, 0.5, 0.45)


def prepare(source: str = SOURCE, out: Path | None = None, min_density: float | None = None, min_bayts: int = 2,
            max_bayts: int = 8, per_meter: int = 4000, max_examples: int = 40000, workers: int | None = None,
            limit: int | None = None, seed: int = 0, target: int = 12000, say: Callable[[str], None] = print) -> dict:
    """min_density None: the most vowel marks that still leave `target` training pieces (see LEVELS)."""
    from .fmt import work_dir
    out = Path(out or work_dir() / "data")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say("reading the poetry corpus" + ("" if source == "auto" else f" {source}"))
    source, rows = load_rows(source, say)
    keep, meter_names = columns(rows)
    rows = rows.select_columns(keep)          # the nested HTML in "poem description" is slow to read and not needed
    say(f"using {source}: {len(rows):,} poems")
    if limit:
        rows = rows.select(range(min(limit, len(rows))))
    counts: Counter = Counter()
    items = list(candidates(rows, LEVELS[-1] if min_density is None else min_density, min_bayts, counts, meter_names))
    say(f"{counts['poems']:,} poems, {len(items):,} worth scanning ({time.time() - t0:.0f} s)")
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    scanned: list[dict] = []
    t1 = time.time()
    # "spawn" is what Windows always does; using it everywhere means the tests here cover it.
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) if workers > 1 else _Here() as ex:
        for n, item in enumerate(ex.map(scan_one, items, chunksize=64), 1):
            scanned.append(item)
            if n % 5000 == 0:
                rate = n / (time.time() - t1)
                say(f"scanned {n:,} of {len(items):,} poems ({rate:.0f} a second, {(len(items) - n) / rate / 60:.0f} min left)")
    if min_density is None:                 # as many vowel marks as the data allows
        per_level = {t: sum(len(pieces(i, min_bayts, max_bayts)) for i in scanned if i["density"] >= t) for t in LEVELS}
        min_density = next((t for t in LEVELS if per_level[t] >= target), LEVELS[-1])
        say("training pieces by vowel marks per letter: " + ", ".join(f"≥{t:g}: {n:,}" for t, n in per_level.items())
            + f"; using ≥{min_density:g}")
        counts["too few vowel marks"] += sum(i["density"] < min_density for i in scanned)
        scanned = [i for i in scanned if i["density"] >= min_density]
    examples: dict[str, list[dict]] = defaultdict(list)
    seen_first: set[str] = set()
    for item in scanned:
        verses_ok = sum(item["ok"])
        counts["verses scanned"] += len(item["ok"])
        counts["verses that scan"] += verses_ok
        for piece in pieces(item, min_bayts, max_bayts):
            first = digest(piece[0][0]) + digest(piece[0][1])
            if first in seen_first:                       # the same poem from two websites
                counts["duplicate pieces"] += 1
                continue
            seen_first.add(first)
            examples[split_of(item)].append({
                "meter": item["meter"], "form": item.get("form") or "تام", "rawi": item.get("rawi"),
                "rawi_name": item.get("rawi_name"), "vowel_name": item.get("vowel_name"), "topic": item["topic"],
                "title": item["title"], "verses": piece, "density": item["density"], "poet": item["poet"]})
    rng = random.Random(seed)
    train = examples["train"]
    rng.shuffle(train)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for e in train:
        groups[(e["meter"], e["form"])].append(e)
    kept = [e for g in groups.values() for e in g[:per_meter]]
    rng.shuffle(kept)
    kept = kept[:max_examples]
    for name, rows_out in (("train", kept), ("val", examples["val"][:600]), ("test", examples["test"])):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for e in rows_out:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    # Hashes of every training hemistich, to count verses the model copies word for word.
    with open(out / "seen.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(sorted({digest(h) for e in kept for v in e["verses"] for h in v})))
    per = Counter(f"{BY_KEY[e['meter']].ar}{'' if e['form'] == 'تام' else ' ' + e['form']}" for e in kept)
    stats = {"source": source, "min_density": min_density, "poems": counts["poems"],
             "filtered_out": {k: v for k, v in counts.items() if k not in ("poems", "verses scanned", "verses that scan", "duplicate pieces")},
             "poems_scanned": len(scanned), "verses_scanned": counts["verses scanned"],
             "verses_that_scan": counts["verses that scan"], "duplicate_pieces": counts["duplicate pieces"],
             "pieces": {k: len(v) for k, v in examples.items()}, "train_examples": len(kept),
             "train_verses": sum(len(e["verses"]) for e in kept), "per_meter": dict(per.most_common()),
             "minutes": round((time.time() - t0) / 60, 1)}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    return stats


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
