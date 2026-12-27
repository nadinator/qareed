"""Generate -> verify -> repair.

The model writes a draft; the prosody engine scans every hemistich against the meter; each broken verse
goes back to the model with the engine's diagnosis, k candidates are sampled, and the engine keeps a
candidate only if it scans strictly better. Then three checks the engine cannot do alone:
  * blind re-vocalization: strip the diacritics, have the model vocalize the verse again, and re-scan
    it. A verse that only scans with the poet's own vowels may have been forced (wrong case endings);
    it is flagged for review, never rejected, because a correct verse can also fail here.
  * originality: hemistichs and word 4-grams are looked up in a Bloom filter of the training corpus.
  * critic (optional): the model scores topic, imagery, coherence, language and originality.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from ..engine import BY_KEY, LETTER_NAMES, parse_request, scan_poem, split_verse, strip_marks
from ..engine.request import ALIASES
from ..engine.footwords import is_fake, is_foot
from ..engine.scan import PoemScan, describe_errors
from ..engine.units import foot_text
from .. import config
from ..providers.base import Provider, ProviderError, strip_think
from ..providers.fanar import NoPoetryModel
from .eta import Eta
from . import originality, prompts

Event = Callable[[str, dict], None]


log = logging.getLogger("qareed")
DEFAULT_VERSES = 4


@dataclass
class Options:
    """None means: pick the default for the model. A local model on a CPU writes roughly 6 to 10 tokens a
    second, and one fully vocalized verse is about 60 tokens, so it samples fewer repair candidates."""
    count: int | None = None          # verses; default: the request's count, else DEFAULT_VERSES
    rounds: int | None = None         # repair rounds over the broken verses (default 2)
    k: int | None = None              # candidates sampled per repair: 2 locally, 3 with an API
    blind: bool | None = None         # blind re-vocalization test (default on)
    think: bool = False               # let models that can (Qwen) think before the draft and before each repair
    critic: bool | None = None        # model critique: off locally, on with an API
    example: bool | None = None       # show a classical verse in the meter (default on; copies are discarded)
    temperature: float = 0.8
    style: str = "classic"
    meter: str | None = None          # overrides the meter named in the request
    rawi: str | None = None           # overrides the rhyme letter named in the request


@dataclass
class Result:
    request: str
    provider: str
    title: str
    meter: str
    meter_ar: str
    form: str
    rawi: str | None
    verses: list[list[str]]
    scan: dict
    flags: list[dict]
    critic: dict | None
    repairs: list[dict]
    timings: dict
    draft: str
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


# ---------------------------------------------------------------- parsing the model's answer

LINE_NOISE = re.compile(r"^\s*(?:[-*•>#]+|\(?[0-9\u0660-\u0669]+[).:\-–]?)\s*")
TEMPLATE = {"الصدر", "العجز", "الصدر | العجز"}

def _norm_word(w: str) -> str:
    w = strip_marks(w).replace("ٱ", "ا").replace("أ", "ا").replace("إ", "ا")
    return w[:-1] if w.endswith(("ٌ", "ً")) else w


def is_degenerate(verse: list[str]) -> bool:
    """True for the loops small models fall into: a word said three times, mostly repeated words, or
    strings of one- and two-letter fragments ("أَنَا أَنَا أَنَا", "آبِ آبِ آبِ")."""
    words = [_norm_word(w) for h in verse for w in h.split()]
    if not words:
        return True
    counts = {w: words.count(w) for w in set(words)}
    # particles may repeat on purpose (يا … يا … يا، ولا … ولا …); a longer word three times is a loop
    if any(c >= 3 and len(w) >= 4 for w, c in counts.items()) or len(counts) / len(words) < 0.5:
        return True
    return sum(len(w) for w in words) / len(words) < 2.5


def copies(verse: list[str], model_verse: str | None) -> bool:
    """True when a verse repeats the classical example it was shown: a half-verse verbatim, or most words."""
    if not model_verse:
        return False
    ref = [" ".join(_norm_word(w) for w in h.split()) for h in split_verse(model_verse)]
    mine = [" ".join(_norm_word(w) for w in h.split()) for h in verse]
    if any(h in ref for h in mine):
        return True
    rw, mw = set(" ".join(ref).split()), " ".join(mine).split()
    return bool(mw) and sum(w in rw for w in mw) >= 0.6 * len(mw)


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _plain(verse: list[str]) -> str:
    return " | ".join(" ".join(_norm_word(w) for w in h.split()) for h in verse)


def fake_lines(text: str) -> int:
    """How many verses of a model's answer are made of foot names (فعولن مفاعيلن) instead of words."""
    return sum(is_fake(v) for v in (split_verse(LINE_NOISE.sub("", l)) for l in strip_think(text).splitlines()) if len(v) == 2)


def parse_verse(line: str) -> list[str] | None:
    line = LINE_NOISE.sub("", line.replace("**", "").replace("«", "").replace("»", "")).strip()
    if not line or ":" in line[:12] and not split_verse(line.split(":", 1)[1]):
        return None
    parts = split_verse(line)
    if len(parts) != 2 or any(strip_marks(p) in TEMPLATE for p in parts):
        return None
    if any(len(strip_marks(p).split()) < 2 or not _mostly_arabic(p) for p in parts):
        return None
    if is_fake(parts) or is_degenerate(parts):
        return None
    return parts


def numbered_verses(text: str, wanted: list[int]) -> dict[int, list[str]]:
    """Repaired verses from an answer like «2) شطر | شطر». Without numbers, they are taken in the order asked for."""
    found: dict[int, list[str]] = {}
    plain = []
    for line in strip_think(text).splitlines():
        m = re.match(r"\s*\W*([0-9٠-٩]{1,2})\s*[)\].:\-–ـ]\s*(.+)", line)
        v = parse_verse(m[2] if m else line)
        if v and m and int(m[1]) - 1 in wanted:
            found.setdefault(int(m[1]) - 1, v)
        elif v:
            plain.append(v)
    if not found and len(plain) == len(wanted):
        found = dict(zip(wanted, plain))
    return found


def _mostly_arabic(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum("\u0621" <= c <= "\u0652" or c in "\u0670\u0671" for c in letters) / len(letters) >= 0.9


def parse_poem(text: str) -> tuple[str, str | None, list[list[str]]]:
    text = strip_think(text)
    title, meter, verses, loose = "", None, [], []
    for raw in text.splitlines():
        line = raw.strip()
        bare = strip_marks(line).replace("*", "").strip()
        if bare.startswith("العنوان"):
            title = line.split(":", 1)[-1].strip(" *") if ":" in line else bare.replace("العنوان", "").strip()
            continue
        if bare.startswith("البحر"):
            meter = next((k for k, pat in ALIASES if re.search(pat, bare)), None)
            continue
        v = parse_verse(line)
        if v:
            verses.append(v)
        else:
            h = LINE_NOISE.sub("", line.replace("**", "")).strip()
            if (len(strip_marks(h).split()) >= 2 and _mostly_arabic(h) and ":" not in h[:12]
                    and "|" not in h and not is_fake([h]) and not is_degenerate([h])):
                loose.append(h)
    if not verses and len(loose) >= 2:        # one hemistich per line, without separators: pair them up
        if len(loose) % 2 and len(loose) > 2:
            rest = sorted(len(h.split()) for h in loose[1:])
            if len(loose[0].split()) < 0.75 * rest[len(rest) // 2]:       # a short odd line on top is a title
                title = title or loose[0]
                loose = loose[1:]
        verses = [[loose[i], loose[i + 1]] for i in range(0, len(loose) - 1, 2)]
    return title, meter, verses


# ---------------------------------------------------------------- scan helpers

def foot_dict(f, h=None) -> dict:
    letters = "".join(h.units[i].ch for i in f.units if i < len(h.units)) if h is not None else ""
    text = foot_text(h.text, h.units, f.units) if h is not None else ""
    return {"name": f.name, "pattern": f.pattern, "got": f.got, "errors": f.errors, "zihaf": f.zihaf,
            "allowed": f.allowed, "letters": letters, "text": text}


def scan_dict(s: PoemScan) -> dict:
    rh = s.rhyme
    return {
        "meter": s.meter.key, "meter_ar": s.meter.ar, "form": s.form, "miftah": s.meter.miftah,
        "meter_accuracy": s.meter_accuracy, "coverage": s.coverage, "margin": s.margin,
        "ranking": [{"key": k, "ar": ar, "form": fm, "cost": c} for k, ar, fm, c in s.ranking[:5]],
        "rhyme": None if not rh else {"rawi": rh.rawi, "rawi_name": rh.rawi_name, "vowel": rh.vowel,
                                      "vowel_name": rh.vowel_name, "ha_wasl": rh.ha_wasl,
                                      "consistency": rh.consistency, "per": rh.per, "codes": rh.codes},
        "verses": [{"text": v.text, "ok": v.ok, "verse_ok": s.verse_ok(i), "errors": describe_errors(v),
                    "hemis": [{"text": h.text, "arudi": h.arudi(), "cost": h.cost, "coverage": h.coverage,
                               "feet": [foot_dict(f, h) for f in h.feet]} for h in v.hemis]}
                   for i, v in enumerate(s.verses)],
    }


def verse_score(s: PoemScan, i: int) -> tuple[float, int]:
    return s.verses[i].cost, int(bool(s.rhyme and s.rhyme.per[i]))


# ---------------------------------------------------------------- the loop

def compose(text: str, provider: Provider, opts: Options | None = None, on_event: Event | None = None) -> Result:
    opts = opts or Options()
    emit = on_event or (lambda kind, data: None)
    t0 = time.time()
    timings: dict[str, float] = {}
    q = parse_request(text)
    local = getattr(provider, "local", False)
    count = opts.count or q.count or DEFAULT_VERSES
    count = max(1, min(count, 20))
    if opts.meter:
        q = _with_meter(q, opts.meter)
    if opts.rawi:
        q = replace(q, rawi=opts.rawi)
    critic_on = opts.critic if opts.critic is not None else not local
    rounds = opts.rounds if opts.rounds is not None else 2
    thinking = opts.think and getattr(provider, "thinking", None) == "optional"
    k = opts.k or (1 if local and thinking else 2 if local else 3)      # one considered rewrite instead of two quick ones
    td, tr = (config.THINK_TOKENS, config.THINK_TOKENS // 2) if thinking else (0, 0)
    think_draft, think_repair = ({"think": td}, {"think": tr}) if thinking else ({}, {})
    blind_on = opts.blind if opts.blind is not None else True
    writer = getattr(provider, "write_poem", None)       # Qareed's own model: writes from the request it was trained on
    resample = getattr(provider, "resample_verse", None)
    if not getattr(provider, "instructions", True):      # it can't vocalize bare text or critique on request
        blind_on = critic_on = False
    k = getattr(provider, "k", None) or k
    example = opts.example if opts.example is not None else True
    small = getattr(provider, "small", local) and not thinking      # a model that thinks can use the full meter spec
    draft_prompt = prompts.draft_small if small else prompts.draft
    repair_prompt = prompts.repair_small if small else prompts.repair
    # Fanar-Diwan writes poems from a plain request and does nothing else; its provider answers the other prompts
    # with a chat model.
    poet = getattr(provider, "draft_poem", None)
    batch = getattr(provider, "few_calls", False)       # every request counts: repair a whole round at once
    aide = getattr(provider, "aide", provider)          # answers the blind test and the critic
    reasons = thinking or getattr(provider, "thinking", None) == "always"
    emit("request", {"meter": q.meter, "meter_ar": BY_KEY[q.meter].ar if q.meter else None, "rawi": q.rawi,
                     "rawi_name": LETTER_NAMES.get(q.rawi) if q.rawi else None, "count": count, "topic": q.topic,
                     "form": q.form, "provider": provider.describe(),
                     "settings": {"rounds": rounds, "k": k, "blind": blind_on, "critic": critic_on, "example": example,
                                  "think": thinking}})
    eta = Eta(f"{provider.describe()}{' thinking' if thinking else ''}", not local, count, rounds, k, blind_on, critic_on,
              0 if poet else td, tr, vowels=poet is not None, batch=batch, emit=lambda d: emit("eta", d))
    eta.plan()
    thought = _Thought(emit, eta)
    provider.on_token = thought
    def step(name: str) -> None:                       # tells the providers what each request is for, for the logs
        provider.step = aide.step = name

    for p in {id(x): x for x in (provider, aide)}.values():
        if hasattr(p, "on_note"):
            p.on_note = lambda t: emit("note", {"text": t})

    def ask_poet(n: int, head: str = "", rawi: str | None = None) -> str | None:
        nonlocal poet
        try:
            text = poet(prompts.poem_request(replace(q, rawi=q.rawi or rawi), n, opts.style))
        except NoPoetryModel as e:
            emit("note", {"text": f"{str(e)[0].upper()}{str(e)[1:]} The chat model writes the poem instead."})
            poet = None
            return None
        log.info("poem as received:%s", "".join(f"\n          {l.strip()}" for l in text.splitlines() if l.strip())[:1500])
        emit("draft_text", {"text": head + text})
        return text

    # 1. draft
    emit("stage", {"stage": "draft", "label": "Writing the draft"})
    draft_text, title, verses = "", "", []
    for attempt in range(2):
        shown = example and attempt == 0 and not poet                   # a model that copied the example doesn't see it again
        eta.start("draft")
        step("draft")
        thought.begin(td)
        if writer:
            draft_text = writer(q, count)
            emit("draft_text", {"text": draft_text})
        draft_text = draft_text if writer else (ask_poet(count) if poet else None) or provider.generate(
                                       draft_prompt(q, count, example=shown, style=opts.style)
                                       + (f"\n{prompts.SELF_CHECK}" if reasons and draft_prompt is prompts.draft else ""), prompts.SYSTEM,
                                       temperature=opts.temperature + 0.15 * attempt, max_tokens=180 * count + 200,
                                       on_text=lambda s: emit("draft_text", {"text": strip_think(s)}),
                                       grammar=prompts.grammar_poem(count, meter_line=not q.meter), **think_draft)
        eta.end()
        title, said_meter, verses = parse_poem(draft_text)
        model_verse = prompts.EXAMPLES.get(q.meter) if shown and q.meter else None
        kept = [v for v in verses if not copies(v, model_verse)]
        if model_verse and len(kept) < len(verses):
            emit("note", {"text": f"Dropped {len(verses) - len(kept)} verse(s) copied from the example verse."})
        verses = kept
        if any(is_foot(w) for w in title.split()):
            title = ""
        if fakes := fake_lines(draft_text):
            emit("note", {"text": f"Rejected {plural(fakes, 'verse')} made of the meter's foot names (such as فعولن) instead of words."})
            draft_prompt = prompts.draft_small             # it copied the list of feet, so ask again without one
        if verses:
            break
        if attempt == 0:
            emit("note", {"text": "The model's answer was not a usable poem (for example, it repeated words, "
                                  "listed the meter's feet or copied the example); asking again."})
    # Unusable verses were dropped above, which can leave a poem short: ask for the missing ones.
    for attempt in range(1 if batch else 3):
        missing = count - len(verses)
        if not verses or missing <= 0:
            break
        emit("note", {"text": f"{len(verses)} of {count} verses were usable; asking for {missing} more."})
        so_far = [" | ".join(v) for v in verses]
        head = "\n".join(([f"العنوان: {title}"] if title else []) + so_far)
        ask = prompts.continue_poem(draft_prompt(q, missing, example=False, style=opts.style), so_far, missing)
        eta.start("draft", missing)
        step(f"more verses ({missing})")
        thought.begin(tr)
        rhyme = scan_poem(verses, meter=q.meter, form=q.form).rhyme if poet else None       # new verses should rhyme with these
        if writer:
            rhyme = scan_poem(verses, meter=q.meter or "taweel", form=q.form).rhyme
            more = writer(q, missing, verses, rhyme.rawi if rhyme else None)
        more = more if writer else (ask_poet(missing, head + "\n", rhyme.rawi if rhyme else None) if poet else None) or provider.generate(ask, prompts.SYSTEM, temperature=opts.temperature + 0.1 * (attempt + 1),
                                 max_tokens=180 * missing + 200, grammar=prompts.grammar_verses(missing),
                                 on_text=lambda s: emit("draft_text", {"text": head + "\n" + strip_think(s)}), **think_repair)
        eta.end()
        seen = {_plain(v) for v in verses}
        if fakes := fake_lines(more):
            emit("note", {"text": f"Rejected {plural(fakes, 'verse')} made of the meter's foot names (such as فعولن) instead of words."})
            draft_prompt = prompts.draft_small
        for v in parse_poem(more)[2]:
            if _plain(v) not in seen and not copies(v, prompts.EXAMPLES.get(q.meter) if q.meter else None):
                seen.add(_plain(v))
                verses.append(v)
    if 0 < len(verses) < count:
        emit("note", {"text": f"The model only managed {len(verses)} usable verses of the {count} asked for."})
    if not verses:
        raise ProviderError("The model did not write a usable poem twice in a row. Try again, or rephrase the request.")
    verses = verses[:count]
    meter = q.meter or said_meter
    if hasattr(provider, "draft_poem") and scan_poem(verses, meter=meter, rawi=q.rawi, form=q.form).coverage < 0.6:
        emit("stage", {"stage": "vowels", "label": "Adding vowel marks"})
        eta.start("vowels", len(verses))
        step("vowel marks")
        try:
            verses, bare = add_vowels(verses, provider, meter, q.rawi, q.form)
            if bare:
                emit("note", {"text": f"{plural(bare, 'verse')} kept without vowel marks: the model changed the words while adding them."})
        except ProviderError as e:
            emit("note", {"text": f"The vowel marks could not be added, so the meter check is a guess: {e}"})
        eta.end()
    eta.skip("vowels")
    timings["draft"] = time.time() - t0

    # 2. verify
    s = scan_poem(verses, meter=meter, rawi=q.rawi, form=q.form)
    meter = s.meter.key
    rawi = q.rawi or (s.rhyme.rawi if s.rhyme else None)
    s = scan_poem(verses, meter=meter, rawi=rawi, form=s.form)
    emit("scan", {"round": 0, "scan": scan_dict(s)})

    # 3. repair
    repairs: list[dict] = []
    t1 = time.time()
    eta.scanned(sum(not s.verse_ok(i) for i in range(len(verses))), len(verses))
    for rnd in range(1, rounds + 1):
        broken = [i for i in range(len(verses)) if not s.verse_ok(i)]
        if not broken:
            break
        eta.start_round(len(broken))
        emit("stage", {"stage": "repair", "label": f"Repairing broken verses (round {rnd})", "verses": broken})
        fixes: dict[int, list[str]] = {}
        if batch:
            emit("repair_start", {"verse": broken[0], "verses": broken, "round": rnd, "errors": []})
            eta.start("repair")
            step(f"repair round {rnd}")
            try:
                fixes = numbered_verses(provider.generate(
                    prompts.repair_all(q if q.meter else _with_meter(q, meter), verses, s, broken), prompts.SYSTEM), broken)
            except ProviderError as e:                       # keep the draft rather than lose the poem
                emit("note", {"text": f"The repairs stopped: {e}"})
                eta.end()
                break
            eta.end()
        for i in broken if not batch else []:
            before = verse_score(s, i)
            emit("repair_start", {"verse": i, "round": rnd, "errors": describe_errors(s.verses[i])})
            prompt = repair_prompt(q if q.meter else _with_meter(q, meter), verses[i], s, i)
            best = None
            eta.start("repair")
            step(f"repair round {rnd}")
            thought.begin(tr * k)
            if resample:
                candidates = resample(q if q.meter else _with_meter(q, meter), verses, i, k, s.rhyme.rawi if s.rhyme else None)
            else:
                candidates = provider.samples(prompt, k, prompts.SYSTEM, temperature=0.9, max_tokens=220,
                                              grammar=prompts.grammar_verse(), **think_repair)
            eta.end()
            for cand_text in candidates:
                cand = next((v for v in (parse_verse(l) for l in strip_think(cand_text).splitlines()) if v), None)
                if not cand:
                    continue
                trial = verses[:i] + [cand] + verses[i + 1:]
                ts = scan_poem(trial, meter=meter, rawi=rawi, form=s.form)
                sc = verse_score(ts, i)
                if sc < before and (best is None or sc < best[0]):
                    best = (sc, cand, ts)
            entry = {"verse": i, "round": rnd, "before": list(before), "accepted": best is not None}
            if best:
                entry.update(after=list(best[0]), old=verses[i], new=best[1])
                verses[i], s = best[1], best[2]
            repairs.append(entry)
            emit("repair_done", {**entry, "scan": scan_dict(s)})
        for i in broken if batch else []:
            before, new = verse_score(s, i), fixes.get(i)
            entry = {"verse": i, "round": rnd, "before": list(before), "accepted": False}
            if new:
                ts = scan_poem(verses[:i] + [new] + verses[i + 1:], meter=meter, rawi=rawi, form=s.form)
                if verse_score(ts, i) < before:
                    entry.update(accepted=True, after=list(verse_score(ts, i)), old=verses[i], new=new)
                    verses[i], s = new, ts
            repairs.append(entry)
            emit("repair_done", {**entry, "scan": scan_dict(s)})
    timings["repair"] = time.time() - t1
    eta.no_more_repairs()

    # 4. checks
    flags = [{"verse": i, "blind": None, "original": originality.check(v)} for i, v in enumerate(verses)]
    if blind_on:
        t2 = time.time()
        emit("stage", {"stage": "blind", "label": "Blind re-vocalization test"})
        eta.start("blind", len(verses))
        step("blind test")
        thought.begin(0)
        try:
            for f, ok in zip(flags, blind_test(verses, aide, meter, s.form)):
                f["blind"] = ok
        except ProviderError as e:
            emit("note", {"text": f"The blind re-vocalization test could not run: {e}"})
        eta.end()
        timings["blind"] = time.time() - t2
    critic = None
    if critic_on:
        t3 = time.time()
        emit("stage", {"stage": "critic", "label": "Asking the critic"})
        eta.start("critic")
        step("critic")
        thought.begin(0)
        try:
            critic = run_critic(text, verses, aide)
        except ProviderError as e:
            emit("note", {"text": f"The critic could not answer: {e}"})
        eta.end()
        timings["critic"] = time.time() - t3
    timings["total"] = time.time() - t0
    provider.on_token = None
    eta.remember(sum(not s.verse_ok(i) for i in range(len(verses))), thought.share())

    sd = scan_dict(s)
    stats = {"verses": len(verses), "meter_ok": sum(v.ok for v in s.verses), "verse_ok": sum(s.verse_ok(i) for i in range(len(verses))),
             "meter_accuracy": s.meter_accuracy, "rhyme_consistency": s.rhyme.consistency if s.rhyme else 0.0,
             "blind_review": sum(1 for f in flags if f["blind"] is False and s.verses[f["verse"]].ok),
             "corpus_overlap": sum(1 for f in flags if f["original"]["flagged"]),
             "repairs_tried": len(repairs), "repairs_accepted": sum(r["accepted"] for r in repairs)}
    res = Result(text, provider.describe(), title or (q.topic or "قصيدة"), meter, s.meter.ar, s.form,
                 s.rhyme.rawi if s.rhyme else rawi, verses, sd, flags, critic, repairs, timings, draft_text, stats)
    emit("done", res.to_dict())
    return res


class _Thought:
    """Counts what a model writes as it arrives: feeds the time estimate and says when it is still thinking."""

    def __init__(self, emit: Event, eta: Eta):
        self.emit, self.eta = emit, eta
        self.budget, self.n, self.said = 0, 0, 0.0
        self.used, self.allowed = 0, 0

    def begin(self, budget: int) -> None:
        self.budget, self.n, self.said = budget, 0, 0.0
        self.allowed += budget

    def share(self) -> float | None:
        return self.used / self.allowed if self.allowed else None

    def __call__(self, kind: str) -> None:
        if kind == "think":
            self.n += 1
            self.used += 1
            if time.time() - self.said > 1.0:
                self.said = time.time()
                self.emit("thinking", {"tokens": self.n, "budget": self.budget})
        self.eta.token()


def _with_meter(q, meter):
    return replace(q, meter=meter)


def add_vowels(verses: list[list[str]], provider: Provider, meter: str | None, rawi: str | None = None,
               form: str | None = None, k: int = 3) -> tuple[list[list[str]], int]:
    """Vowel marks for verses written without them; returns the verses and how many stayed bare.

    Unmarked Arabic often has several correct readings, and a reader of poetry picks the one that fits the meter.
    So the model reads the poem k times and each verse keeps its best-scanning reading. A reading that changes any
    letter is thrown away: this step must not rewrite the poem."""
    plain = [f"{strip_marks(a)} | {strip_marks(b)}" for a, b in verses]
    outs = provider.samples(prompts.vocalize(plain), k, prompts.SYSTEM, temperature=0.4,
                            max_tokens=160 * len(verses) + 100, grammar=prompts.grammar_verses(len(verses)))
    readings: list[list[list[str]]] = [[] for _ in verses]
    for out in outs:
        for v in (split_verse(LINE_NOISE.sub("", l.strip())) for l in strip_think(out).splitlines()):
            if len(v) == 2:
                for i, old in enumerate(verses):
                    if _plain(v) == _plain(old):
                        readings[i].append(v)
                        break
    first = [r[0] if r else v for r, v in zip(readings, verses)]
    s = scan_poem(first, meter=meter, rawi=rawi, form=form)
    best = [min(r, key=lambda v: scan_poem([v], meter=s.meter.key, form=s.form).verses[0].cost) if r else old
            for r, old in zip(readings, verses)]
    return best, sum(not r for r in readings)


def blind_test(verses: list[list[str]], provider: Provider, meter: str, form: str) -> list[bool | None]:
    """Re-vocalize the stripped verses and re-scan them with licences allowed.

    The rhyme word keeps the poet's vowels: its case ending is often decided by the rhyme, not by syntax,
    so a fresh reading of it says nothing about forcing."""
    plain = [f"{strip_marks(a)} | {strip_marks(b)}" for a, b in verses]
    out = strip_think(provider.generate(prompts.vocalize(plain), prompts.SYSTEM, temperature=0.2,
                                        max_tokens=160 * len(verses) + 100, grammar=prompts.grammar_verses(len(verses))))
    got = [v for v in (parse_verse(l) for l in out.splitlines()) if v]
    results: list[bool | None] = []
    for i, (a, b) in enumerate(verses):
        cand = next((g for g in got if strip_marks(g[0]).split()[:2] == strip_marks(a).split()[:2]), None)
        if cand is None and i < len(got) and len(got) == len(verses):
            cand = got[i]
        if cand is None:
            results.append(None)
            continue
        cb = cand[1].split()
        cb[-1] = b.split()[-1]                                     # keep the rhyme word as written
        s = scan_poem([[cand[0], " ".join(cb)]], meter=meter, form=form, licences=True)
        results.append(s.verses[0].ok)
    return results


def run_critic(request: str, verses: list[list[str]], provider: Provider) -> dict | None:
    out = strip_think(provider.generate(prompts.critic(request, verses), None, temperature=0.2, max_tokens=700))
    m = re.search(r"\{[\s\S]*\}", out)
    if not m:
        return None
    try:
        d = json.loads(m[0])
    except ValueError:
        return None
    keys = ["topic", "imagery", "coherence", "language", "originality"]
    scores = {k: int(d[k]) for k in keys if isinstance(d.get(k), (int, float, str)) and str(d.get(k)).isdigit()}
    return {"scores": scores, "mean": sum(scores.values()) / len(scores) if scores else None,
            "errors": [str(e) for e in d.get("errors", [])][:5], "comment": str(d.get("comment", ""))}


def result_from_dict(d: dict[str, Any]) -> Result:
    return Result(**d)
