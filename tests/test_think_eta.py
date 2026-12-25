"""Letting a model think first, and the estimate of the time left."""
import json

import pytest

from qareed import config
from qareed.pipeline import prompts
from qareed.pipeline.compose import Options, compose
from qareed.pipeline.eta import Eta, load
from qareed.providers.base import Provider, ProviderError, parallel
from qareed.providers.mock import Mock


@pytest.fixture(autouse=True)
def fresh_home(tmp_path, monkeypatch):
    monkeypatch.setenv("QAREED_HOME", str(tmp_path / "home"))


def test_grammar_leaves_the_thinking_free():
    from qareed.providers.llamacpp import after_thinking
    g = after_thinking(prompts.grammar_verse())
    assert g.count("root ::=") == 1 and 'root ::= thinking "</think>"' in g and "answer ::= hemi" in g


def test_local_request_with_and_without_thinking(monkeypatch):
    import qareed.providers.llamacpp as lc
    sent = []
    monkeypatch.setattr(lc, "chat", lambda *a, **k: sent.append((a, k)) or "x")
    p = lc.LlamaCpp(config.LOCAL_BY_NAME["qwen-9b"])
    monkeypatch.setattr(p, "prepare", lambda progress=None: None)
    p.generate("اكتب", max_tokens=300, grammar="root ::= x\n")
    p.generate("اكتب", max_tokens=300, grammar="root ::= x\n", think=1000)
    plain, deep = sent[0][1]["extra"], sent[1][1]["extra"]
    assert plain["chat_template_kwargs"] == {"enable_thinking": False} and "reasoning_budget_tokens" not in plain
    assert deep["chat_template_kwargs"]["enable_thinking"] and deep["reasoning_budget_tokens"] == 1000
    assert "</think>" in deep["grammar"] and sent[1][0][5] >= 1300


class Thinker(Mock):
    """Local model that can think; its poem has broken verses, so repairs run."""
    name, local, thinking = "local", True, "optional"

    def __init__(self):
        super().__init__()
        self.asked = []

    def generate(self, prompt, system=None, temperature=0.7, max_tokens=1024, on_text=None, grammar=None, think=0):
        self.asked.append((think, prompt))
        for _ in range(3 if think else 0):
            self.on_token("think")
        self.on_token("text")
        if "أصلح" in prompt:
            return "كلام كثير جدا هنا | وكلام آخر طويل هنا"
        return "العنوان: وطن\n" + "\n".join(f"كتبت كلاما {w} جدا هنا | وقلت حديثا {w} طويلا" for w in ("أول", "ثان", "ثالث", "رابع"))


def test_thinking_goes_to_draft_and_repairs_only():
    p, events = Thinker(), []
    compose("اكتب قصيدة عن الوطن على البحر الطويل", p, Options(think=True, rounds=1), lambda k, d: events.append((k, d)))
    thinks = [t for t, _ in p.asked]
    assert thinks == [config.THINK_TOKENS] + [config.THINK_TOKENS // 2] * 4 + [0]       # draft, 4 repairs, blind test
    s = next(d["settings"] for k, d in events if k == "request")
    assert s["think"] and s["k"] == 1
    assert any(k == "thinking" for k, _ in events)
    p2 = Thinker()
    compose("اكتب قصيدة عن الوطن على البحر الطويل", p2, Options(rounds=1))
    assert not any(t for t, _ in p2.asked)


def test_models_that_cannot_think_ignore_the_option():
    class NoThink(Mock):
        def generate(self, prompt, system=None, temperature=0.7, max_tokens=1024, on_text=None, grammar=None):
            return super().generate(prompt, system, temperature, max_tokens, on_text, grammar)
    compose("اكتب قصيدة عن الوطن على البحر الطويل", NoThink(), Options(think=True))


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def simulate(key, speed, broken_by_round=(4, 4), clock=None):
    """Run a poem on a model writing `speed` tokens a second; returns [(elapsed, estimate left)] and the real total."""
    clock, told = Clock(), []
    e = Eta(key, False, 4, 2, 2, True, False, emit=lambda d: told.append((clock.t - 1000, d["left"])), clock=clock)
    e.plan()

    def call(unit, tokens):
        e.start(unit)
        clock.t += 3                               # reading the prompt
        for _ in range(tokens):
            clock.t += 1 / speed
            e.token()
        e.end()
    call("draft", 263)
    e.scanned(broken_by_round[0], 4)
    for b in broken_by_round:
        e.start_round(b)
        for _ in range(b):
            call("repair", 124)
    e.no_more_repairs()
    call("blind", 248)
    e.remember(broken_by_round[-1])
    return told, clock.t - 1000


def test_first_poem_estimates_once_it_has_seen_the_speed():
    told, total = simulate("m", 10)
    assert told[0][1] is None                                        # nothing known yet
    known = [(t, left) for t, left in told if left is not None]
    assert known[0][0] < 10                                          # an estimate within seconds
    for t, left in known:
        if t > 25:
            assert abs((t + left) - total) < 0.3 * total, (t, left, total)


def test_second_poem_starts_with_an_estimate_from_the_first():
    _, total = simulate("m", 10)
    told, _ = simulate("m", 10)
    assert told[0][1] is not None and abs(told[0][1] - total) < 0.15 * total
    assert load("another model") == {}


def test_estimate_reaches_zero_and_api_has_a_first_guess():
    told, _ = simulate("m", 10)
    assert told[-1][1] < 8
    e, out = Eta("claude", True, 4, 2, 3, True, True, emit=lambda d: None), []
    e.plan()
    e.start("draft")
    assert 60 < e.left() < 400


def test_broken_stats_file_is_harmless():
    f = config.sub("stats") / "speeds.json"
    f.write_text("not json")
    simulate("m", 10)
    assert json.loads(f.read_text())["m"]["broken"] == 1.0


def test_parallel_keeps_what_worked():
    def bad():
        raise ProviderError("no")
    assert parallel([bad, lambda: "a", bad]) == ["a"]
    with pytest.raises(ProviderError):
        parallel([bad, bad])
