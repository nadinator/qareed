"""The catalogue of local Qwen models: naming, memory filter, cache lookup, one model at a time."""
import pytest
from qareed import config
from qareed.providers import available, local_models, resolve
from qareed.providers.llamacpp import LlamaCpp, _cached_file, _running


def test_local_means_9b_where_it_fits(monkeypatch):
    for mem, want in ((None, "qwen-9b"), (18.0, "qwen-9b"), (31.3, "qwen-9b"), (7.75, "qwen-4b"), (3.8, "qwen-2b"), (1.0, "qwen-2b")):
        monkeypatch.setattr(config, "memory_gb", lambda m=mem: m)
        assert resolve("local").name == want
    p = resolve("qwen-9b")
    assert isinstance(p, LlamaCpp) and p.spec.title == "Qwen3.5-9B" and p.local and not p.small
    assert resolve("qwen-2b").small and resolve("qwen-35b").spec.quant == "UD-Q4_K_M"


def _menu():
    return [a["name"] for a in available() if a.get("local") and a["ready"]]


def test_menu_by_memory(monkeypatch):
    at = lambda gb: monkeypatch.setattr(config, "memory_gb", lambda: gb)
    at(18.0)
    assert _menu() == ["qwen-4b", "qwen-9b", "qwen-27b-compact", "qwen-35b-compact"]           # an 18 GB Mac
    at(16.0)
    assert _menu() == ["qwen-4b", "qwen-9b"]
    at(31.3)
    assert "qwen-35b" in _menu() and "qwen-2b" not in _menu()
    at(7.75)
    assert _menu() == ["qwen-4b"]                                                  # nothing better fits
    assert "32 GB" in next(a["note"] for a in available() if a["name"] == "qwen-35b")
    monkeypatch.setenv("QAREED_LOCAL_MODELS", "local,qwen-35b")
    at(31.3)
    assert [m.name for m in local_models()] == ["qwen-9b", "qwen-35b"]


def test_cache_lookup_never_mixes_models(tmp_path, monkeypatch):
    monkeypatch.setenv("QAREED_HOME", str(tmp_path))
    models = tmp_path / "models"
    models.mkdir()
    for f in ("Qwen3.5-2B-Q4_K_M.gguf", "Qwen3.5-9B-Q4_K_M.gguf", "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "Qwen3.8-27B-UD-IQ3_XXS.gguf"):
        (models / f).write_bytes(b"x")
    by = config.LOCAL_BY_NAME
    assert _cached_file(by["qwen-2b"]).name == "Qwen3.5-2B-Q4_K_M.gguf"
    assert _cached_file(by["qwen-9b"]).name == "Qwen3.5-9B-Q4_K_M.gguf"
    assert _cached_file(by["qwen-35b"]).name == "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
    assert _cached_file(by["qwen-27b-compact"]).name == "Qwen3.8-27B-UD-IQ3_XXS.gguf"
    assert _cached_file(by["qwen-4b"]) is None and _cached_file(by["qwen-27b"]) is None and _cached_file(by["qwen-35b-compact"]) is None


def test_starting_a_model_stops_the_other(monkeypatch, tmp_path):
    closed = []

    class Fake(LlamaCpp):
        def close(self):
            closed.append(self.name)
            if self in _running:
                _running.remove(self)

    a, b = Fake(config.LOCAL_BY_NAME["qwen-2b"]), Fake(config.LOCAL_BY_NAME["qwen-4b"])
    _running.append(a)
    monkeypatch.setattr("qareed.providers.llamacpp.ensure_binary", lambda progress=None: tmp_path / "llama-server")
    monkeypatch.setattr("qareed.providers.llamacpp.ensure_model", lambda progress=None, spec=None: tmp_path / "m.gguf")

    class Boom(Exception):
        pass

    def no_start(*a, **k):
        raise Boom

    monkeypatch.setattr("qareed.providers.llamacpp.subprocess.Popen", no_start)
    try:
        b.prepare()
    except Boom:
        pass
    assert closed == ["qwen-2b"] and a not in _running


def test_openrouter_turns_thinking_off(monkeypatch):
    import qareed.providers as prov

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    prov._cache.pop("openrouter", None)
    p = resolve("openrouter")
    assert p.base_url == "https://openrouter.ai/api/v1" and p.model == "qwen/qwen3.6-35b-a3b"
    assert p.extra == {"reasoning": {"enabled": False}} and not getattr(p, "local", False)
    assert next(a for a in available() if a["name"] == "openrouter")["ready"]
    big = resolve("openrouter-27b")
    assert big.model == "qwen/qwen3.8-27b" and big is not p and "Qwen3.8-27B" in big.describe()


def test_gpu_runtimes_per_platform(monkeypatch):
    import qareed.providers.llamacpp as lc

    def on(system, machine, nvidia):
        monkeypatch.setattr(lc.platform, "system", lambda: system)
        monkeypatch.setattr(lc.platform, "machine", lambda: machine)
        monkeypatch.setattr(lc, "has_nvidia", lambda: nvidia)
        return [(r.name, r.assets) for r in lc.runtimes(True)]

    assert [n for n, _ in on("Darwin", "arm64", False)] == ["metal", "cpu"]
    win = on("Windows", "AMD64", True)
    assert [n for n, _ in win] == ["cuda", "vulkan", "cpu"]
    assert win[0][1] == ("llama-{tag}-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip")
    lin = on("Linux", "x86_64", True)
    assert lin[0][1] == ("llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz")
    assert [n for n, _ in on("Linux", "x86_64", False)] == ["vulkan", "cpu"]
    assert [r.args for r in lc.runtimes(False)] == [("--device", "none")]       # servers: CPU only


def test_device_list_parsing(monkeypatch, tmp_path):
    import subprocess
    import qareed.providers.llamacpp as lc

    def fake(out):
        monkeypatch.setattr(lc.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out, ""))
        return lc._devices(tmp_path / "llama-server")

    assert fake("Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7600 MiB free)\n") == ["NVIDIA GeForce RTX 4060 Laptop GPU"]
    assert fake("Available devices:\n  MTL0: Apple M2 Pro (21845 MiB, 21845 MiB free)\n") == ["Apple M2 Pro"]
    assert fake("Available devices:\n  (none)\n") == []


def test_serve_logs_downloads_every_ten_percent(caplog, monkeypatch):
    import logging
    from fastapi.testclient import TestClient
    from qareed.providers.mock import Mock
    from qareed.server.app import create_app

    class Downloading(Mock):
        def prepare(self, progress=None):
            for done in range(0, 101, 5):
                progress("model Qwen3.5-9B-Q4_K_M.gguf", done * 57_000_000, 5_700_000_000)
            progress("loading model into memory", 0, None)

    caplog.set_level(logging.INFO, logger="qareed")
    p = Downloading()
    monkeypatch.setattr("qareed.server.app.resolve", lambda name=None: p)
    r = TestClient(create_app(p)).post("/api/generate", json={"request": "اكتب قصيدة عن الوطن على البحر الطويل", "verses": 6})
    assert "event: done" in r.text
    lines = [m for m in caplog.messages if m.startswith("downloading")]
    assert len(lines) == 11 and lines[-1].endswith("(100%)")
    assert any(m.startswith("poem requested") for m in caplog.messages) and any(m.startswith("poem done") for m in caplog.messages)


def _claude_stream(text, inp=120, out=900):
    import json as _j
    evs = [{"type": "message_start", "message": {"usage": {"input_tokens": inp}}},
           {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}},
           {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "counting"}},
           {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text}},
           {"type": "message_delta", "usage": {"output_tokens": out}},
           {"type": "message_stop"}]
    return "".join(f"event: {e['type']}\ndata: {_j.dumps(e, ensure_ascii=False)}\n\n" for e in evs).encode()


def test_claude_sends_no_sampling_settings_and_counts_cost(monkeypatch):
    import json as _j
    import httpx
    from qareed.providers.anthropic import Claude, MAX_TOKENS

    seen = []

    def handler(req):
        seen.append(_j.loads(req.content))
        return httpx.Response(200, content=_claude_stream("بَيْتٌ"))

    monkeypatch.setenv("QAREED_CLAUDE_EFFORT", "medium")
    c = Claude("k", "claude-sonnet-5-5", "Claude Sonnet 5.5", price=(2.0, 10.0), transport=httpx.MockTransport(handler))
    assert c.generate("اكتب", "system", temperature=0.9, max_tokens=200) == "بَيْتٌ"        # thinking text is dropped
    body = seen[0]
    assert "temperature" not in body and "top_p" not in body and "top_k" not in body      # Claude 5.5 rejects them
    assert body["max_tokens"] == MAX_TOKENS and body["output_config"] == {"effort": "medium"}
    assert c.usage == {"input": 120, "output": 900, "calls": 1}
    assert abs(c.cost() - (120 * 2 + 900 * 10) / 1e6) < 1e-12
    assert len(c.samples("اكتب", 3)) == 3 and c.usage["calls"] == 4


def test_claude_retries_when_overloaded(monkeypatch):
    import httpx
    import qareed.providers.anthropic as an

    monkeypatch.setattr(an.time, "sleep", lambda s: None)
    answers = [httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error"}}),
               httpx.Response(200, content=_claude_stream("نَعَمْ"))]
    c = an.Claude("k", "claude-haiku-5-5", transport=httpx.MockTransport(lambda req: answers.pop(0)))
    assert c.generate("x") == "نَعَمْ"
    bad = an.Claude("k", "claude-haiku-5-5", transport=httpx.MockTransport(lambda req: httpx.Response(400, json={"error": "no"})))
    with pytest.raises(an.ProviderError, match="HTTP 400"):
        bad.generate("x")


def test_three_claude_models_offered(monkeypatch):
    from qareed import providers
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0123456789")
    providers._cache.clear()
    names = {p["name"]: p for p in providers.available()}
    assert {"claude", "claude-opus", "claude-haiku"} <= set(names) and names["claude-opus"]["ready"]
    assert providers.resolve("claude-sonnet").model == "claude-sonnet-5-5"
    assert providers.resolve("claude-opus").price == (4.0, 20.0)
    providers._cache.clear()


def test_small_model_thinks_by_default_only_with_a_gpu(monkeypatch):
    monkeypatch.setattr(config, "memory_gb", lambda: 18.0)
    on = lambda: [a["name"] for a in available() if a.get("think_default")]
    monkeypatch.delenv("QAREED_GPU", raising=False)
    assert on() == []
    monkeypatch.setenv("QAREED_GPU", "1")
    assert on() == ["qwen-4b"]
