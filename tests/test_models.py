"""The catalogue of local Qwen models: naming, memory filter, cache lookup, one model at a time."""
from qareed import config
from qareed.providers import available, local_models, resolve
from qareed.providers.llamacpp import LlamaCpp, _cached_file, _running


def test_catalogue_and_aliases():
    names = [m.name for m in config.LOCAL_MODELS]
    assert names == ["local", "qwen-4b", "qwen-9b", "qwen-35b"]
    p = resolve("qwen-9b")
    assert isinstance(p, LlamaCpp) and p.spec.title == "Qwen3.5-9B" and p.local and not p.small
    assert resolve("qwen-2b") is resolve("local") and resolve("local").small
    assert resolve("qwen-35b").spec.quant == "UD-Q4_K_M"


def test_memory_filter_and_env_restriction(monkeypatch):
    monkeypatch.setattr(config, "memory_gb", lambda: 8.3)
    ready = {a["name"]: a["ready"] for a in available() if a.get("local")}
    assert ready["local"] and ready["qwen-4b"] and not ready["qwen-9b"] and not ready["qwen-35b"]
    note = next(a["note"] for a in available() if a["name"] == "qwen-35b")
    assert "32 GB" in note
    monkeypatch.setenv("QAREED_LOCAL_MODELS", "local,qwen-9b")
    assert [m.name for m in local_models()] == ["local", "qwen-9b"]


def test_cache_lookup_never_mixes_models(tmp_path, monkeypatch):
    monkeypatch.setenv("QAREED_HOME", str(tmp_path))
    models = tmp_path / "models"
    models.mkdir()
    for f in ("Qwen3.5-2B-Q4_K_M.gguf", "Qwen3.5-9B-Q4_K_M.gguf", "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"):
        (models / f).write_bytes(b"x")
    by = config.LOCAL_BY_NAME
    assert _cached_file(by["local"]).name == "Qwen3.5-2B-Q4_K_M.gguf"
    assert _cached_file(by["qwen-9b"]).name == "Qwen3.5-9B-Q4_K_M.gguf"
    assert _cached_file(by["qwen-35b"]).name == "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
    assert _cached_file(by["qwen-4b"]) is None


def test_starting_a_model_stops_the_other(monkeypatch, tmp_path):
    closed = []

    class Fake(LlamaCpp):
        def close(self):
            closed.append(self.name)
            if self in _running:
                _running.remove(self)

    a, b = Fake(config.LOCAL_BY_NAME["local"]), Fake(config.LOCAL_BY_NAME["qwen-4b"])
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
    assert closed == ["local"] and a not in _running


def test_openrouter_turns_thinking_off(monkeypatch):
    import qareed.providers as prov

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    prov._cache.pop("openrouter", None)
    p = resolve("openrouter")
    assert p.base_url == "https://openrouter.ai/api/v1" and p.model == "qwen/qwen3.6-35b-a3b"
    assert p.extra == {"reasoning": {"enabled": False}} and not getattr(p, "local", False)
    assert next(a for a in available() if a["name"] == "openrouter")["ready"]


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
