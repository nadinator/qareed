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
