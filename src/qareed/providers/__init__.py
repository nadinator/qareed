"""Pick a model provider. With no configuration: Claude if ANTHROPIC_API_KEY is set, an OpenAI-compatible
API if OPENAI_API_KEY is set, otherwise the local open-weight model (downloaded on first run)."""
from __future__ import annotations

import os
import re

import httpx

from .. import config
from .base import Provider, ProviderError, strip_think
from .llamacpp import LlamaCpp, gpu_requested, platform_suffix

_cache: dict[str, Provider] = {}


def ollama_models() -> list[str]:
    try:
        r = httpx.get("http://127.0.0.1:11434/api/tags", timeout=1.5)
        return [m["name"] for m in r.json().get("models", [])]
    except (httpx.HTTPError, ValueError, KeyError):
        return []


def _local_name(name: str) -> str:
    return config.default_local().name if name == "local" else name


def local_models() -> list[config.LocalModel]:
    """The local models offered here: QAREED_LOCAL_MODELS (e.g. "local,qwen-35b"), else the catalogue
    without the models too weak to be worth offering, unless this machine can't run anything bigger."""
    names = [_local_name(n.strip()) for n in os.environ.get("QAREED_LOCAL_MODELS", "").split(",") if n.strip()]
    chosen = [config.LOCAL_BY_NAME[n] for n in dict.fromkeys(names) if n in config.LOCAL_BY_NAME]
    default = config.default_local()
    return chosen or [m for m in config.LOCAL_MODELS if m.menu or m is default]


def server_claude_key() -> bool:
    """The server has a real Anthropic key of its own. An empty or placeholder value doesn't count, so visitors are
    asked for their own key instead of meeting a rejected request."""
    return bool(KEY_SHAPE.fullmatch(os.environ.get("ANTHROPIC_API_KEY", "").strip()))


def menu() -> list[str] | None:
    """QAREED_MENU: the models a server offers, in menu order (e.g. "gemini,own,fanar,claude"). Unset: all."""
    names = [n.strip().lower() for n in os.environ.get("QAREED_MENU", "").split(",") if n.strip()]
    return names or None


def available() -> list[dict]:
    """What this server offers, for menus and `qareed doctor`: everything usable here, or the QAREED_MENU list."""
    out = _available()
    wanted = menu()
    if not wanted:
        return out
    rank = {n: i for i, n in enumerate(wanted)}
    keep = [a for a in out if a["name"] in rank or any(a["name"].startswith(n + "-") for n in rank if n == "claude")]
    return sorted(keep, key=lambda a: rank.get(a["name"], rank.get("claude", 99) + 0.5))


def _available() -> list[dict]:
    """What this machine can use right now, for menus and `qareed doctor`."""
    from .llamacpp import model_cached
    mem = config.memory_gb()
    out = []
    for m in local_models():
        fits = config.fits(m)
        have = model_cached(m)
        if not platform_suffix():
            note = "no prebuilt llama.cpp for this machine; use Docker or Ollama"
        elif not fits:
            note = f"needs about {m.memory_gb} GB of memory; this machine has {mem:.0f} GB"
        else:
            note = "downloaded" if have else f"open model; downloads {m.download_gb:g} GB the first time it is used"
        out.append({"name": m.name, "label": f"{m.title} (open model{'' if have else f', {m.download_gb:g} GB download'})",
                    "ready": bool(platform_suffix()) and fits, "note": note, "local": True, "downloaded": have, "thinking": "optional",
                    "think_default": m.think and gpu_requested(),
                    "download_gb": m.download_gb})
    from ..train.fmt import latest_model
    own = latest_model()
    m = re.search(r"qwen[\d.]*-[\d.]+b", own.stem, re.I) if own else None
    out.append({"name": "own", "label": "Qareed's own model" + (f" ({m[0].replace('qwen', 'Qwen').replace('b', 'B')} fine-tuned)"
                                                               if m else f" ({own.stem})" if own else " (not trained yet)"),
                "ready": bool(own and platform_suffix()), "local": True, "downloaded": True, "download_gb": 0,
                "note": "a small open model fine-tuned on classical poetry" if own else "train it with train.ps1 or train.sh",
                "thinking": None, "api": "own"})
    for name, model in config.OPENROUTER_MODELS.items():
        out.append({"name": name, "label": f"{_openrouter_title(model)} via OpenRouter",
                    "ready": bool(os.environ.get("OPENROUTER_API_KEY")), "note": "set OPENROUTER_API_KEY to enable",
                    "thinking": "optional"})
    out.append({"name": "gemini", "label": "Google Gemini (free tier)", "ready": bool(os.environ.get("GEMINI_API_KEY")),
                "note": "free with a key from Google AI Studio; set GEMINI_API_KEY to enable", "api": "gemini",
                "thinking": "always", "own_key": True})
    out.append({"name": "fanar", "label": "Fanar-Diwan (QCRI)", "ready": bool(os.environ.get("FANAR_API_KEY")),
                "note": "Qatar's Arabic poetry model; set FANAR_API_KEY to enable", "api": "fanar", "thinking": "optional",
                "own_key": True})
    for cm in config.CLAUDE_MODELS:
        out.append({"name": cm.name, "label": f"{cm.title} (Anthropic API)", "ready": server_claude_key(),
                    "note": f"{cm.note}; set ANTHROPIC_API_KEY to enable", "api": "anthropic", "thinking": "always",
                    "own_key": True})          # the web page can run it with a key the visitor types in
    out.append({"name": "openai", "label": f"OpenAI-compatible ({os.environ.get('OPENAI_BASE_URL', 'api.openai.com')})",
                "ready": bool(os.environ.get("OPENAI_API_KEY")), "note": "set OPENAI_API_KEY (and OPENAI_BASE_URL) to enable"})
    om = ollama_models()
    out.append({"name": "ollama", "label": f"Ollama ({os.environ.get('QAREED_OLLAMA_MODEL') or (om[0] if om else 'not running')})",
                "ready": bool(om), "note": "start Ollama and pull a model to enable"})
    out.append({"name": "mock", "label": "Mock (canned answers, for tests)", "ready": True, "note": "for tests only"})
    return out


def _openrouter_title(model: str) -> str:
    m = model.split("/")[-1]
    return "Qwen" + m[4:].replace("-a3b", "-A3B").replace("b", "B") if m.startswith("qwen") else m


KEY_SHAPE = re.compile(r"sk-ant-[A-Za-z0-9_-]{10,300}")
PLAIN_KEY = re.compile(r"[!-~]{8,300}")          # Fanar and Google don't promise a format: any plain text without spaces

# Where a provider that runs on the caller's own key gets it from: company, environment variable
KEY_OWNER = {n: ("Anthropic", "ANTHROPIC_API_KEY") for n in config.CLAUDE_BY_NAME} | {
    "fanar": ("Fanar", "FANAR_API_KEY"), "gemini": ("Gemini", "GEMINI_API_KEY")}


def _fanar(key: str) -> Provider:
    from .fanar import Fanar
    return Fanar(key, config.FANAR_BASE_URL, config.FANAR_POET, config.FANAR_MODEL)


def _gemini(key: str) -> Provider:
    from .gemini import Gemini
    return Gemini(key, config.GEMINI_BASE_URL, config.GEMINI_MODELS, config.GEMINI_AIDES,
                  os.environ.get("QAREED_GEMINI_EFFORT", "").strip().lower() or None)


def with_key(name: str, key: str) -> Provider:
    """A provider for one request, with the caller's own key. Never cached, so the key goes with it."""
    if name in ("fanar", "gemini"):
        if not PLAIN_KEY.fullmatch(key):
            raise ProviderError(f"That doesn't look like a {KEY_OWNER[name][0]} API key: it should be one line without spaces.")
        return _fanar(key) if name == "fanar" else _gemini(key)
    from .anthropic import Claude
    if not KEY_SHAPE.fullmatch(key):
        raise ProviderError("That doesn't look like an Anthropic API key. Keys start with sk-ant-.")
    cm = config.CLAUDE_BY_NAME[name]
    return Claude(key, cm.model, cm.title, name=cm.name, price=cm.price)


def resolve(name: str | None = None) -> Provider:
    name = (name or os.environ.get("QAREED_PROVIDER") or "auto").lower()
    if name == "auto":
        if server_claude_key():
            name = "claude"
        elif os.environ.get("OPENAI_API_KEY"):
            name = "openai"
        elif os.environ.get("GEMINI_API_KEY"):
            name = "gemini"
        elif os.environ.get("OPENROUTER_API_KEY"):
            name = "openrouter"
        elif platform_suffix() is None and ollama_models():
            name = "ollama"
        else:
            name = "local"
    name = _local_name(name)
    if name in config.CLAUDE_BY_NAME:
        name = config.CLAUDE_BY_NAME[name].name                  # "claude-sonnet" is another name for "claude"
    if name in _cache:
        return _cache[name]
    if name in config.LOCAL_BY_NAME:
        p: Provider = LlamaCpp(config.LOCAL_BY_NAME[name])
    elif name in ("own", "qareed"):
        from .own import OwnModel
        p = OwnModel()
    elif name in config.CLAUDE_BY_NAME:
        from .anthropic import Claude
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ProviderError("Set ANTHROPIC_API_KEY to use Claude, or drop --provider to use the local model.")
        cm = config.CLAUDE_BY_NAME[name]
        p = Claude(key, cm.model, cm.title, name=cm.name, price=cm.price)
    elif name == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise ProviderError("Set GEMINI_API_KEY to use Gemini. Keys are free at https://aistudio.google.com/apikey.")
        p = _gemini(key)
    elif name == "fanar":
        key = os.environ.get("FANAR_API_KEY", "").strip()
        if not key:
            raise ProviderError("Set FANAR_API_KEY to use Fanar. Request a key at https://api.fanar.qa/request.")
        p = _fanar(key)
    elif name == "openai":
        from .openai_compat import OpenAICompatible
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ProviderError("Set OPENAI_API_KEY (and OPENAI_BASE_URL for other services) to use this provider.")
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        p = OpenAICompatible(base, config.OPENAI_MODEL, key, f"OpenAI-compatible ({config.OPENAI_MODEL})")
    elif name in config.OPENROUTER_MODELS:
        from .openai_compat import OpenAICompatible
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ProviderError("Set OPENROUTER_API_KEY to use OpenRouter.")
        # Qwen3.6 thinks before answering unless told not to; for verse that only adds time and cost
        p = OpenAICompatible("https://openrouter.ai/api/v1", config.OPENROUTER_MODELS[name], key,
                             f"{_openrouter_title(config.OPENROUTER_MODELS[name])} (OpenRouter API)", name=name,
                             extra={"reasoning": {"enabled": False}})
    elif name == "ollama":
        from .openai_compat import OpenAICompatible
        models = ollama_models()
        if not models:
            raise ProviderError("Ollama is not running on this machine (http://127.0.0.1:11434).")
        model = os.environ.get("QAREED_OLLAMA_MODEL") or next((m for m in models if "qwen" in m.lower()), models[0])
        p = OpenAICompatible("http://127.0.0.1:11434/v1", model, None, f"Ollama ({model})", name="ollama")
    elif name == "mock":
        from .mock import Mock
        p = Mock()
    else:
        local = ", ".join(m.name for m in config.LOCAL_MODELS)
        raise ProviderError(f"Unknown provider '{name}'. Choose auto, local, {local}, gemini, fanar, claude, claude-opus, claude-haiku, "
                            "openrouter, openrouter-27b, openai, ollama or mock.")
    _cache[name] = p
    return p


def close_all() -> None:
    for p in _cache.values():
        p.close()


__all__ = ["Provider", "ProviderError", "available", "local_models", "resolve", "with_key", "close_all", "strip_think"]
