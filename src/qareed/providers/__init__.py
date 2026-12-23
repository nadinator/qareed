"""Pick a model provider. With no configuration: Claude if ANTHROPIC_API_KEY is set, an OpenAI-compatible
API if OPENAI_API_KEY is set, otherwise the local open-weight model (downloaded on first run)."""
from __future__ import annotations

import os

import httpx

from .. import config
from .base import Provider, ProviderError, strip_think
from .llamacpp import LlamaCpp, platform_suffix

_cache: dict[str, Provider] = {}


def ollama_models() -> list[str]:
    try:
        r = httpx.get("http://127.0.0.1:11434/api/tags", timeout=1.5)
        return [m["name"] for m in r.json().get("models", [])]
    except (httpx.HTTPError, ValueError, KeyError):
        return []


def available() -> list[dict]:
    """What this machine can use right now, for menus and `qareed doctor`."""
    out = [{"name": "local", "label": LlamaCpp().label, "ready": platform_suffix() is not None,
            "note": "no key needed; downloads about 1.3 GB on first run" if platform_suffix() else
                    "no prebuilt llama.cpp for this machine; use Docker or Ollama"}]
    out.append({"name": "claude", "label": f"Claude ({config.CLAUDE_MODEL})", "ready": bool(os.environ.get("ANTHROPIC_API_KEY")),
                "note": "set ANTHROPIC_API_KEY to enable"})
    out.append({"name": "openai", "label": f"OpenAI-compatible ({os.environ.get('OPENAI_BASE_URL', 'api.openai.com')})",
                "ready": bool(os.environ.get("OPENAI_API_KEY")), "note": "set OPENAI_API_KEY (and OPENAI_BASE_URL) to enable"})
    om = ollama_models()
    out.append({"name": "ollama", "label": f"Ollama ({os.environ.get('QAREED_OLLAMA_MODEL') or (om[0] if om else 'not running')})",
                "ready": bool(om), "note": "start Ollama and pull a model to enable"})
    out.append({"name": "mock", "label": "Mock (canned answers, for tests)", "ready": True, "note": "for tests only"})
    return out


def resolve(name: str | None = None) -> Provider:
    name = (name or os.environ.get("QAREED_PROVIDER") or "auto").lower()
    if name == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            name = "claude"
        elif os.environ.get("OPENAI_API_KEY"):
            name = "openai"
        elif platform_suffix() is None and ollama_models():
            name = "ollama"
        else:
            name = "local"
    if name in _cache:
        return _cache[name]
    if name == "local":
        p: Provider = LlamaCpp()
    elif name == "claude":
        from .anthropic import Claude
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ProviderError("Set ANTHROPIC_API_KEY to use Claude, or drop --provider to use the local model.")
        p = Claude(key, config.CLAUDE_MODEL)
    elif name == "openai":
        from .openai_compat import OpenAICompatible
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ProviderError("Set OPENAI_API_KEY (and OPENAI_BASE_URL for other services) to use this provider.")
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        p = OpenAICompatible(base, config.OPENAI_MODEL, key, f"OpenAI-compatible ({config.OPENAI_MODEL})")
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
        raise ProviderError(f"Unknown provider '{name}'. Choose auto, local, claude, openai, ollama or mock.")
    _cache[name] = p
    return p


def close_all() -> None:
    for p in _cache.values():
        p.close()


__all__ = ["Provider", "ProviderError", "available", "resolve", "close_all", "strip_think"]
