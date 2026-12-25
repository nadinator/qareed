"""Paths and settings. Everything lives under one cache folder; nothing needs configuring.

Override with environment variables if you want:
  QAREED_HOME            cache folder (default: ~/.cache/qareed, or %LOCALAPPDATA%\\qareed on Windows)
  QAREED_PROVIDER        auto | local | qwen-4b | qwen-9b | qwen-35b | claude | openai | ollama | mock
  QAREED_LOCAL_MODEL     Hugging Face repo of the default local model (default: unsloth/Qwen3.5-2B-GGUF)
  QAREED_LOCAL_QUANT     quantization to pick from that repo (default: Q4_K_M)
  QAREED_LOCAL_MODELS    which local models to offer, e.g. "local,qwen-4b" (default: all that fit in memory)
  ANTHROPIC_API_KEY      enables the Claude provider       (QAREED_CLAUDE_MODEL, default claude-sonnet-5-5)
  OPENAI_API_KEY         enables an OpenAI-compatible API  (OPENAI_BASE_URL, QAREED_OPENAI_MODEL)
  OPENROUTER_API_KEY     enables OpenRouter (QAREED_OPENROUTER_MODEL, default qwen/qwen3.6-35b-a3b)
  QAREED_OLLAMA_MODEL    model to use when a local Ollama server is running
"""
from __future__ import annotations

import os
from dataclasses import dataclass
import platform
from pathlib import Path


def home() -> Path:
    if os.environ.get("QAREED_HOME"):
        p = Path(os.environ["QAREED_HOME"]).expanduser()
    elif platform.system() == "Windows":
        p = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "qareed"
    else:
        p = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "qareed"
    p.mkdir(parents=True, exist_ok=True)
    return p


def sub(name: str) -> Path:
    p = home() / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir() -> Path:
    """Poems, reports and benchmark results: ./results next to where the command runs."""
    p = Path(os.environ.get("QAREED_RESULTS", Path.cwd() / "results"))
    p.mkdir(parents=True, exist_ok=True)
    return p


LOCAL_MODEL_REPO = os.environ.get("QAREED_LOCAL_MODEL", "unsloth/Qwen3.5-2B-GGUF")
LOCAL_MODEL_QUANT = os.environ.get("QAREED_LOCAL_QUANT", "Q4_K_M")
FALLBACK_MODEL_REPOS = ["unsloth/Qwen3.5-2B-GGUF", "lmstudio-community/Qwen3.5-2B-GGUF"]


@dataclass(frozen=True)
class LocalModel:
    """An open model that runs on this machine through llama.cpp."""
    name: str            # provider name, e.g. "qwen-9b"
    title: str           # "Qwen3.5-9B"
    repo: str            # Hugging Face repo with GGUF files
    quant: str           # quantization, matched against the end of the file name
    download_gb: float
    memory_gb: int       # total memory the machine should have for it to run without swapping
    small: bool          # short instructions without the feet (small models copy them)
    fallbacks: tuple = ()


# Smallest first. "local" keeps its old name so existing settings and scripts still work.
LOCAL_MODELS = [
    LocalModel("local", "Qwen3.5-2B", LOCAL_MODEL_REPO, LOCAL_MODEL_QUANT, 1.3, 4, True,
               tuple(r for r in FALLBACK_MODEL_REPOS if r != LOCAL_MODEL_REPO)),
    LocalModel("qwen-4b", "Qwen3.5-4B", "unsloth/Qwen3.5-4B-GGUF", "Q4_K_M", 2.7, 8, True),
    LocalModel("qwen-9b", "Qwen3.5-9B", "unsloth/Qwen3.5-9B-GGUF", "Q4_K_M", 5.7, 12, False),
    LocalModel("qwen-35b", "Qwen3.6-35B-A3B", "unsloth/Qwen3.6-35B-A3B-GGUF", "UD-Q4_K_M", 22.1, 32, False),
]
LOCAL_BY_NAME = {m.name: m for m in LOCAL_MODELS} | {"qwen-2b": LOCAL_MODELS[0]}


def memory_gb() -> float | None:
    """Total physical memory, or None where the platform doesn't say (then every model is offered)."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        return None
LLAMA_CPP_TAG = os.environ.get("QAREED_LLAMA_TAG", "b13572")     # llama.cpp release with Qwen3.5 support
CLAUDE_MODEL = os.environ.get("QAREED_CLAUDE_MODEL", "claude-sonnet-5-5")
OPENAI_MODEL = os.environ.get("QAREED_OPENAI_MODEL", "gpt-4o-mini")
OPENROUTER_MODEL = os.environ.get("QAREED_OPENROUTER_MODEL", "qwen/qwen3.6-35b-a3b")
CONTEXT = 4096
