"""Paths and settings. Everything lives under one cache folder; nothing needs configuring.

Override with environment variables if you want:
  QAREED_HOME            cache folder (default: ~/.cache/qareed, or %LOCALAPPDATA%\\qareed on Windows)
  QAREED_PROVIDER        auto | local | claude | openai | ollama | mock      (default: auto)
  QAREED_LOCAL_MODEL     Hugging Face repo of the local GGUF model (default: unsloth/Qwen3.5-2B-GGUF)
  QAREED_LOCAL_QUANT     quantization to pick from that repo (default: Q4_K_M)
  ANTHROPIC_API_KEY      enables the Claude provider       (QAREED_CLAUDE_MODEL, default claude-sonnet-5-5)
  OPENAI_API_KEY         enables an OpenAI-compatible API  (OPENAI_BASE_URL, QAREED_OPENAI_MODEL)
  QAREED_OLLAMA_MODEL    model to use when a local Ollama server is running
"""
from __future__ import annotations

import os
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
LLAMA_CPP_TAG = os.environ.get("QAREED_LLAMA_TAG", "b13572")     # llama.cpp release with Qwen3.5 support
CLAUDE_MODEL = os.environ.get("QAREED_CLAUDE_MODEL", "claude-sonnet-5-5")
OPENAI_MODEL = os.environ.get("QAREED_OPENAI_MODEL", "gpt-4o-mini")
CONTEXT = 4096
