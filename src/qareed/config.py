"""Paths and settings. Everything lives under one cache folder; nothing needs configuring.

Override with environment variables if you want:
  QAREED_HOME            cache folder (default: ~/.cache/qareed, or %LOCALAPPDATA%\\qareed on Windows)
  QAREED_PROVIDER        auto | local (= qwen-9b) | qwen-27b[-compact] | qwen-35b[-compact] | gemini | fanar | claude | claude-opus | claude-haiku
                         | openrouter | openai | ollama | mock
  QAREED_LOCAL_MODEL     Hugging Face repo of the default local model (default: unsloth/Qwen3.5-9B-GGUF)
  QAREED_LOCAL_QUANT     quantization to pick from that repo (default: Q4_K_M)
  QAREED_THINK_TOKENS    most tokens a Qwen model may think before the draft with "let it think" (default 4096;
                         half of that before each repair)
  GEMINI_API_KEY         enables Google Gemini (free keys: https://aistudio.google.com/apikey)
                         (QAREED_GEMINI_MODELS and QAREED_GEMINI_AIDES list the models to use, best first;
                         QAREED_GEMINI_EFFORT = low | medium | high)
  FANAR_API_KEY          enables Fanar, QCRI's Arabic models (request a key at https://api.fanar.qa/request)
                         (QAREED_FANAR_POET, QAREED_FANAR_MODEL and FANAR_BASE_URL change what is called)
  QAREED_LOCAL_MODELS    which local models to offer, e.g. "local,qwen-35b" (default: all that fit in memory)
  ANTHROPIC_API_KEY      enables the Claude models: claude (Sonnet 5.5), claude-opus, claude-haiku
                         (QAREED_CLAUDE_MODEL replaces Sonnet 5.5; QAREED_CLAUDE_EFFORT = low | medium | high)
  OPENAI_API_KEY         enables an OpenAI-compatible API  (OPENAI_BASE_URL, QAREED_OPENAI_MODEL)
  OPENROUTER_API_KEY     enables OpenRouter: openrouter (Qwen3.6-35B-A3B, or QAREED_OPENROUTER_MODEL)
                         and openrouter-27b (Qwen3.8-27B)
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


LOCAL_MODEL_REPO = os.environ.get("QAREED_LOCAL_MODEL", "unsloth/Qwen3.5-9B-GGUF")
LOCAL_MODEL_QUANT = os.environ.get("QAREED_LOCAL_QUANT", "Q4_K_M")


@dataclass(frozen=True)
class LocalModel:
    """An open model that runs on this machine through llama.cpp."""
    name: str            # provider name, e.g. "qwen-9b"
    title: str           # "Qwen3.5-9B"
    repo: str            # Hugging Face repo with GGUF files
    quant: str           # quantization, matched against the end of the file name
    download_gb: float
    memory_gb: int       # total memory the machine should have for it to run without swapping
    small: bool = False  # short instructions without the feet (small models copy them)
    fallbacks: tuple = ()
    think: bool = False  # tick "let it think" by default (in GPU mode only: on a CPU it takes far too long)
    menu: bool = True    # False: too weak to offer unless nothing bigger fits; still works with -p


DEFAULT_LOCAL = "qwen-9b"

# Smallest first. "compact" files are the same models squeezed to 2 or 3 bits per weight, for 18 GB machines.
LOCAL_MODELS = [
    LocalModel("qwen-2b", "Qwen3.5-2B", "unsloth/Qwen3.5-2B-GGUF", "Q4_K_M", 1.3, 4, small=True, menu=False,
               fallbacks=("lmstudio-community/Qwen3.5-2B-GGUF",)),
    LocalModel("qwen-4b", "Qwen3.5-4B", "unsloth/Qwen3.5-4B-GGUF", "Q4_K_M", 2.7, 8, small=True, think=True),
    LocalModel(DEFAULT_LOCAL, "Qwen3.5-9B" if LOCAL_MODEL_REPO == "unsloth/Qwen3.5-9B-GGUF"
               else LOCAL_MODEL_REPO.split("/")[-1].replace("-GGUF", ""), LOCAL_MODEL_REPO, LOCAL_MODEL_QUANT, 5.7, 12),
    LocalModel("qwen-27b-compact", "Qwen3.8-27B compact", "unsloth/Qwen3.8-27B-GGUF", "UD-IQ3_XXS", 10.9, 18),
    LocalModel("qwen-35b-compact", "Qwen3.6-35B-A3B compact", "unsloth/Qwen3.6-35B-A3B-GGUF", "UD-Q2_K_XL", 12.3, 18),
    LocalModel("qwen-27b", "Qwen3.8-27B", "unsloth/Qwen3.8-27B-GGUF", "UD-Q4_K_M", 16.6, 24),
    LocalModel("qwen-35b", "Qwen3.6-35B-A3B", "unsloth/Qwen3.6-35B-A3B-GGUF", "UD-Q4_K_M", 22.1, 32),
]
LOCAL_BY_NAME = {m.name: m for m in LOCAL_MODELS}


def memory_gb() -> float | None:
    """Total physical memory in GB as machines are sold (an 18 GB Mac gives 18), or None where the platform
    doesn't say (then every model is offered)."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return None


def fits(m: LocalModel) -> bool:
    mem = memory_gb()
    return mem is None or mem >= m.memory_gb * 0.95          # machines report a little under their nominal size


def default_local() -> LocalModel:
    """What "local" means on this machine: Qwen3.5-9B, or the biggest smaller model where that doesn't fit."""
    upto = LOCAL_MODELS[:LOCAL_MODELS.index(LOCAL_BY_NAME[DEFAULT_LOCAL]) + 1]
    return next((m for m in reversed(upto) if fits(m)), LOCAL_MODELS[0])


LLAMA_CPP_TAG = os.environ.get("QAREED_LLAMA_TAG", "b13572")     # llama.cpp release with Qwen3.5 support
CLAUDE_MODEL = os.environ.get("QAREED_CLAUDE_MODEL", "claude-sonnet-5-5")

# Dollars per million input and output tokens (thinking is billed as output), from Anthropic's price list.
CLAUDE_PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


@dataclass
class ApiModel:
    name: str          # provider name in menus and --provider
    model: str         # API model id
    title: str
    note: str

    @property
    def price(self) -> tuple[float, float] | None:
        return CLAUDE_PRICES.get(self.model)


CLAUDE_MODELS = [
    ApiModel("claude-opus", "claude-opus-5-5", "Claude Opus 5.5", "most capable; about twice the cost of Sonnet"),
    ApiModel("claude", CLAUDE_MODEL, "Claude Sonnet 5.5" if CLAUDE_MODEL == "claude-sonnet-5-5" else CLAUDE_MODEL,
             "a balance of quality and cost"),
    ApiModel("claude-haiku", "claude-haiku-5-5", "Claude Haiku 5.5", "fastest and cheapest"),
]
CLAUDE_BY_NAME = {m.name: m for m in CLAUDE_MODELS} | {"claude-sonnet": CLAUDE_MODELS[1]}
OPENAI_MODEL = os.environ.get("QAREED_OPENAI_MODEL", "gpt-4o-mini")
OPENROUTER_MODEL = os.environ.get("QAREED_OPENROUTER_MODEL", "qwen/qwen3.6-35b-a3b")
def _list(env: str, default: str) -> list[str]:
    return [m.strip() for m in os.environ.get(env, default).split(",") if m.strip()]


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
# In order of use. On 27 Dec 2026, from the server: 3.8 Flash answered in 9 s, 3.7 Flash in 76 s, 3.5 Flash in 23 s;
# 4 Hydrogen and 3.6 Flash answered "high demand" (503), Hydrogen only after two minutes.
GEMINI_MODELS = _list("QAREED_GEMINI_MODELS", "gemini-3.8-flash,gemini-3.7-flash,gemini-4-hydrogen")
GEMINI_AIDES = _list("QAREED_GEMINI_AIDES", "gemini-3.5-flash,gemini-3.6-flash")                       # blind test and critic
FANAR_BASE_URL = os.environ.get("FANAR_BASE_URL", "https://api.fanar.qa/v1")
FANAR_POET = os.environ.get("QAREED_FANAR_POET", "Fanar-Diwan")            # writes the verses
FANAR_MODEL = os.environ.get("QAREED_FANAR_MODEL", "Fanar-C-2-27B")        # vowel marks, repairs, blind test, critic
OPENROUTER_MODELS = {"openrouter": OPENROUTER_MODEL, "openrouter-27b": "qwen/qwen3.8-27b"}
CONTEXT = 8192                  # room for the instructions, the thinking and the poem
THINK_TOKENS = int(os.environ.get("QAREED_THINK_TOKENS", "4096"))      # most a model may think before a draft; half of it before a repair
