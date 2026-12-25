"""Local models: llama.cpp's prebuilt server + an open-weight Qwen GGUF model, both fetched on first use.

Nothing is compiled: the official llama.cpp release binary for this OS is downloaded once into the
cache, each model file (config.LOCAL_MODELS: Qwen3.5-2B by default, about 1.3 GB) is downloaded once from
Hugging Face when it is first chosen, and the server runs on 127.0.0.1 while Qareed is running. Only one
model is loaded at a time. After the downloads, generation needs no network at all.
"""
from __future__ import annotations

import atexit
import os
import platform
import re
import shutil
import socket
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path

import httpx

from .. import config
from .base import Progress, Provider, ProviderError
from .download import download
from .openai_compat import chat

RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/{tag}/llama-{tag}-bin-{suffix}"
LATEST_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"


def platform_suffix() -> str | None:
    system, machine = platform.system(), platform.machine().lower()
    arm = machine in ("arm64", "aarch64")
    if system == "Darwin":
        return "macos-arm64.tar.gz" if arm else None          # llama.cpp ships no CPU build for Intel Macs
    if system == "Linux":
        return "ubuntu-arm64.tar.gz" if arm else "ubuntu-x64.tar.gz"
    if system == "Windows":
        return "win-cpu-arm64.zip" if arm else "win-cpu-x64.zip"
    return None


def _find_server(folder: Path) -> Path | None:
    for name in ("llama-server", "llama-server.exe"):
        hits = sorted(folder.rglob(name))
        if hits:
            return hits[0]
    return None


def ensure_binary(progress: Progress | None = None) -> Path:
    suffix = platform_suffix()
    if not suffix:
        raise ProviderError(
            f"llama.cpp has no prebuilt CPU server for {platform.system()} {platform.machine()}. "
            "Use Docker (docker compose up), or install Ollama and run with --provider ollama.")
    if os.environ.get("QAREED_LLAMA_DIR"):              # a runtime baked into an image (see Dockerfile)
        found = _find_server(Path(os.environ["QAREED_LLAMA_DIR"]))
        if found:
            return found
    root = config.sub("llama.cpp")
    for tag_dir in sorted(root.glob("b*"), reverse=True):
        found = _find_server(tag_dir)
        if found:
            return found
    tag = config.LLAMA_CPP_TAG
    url = RELEASE.format(tag=tag, suffix=suffix)
    archive = root / f"llama-{tag}-{suffix}"
    try:
        download(url, archive, "llama.cpp runtime", progress)
    except ProviderError:
        # the pinned release lacks this asset: take the newest release instead
        try:
            rel = httpx.get(LATEST_API, timeout=20, headers={"Accept": "application/vnd.github+json"}).json()
            tag = rel["tag_name"]
            asset = next(a for a in rel["assets"] if a["name"].endswith("bin-" + suffix))
            archive = root / asset["name"]
            download(asset["browser_download_url"], archive, "llama.cpp runtime", progress)
        except (StopIteration, KeyError, httpx.HTTPError, ValueError) as e:
            raise ProviderError(f"Could not download the llama.cpp runtime: {e}") from e
    dest = root / tag
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(dest)
    archive.unlink(missing_ok=True)
    server = _find_server(dest)
    if not server:
        raise ProviderError("The llama.cpp archive did not contain llama-server.")
    if platform.system() != "Windows":
        for f in server.parent.iterdir():
            if f.is_file():
                f.chmod(f.stat().st_mode | 0o111)
    return server


def _model_candidates(repo: str, quant: str) -> list[str]:
    """Ask Hugging Face which files the repo has and pick the one for this quantization."""
    try:
        info = httpx.get(f"https://huggingface.co/api/models/{repo}", timeout=20, follow_redirects=True).json()
        files = [s["rfilename"] for s in info.get("siblings", [])]
        hits = [f for f in files if f.lower().endswith(f"{quant.lower()}.gguf") and "mmproj" not in f.lower()]
        if hits:
            return sorted(hits, key=len)
    except (httpx.HTTPError, ValueError):
        pass
    base = repo.split("/")[-1].replace("-GGUF", "")
    return [f"{base}-{quant}.gguf"]


def _cached_file(spec: config.LocalModel) -> Path | None:
    """The model's file in the cache, matched by model name and quantization so models never mix up."""
    folder = config.sub("models")
    for repo in (spec.repo, *spec.fallbacks):
        base = repo.split("/")[-1].replace("-GGUF", "")
        hits = sorted(p for p in folder.glob(f"{base}*{spec.quant}.gguf") if not p.name.endswith(".part"))
        if hits:
            return hits[0]
    return None


def ensure_model(progress: Progress | None = None, spec: config.LocalModel | None = None) -> Path:
    spec = spec or config.LOCAL_MODELS[0]
    folder = config.sub("models")
    existing = _cached_file(spec)
    if existing:
        return existing
    last = None
    for repo in (spec.repo, *spec.fallbacks):
        for fname in _model_candidates(repo, spec.quant):
            dest = folder / Path(fname).name
            if dest.exists():
                return dest
            try:
                return download(f"https://huggingface.co/{repo}/resolve/main/{fname}", dest,
                                f"model {Path(fname).name}", progress)
            except ProviderError as e:
                last = e
    raise ProviderError(f"Could not download the local model: {last}")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_running: list["LlamaCpp"] = []          # at most one model in memory: starting one stops the others


class LlamaCpp(Provider):
    local = True                         # runs on this machine: lighter defaults (see pipeline.compose.Options)
    lock_key = "local"                   # all local models share one lock, since they share the machine

    def __init__(self, spec: config.LocalModel | None = None):
        self.spec = spec or config.LOCAL_MODELS[0]
        self.name = self.spec.name
        self.small = self.spec.small
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.model_path: Path | None = None
        self.label = f"Local: {self.spec.title} {self.spec.quant} (llama.cpp)"

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def prepare(self, progress: Progress | None = None) -> None:
        if self.proc and self.proc.poll() is None:
            return
        server = ensure_binary(progress)
        self.model_path = ensure_model(progress, self.spec)
        for other in [p for p in _running if p is not self]:
            other.close()
        self.port = _free_port()
        log = config.sub("logs") / "llama-server.log"
        args = [str(server), "-m", str(self.model_path), "--host", "127.0.0.1", "--port", str(self.port),
                "-c", str(config.CONTEXT), "-np", "1", "--jinja", "--reasoning-budget", "0"]
        env = dict(os.environ)
        libdir = str(server.parent)
        for var in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
            env[var] = libdir + (os.pathsep + env[var] if env.get(var) else "")
        flags = subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
        self._log = open(log, "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(args, stdout=self._log, stderr=subprocess.STDOUT, env=env, creationflags=flags)
        _running.append(self)
        atexit.register(self.close)
        if progress:
            progress("loading model into memory", 0, None)
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.proc.poll() is not None:
                tail = log.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise ProviderError(f"The local model server stopped while starting. Last log lines:\n{tail}")
            try:
                if httpx.get(f"http://127.0.0.1:{self.port}/health", timeout=2).status_code == 200:
                    if progress:
                        progress("loading model into memory", 1, 1)
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise ProviderError("The local model server did not become ready within 10 minutes.")

    def generate(self, prompt, system=None, temperature=0.7, max_tokens=1024, on_text=None, grammar=None):
        self.prepare()
        extra = {"chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
        if temperature >= 0.5:
            # Qwen's recommended sampling for non-thinking mode. Its presence_penalty of 1.5 is left out on
            # purpose: vowel marks repeat in every word of vocalized Arabic, and a presence penalty punishes that.
            extra.update(top_p=0.8, top_k=20, min_p=0.0)
        if grammar:
            extra["grammar"] = grammar
        return chat(self.base_url, "local", prompt, system, temperature, max_tokens, on_text, extra=extra)

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        if self in _running:
            _running.remove(self)


def model_cached(spec: config.LocalModel | None = None) -> bool:
    return _cached_file(spec or config.LOCAL_MODELS[0]) is not None


def binary_cached() -> bool:
    if os.environ.get("QAREED_LLAMA_DIR") and _find_server(Path(os.environ["QAREED_LLAMA_DIR"])):
        return True
    return any(_find_server(d) for d in config.sub("llama.cpp").glob("b*"))


def size_hint() -> str:
    return re.sub(r"\s+", " ", "about 1.3 GB for the model and 25 MB for the runtime, once")
