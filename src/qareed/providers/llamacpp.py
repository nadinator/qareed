"""Local models: llama.cpp's prebuilt server + an open-weight Qwen GGUF model, both fetched on first use.

Nothing is compiled: the official llama.cpp release binary for this OS is downloaded once into the
cache, each model file (config.LOCAL_MODELS: Qwen3.5-9B by default, 5.7 GB) is downloaded once from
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
from dataclasses import dataclass
from pathlib import Path

import httpx

from .. import config
from .base import Progress, Provider, ProviderError
from .download import download
from .openai_compat import chat

RELEASE_FILE = "https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}"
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


# ---------------------------------------------------------------- runtimes: CPU by default, a GPU for local testing

RUNTIME_LABEL = {"cpu": "CPU", "metal": "Apple GPU (Metal)", "cuda": "NVIDIA GPU (CUDA)", "vulkan": "GPU (Vulkan)"}


@dataclass(frozen=True)
class Runtime:
    """One llama.cpp build. assets: release file names ({tag} filled in); the first holds llama-server, the
    others (CUDA's libraries) are unpacked next to it. folder: suffix of its cache folder ("" = the CPU build)."""
    name: str
    assets: tuple
    args: tuple
    folder: str


def gpu_requested() -> bool:
    """QAREED_GPU=1, or --gpu on the command line: for testing on a laptop. Servers stay on the CPU."""
    return os.environ.get("QAREED_GPU", "").strip().lower() in ("1", "true", "yes", "on")


def has_nvidia() -> bool:
    if shutil.which("nvidia-smi"):
        return True
    if platform.system() == "Windows":
        return Path(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe").exists()
    return Path("/proc/driver/nvidia/version").exists()


def runtimes(gpu: bool | None = None) -> list[Runtime]:
    """The builds to try, best first. Each GPU build falls back to the next one if it can't start."""
    suffix = platform_suffix()
    if not suffix:
        return []
    cpu = Runtime("cpu", (f"llama-{{tag}}-bin-{suffix}",), ("--device", "none"), "")
    if not (gpu_requested() if gpu is None else gpu):
        return [cpu]
    system, arm = platform.system(), platform.machine().lower() in ("arm64", "aarch64")
    if system == "Darwin":                       # the macOS build has Metal built in: same files, GPU allowed
        return [Runtime("metal", cpu.assets, (), ""), cpu]
    out = []
    if has_nvidia() and not arm:
        if system == "Windows":
            out.append(Runtime("cuda", ("llama-{tag}-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"),
                               (), "-cuda"))
        elif system == "Linux":
            out.append(Runtime("cuda", ("llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz",
                                        "cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"), (), "-cuda"))
    arch = "arm64" if arm else "x64"
    vulkan = f"llama-{{tag}}-bin-win-vulkan-{arch}.zip" if system == "Windows" else f"llama-{{tag}}-bin-ubuntu-vulkan-{arch}.tar.gz"
    out += [Runtime("vulkan", (vulkan,), (), "-vulkan"), cpu]
    return out


def _extract(archive: Path, dest: Path) -> None:
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(dest)
    archive.unlink(missing_ok=True)


def _cached_runtime(rt: Runtime) -> Path | None:
    if not rt.folder and os.environ.get("QAREED_LLAMA_DIR"):      # a runtime baked into an image (see Dockerfile)
        found = _find_server(Path(os.environ["QAREED_LLAMA_DIR"]))
        if found:
            return found
    root = config.sub("llama.cpp")
    for d in sorted(root.glob("b*"), reverse=True):
        if (d.name.endswith(rt.folder) if rt.folder else "-" not in d.name) and d.is_dir():
            found = _find_server(d)
            if found:
                return found
    return None


def ensure_runtime(rt: Runtime, progress: Progress | None = None) -> Path:
    found = _cached_runtime(rt)
    if found:
        return found
    root = config.sub("llama.cpp")
    tag = config.LLAMA_CPP_TAG
    what = "llama.cpp runtime" + ("" if rt.name == "cpu" else f" for the {RUNTIME_LABEL[rt.name]}")
    first = rt.assets[0].format(tag=tag)
    archive = root / first
    try:
        download(RELEASE_FILE.format(tag=tag, name=first), archive, what, progress)
    except ProviderError:
        if rt.name != "cpu":
            raise
        # the pinned release lacks this file: take the newest release instead
        try:
            rel = httpx.get(LATEST_API, timeout=20, headers={"Accept": "application/vnd.github+json"}).json()
            tag = rel["tag_name"]
            asset = next(a for a in rel["assets"] if a["name"].endswith(rt.assets[0].split("bin-")[-1]))
            archive = root / asset["name"]
            download(asset["browser_download_url"], archive, what, progress)
        except (StopIteration, KeyError, httpx.HTTPError, ValueError) as e:
            raise ProviderError(f"Could not download the llama.cpp runtime: {e}") from e
    dest = root / f"{tag}{rt.folder}"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    _extract(archive, dest)
    server = _find_server(dest)
    if not server:
        raise ProviderError("The llama.cpp archive did not contain llama-server.")
    for extra in rt.assets[1:]:                  # CUDA libraries: unpack, then move them next to llama-server
        name = extra.format(tag=tag)
        tmp = dest / "_extra"
        download(RELEASE_FILE.format(tag=tag, name=name), root / name, what + " (libraries)", progress)
        _extract(root / name, tmp)
        for f in [f for f in tmp.rglob("*") if f.is_file()]:
            shutil.move(str(f), str(server.parent / f.name))
        shutil.rmtree(tmp, ignore_errors=True)
    if platform.system() != "Windows":
        for f in server.parent.iterdir():
            if f.is_file():
                f.chmod(f.stat().st_mode | 0o111)
    return server


def _env(server: Path) -> dict:
    env = dict(os.environ)
    for var in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):     # the build's own libraries sit next to llama-server
        env[var] = str(server.parent) + (os.pathsep + env[var] if env.get(var) else "")
    return env


def _devices(server: Path) -> list[str]:
    """The GPUs this llama.cpp build can use, as llama-server lists them ("NVIDIA GeForce RTX 4060", "Apple M2")."""
    try:
        out = subprocess.run([str(server), "--list-devices"], capture_output=True, text=True, timeout=90,
                             env=_env(server), creationflags=subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0)
    except (OSError, subprocess.TimeoutExpired):
        return []
    lines = (out.stdout + out.stderr).splitlines()
    start = next((i for i, l in enumerate(lines) if "Available devices" in l), None)
    if start is None:
        return []
    found = []
    for l in lines[start + 1:]:
        l = l.strip()
        if not l or l == "(none)":
            continue
        if ":" in l:                                  # "Vulkan0: NVIDIA GeForce RTX 4060 (8188 MiB, 7800 MiB free)"
            found.append(l.split(":", 1)[1].split(" (")[0].strip())
    return found


def ensure_binary(progress: Progress | None = None) -> Path:
    """The CPU runtime (what servers use)."""
    rts = runtimes(False)
    if not rts:
        raise ProviderError(
            f"llama.cpp has no prebuilt CPU server for {platform.system()} {platform.machine()}. "
            "Use Docker (docker compose up), or install Ollama and run with --provider ollama.")
    return ensure_runtime(rts[0], progress)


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
    spec = spec or config.default_local()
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


THINK_OVER = "\n\nI have used up my thinking time. I will write the final answer now.\n"


def after_thinking(grammar: str) -> str:
    """The same grammar for a model that thinks first. llama.cpp applies a grammar from the first token, so
    the thinking has to be part of it: free text up to </think>, then the answer in its fixed format."""
    return (grammar.replace("root ::=", "answer ::=", 1)
            + 'root ::= thinking "</think>" [ \\n]* answer\nthinking ::= ([^<] | "<" [^/])*\n')


class LlamaCpp(Provider):
    thinking = "optional"
    local = True                         # runs on this machine: lighter defaults (see pipeline.compose.Options)
    lock_key = "local"                   # all local models share one lock, since they share the machine
    slots = 1                            # requests the server answers at the same time

    def __init__(self, spec: config.LocalModel | None = None):
        self.spec = spec or config.default_local()
        self.name = self.spec.name
        self.small = self.spec.small
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.model_path: Path | None = None
        self.runtime: str | None = None
        self.label = f"Local: {self.spec.title} {self.spec.quant} ({'GPU testing mode' if gpu_requested() else 'CPU'})"

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def prepare(self, progress: Progress | None = None) -> None:
        if self.proc and self.proc.poll() is None:
            return
        rts = runtimes()
        if not rts:
            ensure_binary(progress)                  # raises the "no prebuilt llama.cpp" error
        errors: list[str] = []
        for i, rt in enumerate(rts):
            try:
                server = ensure_runtime(rt, progress)
                devices = [] if rt.name == "cpu" else _devices(server)
                if rt.name != "cpu" and not devices:
                    raise ProviderError("this build found no GPU it can use")
                if self.model_path is None or not self.model_path.exists():
                    self.model_path = ensure_model(progress, self.spec)
                self._start(server, rt, progress, devices[0] if devices else None)
                return
            except ProviderError as e:
                self.close()
                errors.append(f"{RUNTIME_LABEL[rt.name]}: {e}")
                if i + 1 < len(rts) and progress:
                    progress(f"{RUNTIME_LABEL[rt.name]} did not start; trying {RUNTIME_LABEL[rts[i + 1].name]}", 0, None)
        raise ProviderError("The local model could not start. " + " | ".join(errors))

    def _start(self, server: Path, rt: Runtime, progress: Progress | None, device: str | None = None) -> None:
        for other in [p for p in _running if p is not self]:
            other.close()
        self.port = _free_port()
        log = config.sub("logs") / "llama-server.log"
        args = [str(server), "-m", str(self.model_path), "--host", "127.0.0.1", "--port", str(self.port),
                "-c", str(config.CONTEXT), "-np", str(self.slots), "--jinja", "--reasoning-budget", "0", *rt.args]
        env = _env(server)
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
                    self.runtime = rt.name
                    where = RUNTIME_LABEL[rt.name] + (f": {device}" if device else "")
                    self.label = f"Local: {self.spec.title} {self.spec.quant} ({where})"
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise ProviderError("The local model server did not become ready within 10 minutes.")

    def generate(self, prompt, system=None, temperature=0.7, max_tokens=1024, on_text=None, grammar=None, think=0):
        self.prepare()
        extra: dict = {"chat_template_kwargs": {"enable_thinking": bool(think)}, "cache_prompt": True}
        if think:
            # The server ends the thinking after `think` tokens, with a last remark so the model wraps up.
            # reasoning_effort only matters to Qwen3.8, whose default asks for very long thinking.
            extra["chat_template_kwargs"]["reasoning_effort"] = "medium"
            extra.update(reasoning_budget_tokens=think, reasoning_budget_message=THINK_OVER)
            extra.update(top_p=0.95, top_k=20, min_p=0.0)          # Qwen's sampling for thinking mode
            temperature, max_tokens = 1.0, max_tokens + think + 60
        elif temperature >= 0.5:
            # Qwen's recommended sampling for non-thinking mode. Its presence_penalty of 1.5 is left out on
            # purpose: vowel marks repeat in every word of vocalized Arabic, and a presence penalty punishes that.
            extra.update(top_p=0.8, top_k=20, min_p=0.0)
        if grammar:
            extra["grammar"] = after_thinking(grammar) if think else grammar
        return chat(self.base_url, "local", prompt, system, temperature, max_tokens, on_text, extra=extra,
                    on_token=self.on_token)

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
    return _cached_file(spec or config.default_local()) is not None


def binary_cached() -> bool:
    rts = runtimes()
    return bool(rts) and _cached_runtime(rts[0]) is not None
