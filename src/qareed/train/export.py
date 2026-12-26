"""From a trained adapter to one GGUF file that the app runs with llama.cpp, like any other local model.

1. Merge the LoRA adapter into the base model (on the processor, about 4 GB of memory for 1.7B).
2. Convert to GGUF with llama.cpp's own converter, from the same llama.cpp release the app uses.
   Q8_0 keeps almost all the quality; Q4_K_M (with --small) is smaller and faster on a weak processor.
"""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Callable

from .. import config
from .fmt import work_dir

SOURCE_ZIP = "https://github.com/ggml-org/llama.cpp/archive/refs/tags/{tag}.zip"
NEEDED = ("convert_hf_to_gguf.py", "conversion/", "gguf-py/")


def short(base: str) -> str:
    """'Qwen/Qwen3-1.7B' -> 'qwen3-1.7b'."""
    return re.sub(r"[^a-z0-9.\-]+", "-", base.rstrip("/").split("/")[-1].lower()).strip("-")


def converter(say: Callable[[str], None] = print) -> Path:
    """The folder with llama.cpp's converter: QAREED_LLAMA_SRC, or the release's source, downloaded once."""
    if os.environ.get("QAREED_LLAMA_SRC"):
        return Path(os.environ["QAREED_LLAMA_SRC"])
    tag = config.LLAMA_CPP_TAG
    dest = config.sub("llama.cpp") / f"src-{tag}"
    if (dest / "convert_hf_to_gguf.py").exists():
        return dest
    import httpx
    say(f"downloading llama.cpp's converter ({tag}, about 45 MB)")
    data = httpx.get(SOURCE_ZIP.format(tag=tag), follow_redirects=True, timeout=300).raise_for_status().content
    tmp = dest.with_name(dest.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            rel = name.split("/", 1)[1] if "/" in name else ""
            if rel and any(rel == n or (n.endswith("/") and rel.startswith(n)) for n in NEEDED) and not name.endswith("/"):
                out = tmp / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(name))
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    return dest


def merge(run_dir: Path, base: str, out: Path, say: Callable[[str], None] = print) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    say(f"merging the adapter into {base}")
    try:
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(run_dir / "adapter")).merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(run_dir / "adapter")).save_pretrained(str(out))
    return out


def hf_folder(base: str) -> str:
    """A local folder for a Hugging Face model name (already downloaded for training)."""
    if Path(base).exists():
        return base
    from huggingface_hub import snapshot_download
    return snapshot_download(base, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])


def to_gguf(hf_dir: Path | str, out_file: Path, small: bool = False, say: Callable[[str], None] = print) -> Path:
    src = converter(say)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    q8 = out_file if not small else out_file.with_name(out_file.stem + "-q8_0.tmp.gguf")
    say(f"converting to GGUF: {out_file.name}")
    env = {**os.environ, "PYTHONPATH": str(src / "gguf-py") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    r = subprocess.run([sys.executable, str(src / "convert_hf_to_gguf.py"), str(hf_dir), "--outfile", str(q8),
                        "--outtype", "q8_0"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError("The GGUF converter failed:\n" + (r.stderr or r.stdout)[-2000:])
    if small:
        from ..providers.llamacpp import ensure_runtime, runtimes
        server = ensure_runtime(runtimes(gpu=False)[-1])
        quant = next((p for p in server.parent.iterdir() if p.name in ("llama-quantize", "llama-quantize.exe")), None)
        if not quant:
            raise RuntimeError("This llama.cpp runtime has no llama-quantize; use the Q8_0 file instead.")
        r = subprocess.run([str(quant), "--allow-requantize", str(q8), str(out_file), "Q4_K_M"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", cwd=str(server.parent))
        q8.unlink(missing_ok=True)
        if r.returncode != 0:
            raise RuntimeError("llama-quantize failed:\n" + (r.stderr or r.stdout)[-2000:])
    return out_file


def export(run_dir: Path, base: str, small: bool = False, keep_merged: bool = False,
           say: Callable[[str], None] = print) -> Path:
    if not (run_dir / "adapter").exists():
        raise RuntimeError(f"{run_dir} has no finished adapter yet: run `qareed train run` until it finishes.")
    merged = merge(run_dir, base, run_dir / "merged", say)
    out = work_dir() / "models" / f"qareed-{short(base)}-{run_dir.name}-{'q4_k_m' if small else 'q8_0'}.gguf"
    to_gguf(merged, out, small, say)
    if not keep_merged:
        shutil.rmtree(merged, ignore_errors=True)
    return out


def export_base(base: str, small: bool = False, say: Callable[[str], None] = print) -> Path:
    """The untrained base model as GGUF, to compare against."""
    out = work_dir() / "models" / f"base-{short(base)}-{'q4_k_m' if small else 'q8_0'}.gguf"
    if not out.exists():
        to_gguf(hf_folder(base), out, small, say)
    return out
