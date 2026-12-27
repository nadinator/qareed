"""The prompt format of Qareed's own model. Training writes examples in it, and the app asks the model in it."""
from __future__ import annotations

import os
import re
from pathlib import Path

from ..engine import BY_KEY

START, END = "<|im_start|>", "<|im_end|>"
STOP = [END, "<|endoftext|>"]
VOWEL_ADJ = {"فتحة": "المفتوحة", "ضمة": "المضمومة", "كسرة": "المكسورة", "سكون": "الساكنة"}
# Qwen3's chat format with thinking switched off: the empty block tells the model to answer at once.
NO_THINK = "<think>\n\n</think>\n\n"


def prompt(meter: str, count: int, form: str | None = None, rawi_name: str | None = None,
           vowel_name: str | None = None, topic: str | None = None) -> str:
    """The request, as the model saw it in training. Lines that are unknown are left out."""
    lines = ["اكتب قصيدة عمودية مشكولة.",
             f"البحر: {BY_KEY[meter].ar}" + (f" ({form})" if form and form != "تام" else "")]
    if rawi_name:
        lines.append("القافية: " + rawi_name + (f" {VOWEL_ADJ[vowel_name]}" if vowel_name in VOWEL_ADJ else ""))
    lines.append(f"عدد الأبيات: {count}")
    if topic:
        lines.append(f"الموضوع: {topic}")
    return f"{START}user\n" + "\n".join(lines) + f"{END}\n{START}assistant\n{NO_THINK}"


def verse_line(verse: list[str]) -> str:
    return f"{verse[0].strip()} | {verse[1].strip()}"


def completion(verses: list[list[str]]) -> str:
    return "\n".join(verse_line(v) for v in verses) + END


def work_dir() -> Path:
    """training/ next to where the command runs, unless QAREED_TRAIN_DIR says otherwise."""
    p = Path(os.environ.get("QAREED_TRAIN_DIR", Path.cwd() / "training")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def latest_model() -> Path | None:
    """The newest exported model: QAREED_OWN_MODEL if set, else the newest .gguf in QAREED_OWN_DIR or training/models."""
    if os.environ.get("QAREED_OWN_MODEL"):
        p = Path(os.environ["QAREED_OWN_MODEL"]).expanduser()
        return p if p.exists() else None
    folder = (Path(os.environ["QAREED_OWN_DIR"]) if os.environ.get("QAREED_OWN_DIR")
              else Path(os.environ.get("QAREED_TRAIN_DIR", Path.cwd() / "training")).expanduser() / "models")
    files = [f for f in folder.glob("*.gguf") if not re.search(r"base", f.name)] if folder.exists() else []
    return max(files, key=lambda f: f.stat().st_mtime) if files else None
