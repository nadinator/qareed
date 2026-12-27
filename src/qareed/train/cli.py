"""`qareed train ...`: prepare the data, fine-tune, export, evaluate. `qareed train all` runs every step that isn't
done yet, so the same command can be run again after a stop."""
from __future__ import annotations

import functools
import json
import time
from pathlib import Path
from typing import Optional

import typer
from rich.panel import Panel
from rich.text import Text

from .. import ui
from .fmt import work_dir

console = ui.console
app = typer.Typer(add_completion=False, no_args_is_help=True, rich_markup_mode=None,
                  help="Train Qareed's own model: a small open model fine-tuned on poems that pass the checker.")


def friendly(f):
    """Errors that tell the user what to do are printed as a message, not a traceback."""
    @functools.wraps(f)
    def wrapper(*a, **k):
        try:
            return f(*a, **k)
        except typer.Exit:                      # a RuntimeError too, and its message was already printed
            raise
        except RuntimeError as e:
            console.print(Panel(Text(str(e)), title="stopped", border_style=ui.BAD, title_align="left"))
            raise typer.Exit(1)
    return wrapper


def say(msg: str) -> None:
    console.print(Text(f"{time.strftime('%H:%M:%S')}  {msg}", style=ui.DIM))


def need_training_libraries() -> None:
    from .hub import public_access
    if not getattr(need_training_libraries, "done", False):
        need_training_libraries.done = True
        public_access(say)
    try:
        import peft, torch, transformers  # noqa: F401
    except ImportError as e:
        console.print(Panel(Text(f"The training libraries are missing ({e.name}). Start training with .\\train.ps1 on "
                                 "Windows or ./train.sh elsewhere: they install them in a separate environment."),
                            border_style=ui.BAD))
        raise typer.Exit(1)


def data_dir() -> Path:
    return work_dir() / "data"


def run_dir(name: str) -> Path:
    return work_dir() / "runs" / name


@app.command("prepare")
@friendly
def cmd_prepare(source: str = typer.Option("auto", help="Hugging Face dataset or a local .parquet/.jsonl file; "
                                                       "auto: the Ashaar corpus or a copy of it"),
                min_density: Optional[float] = typer.Option(None, help="vowel marks per letter a poem needs (0.8 is fully "
                                                            "vocalized); default: as many as leave 12,000 pieces"),
                max_examples: int = typer.Option(40000), per_meter: int = typer.Option(4000),
                limit: Optional[int] = typer.Option(None, help="read only the first N poems (for a test)"),
                workers: Optional[int] = typer.Option(None)):
    """Download the Ashaar corpus and keep the verses that scan in their labelled meter."""
    need_training_libraries()
    from .data import prepare
    stats = prepare(source, data_dir(), min_density=min_density, max_examples=max_examples, per_meter=per_meter,
                    limit=limit, workers=workers, say=say)
    console.print(Panel(Text(f"{stats['poems']:,} poems read, {stats['poems_scanned']:,} scanned, "
                             f"{stats['verses_that_scan']:,} of {stats['verses_scanned']:,} verses scan.\n"
                             f"{stats['train_examples']:,} training pieces ({stats['train_verses']:,} verses), "
                             f"{stats['pieces'].get('test', 0):,} held out for testing. Saved in {data_dir()}"),
                        title="data", border_style=ui.ACCENT, title_align="left"))


@app.command("run")
@friendly
def cmd_run(name: str = typer.Option("main", help="run name: a folder under training/runs"),
            base: str = typer.Option("Qwen/Qwen3-1.7B", help="base model on Hugging Face"),
            epochs: float = typer.Option(1.0), hours: Optional[float] = typer.Option(None, help="stop and save after this long"),
            limit: Optional[int] = typer.Option(None, help="train on only this many pieces (for a quick test)"),
            batch_tokens: int = typer.Option(4096, help="lower it if the GPU runs out of memory"),
            lr: float = typer.Option(2e-4), rank: int = typer.Option(32)):
    """Fine-tune with LoRA. Stopping is safe: run the same command again to continue."""
    need_training_libraries()
    from .trainer import Settings, train
    if not (data_dir() / "train.jsonl").exists():
        console.print(Text("No training data yet: run `qareed train prepare` first.", style=ui.BAD))
        raise typer.Exit(1)
    r = run_dir(name)
    old = r / "settings.json"
    if old.exists() and json.loads(old.read_text(encoding="utf-8")).get("base") != base and not (r / "adapter").exists():
        console.print(Text(f"{r} was started with another base model; use another --name.", style=ui.BAD))
        raise typer.Exit(1)
    out = train(data_dir(), r, Settings(base=base, epochs=epochs, hours=hours, limit=limit, batch_tokens=batch_tokens,
                                         lr=lr, rank=rank), say=say)
    import gc
    import torch
    gc.collect()                                # the evaluation runs in this process too, and needs the GPU's memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    console.print(Panel(Text(json.dumps(out, indent=1)), title="training", border_style=ui.ACCENT, title_align="left"))


@app.command("export")
@friendly
def cmd_export(name: str = typer.Option("main"), small: bool = typer.Option(False, help="Q4_K_M instead of Q8_0"),
               base_too: bool = typer.Option(True, help="also convert the untrained base model, to compare")):
    """Merge the adapter and convert it to a GGUF file in training/models."""
    need_training_libraries()
    from .export import export, export_base
    settings = json.loads((run_dir(name) / "settings.json").read_text(encoding="utf-8"))
    path = export(run_dir(name), settings["base"], small, say=say)
    say(f"saved {path}")
    if base_too:
        say(f"saved {export_base(settings['base'], small, say=say)}")


@app.command("eval")
@friendly
def cmd_eval(model: Optional[Path] = typer.Option(None, help="GGUF to test (default: the newest in training/models)"),
             n: int = typer.Option(48, help="requests made from held-out poems"), k: int = typer.Option(8),
             compare: Optional[str] = typer.Option(None, help="also a Qareed provider, e.g. gemini"),
             compare_n: int = typer.Option(6)):
    """Score the base model, the trained model, and the trained model with the checker choosing verses."""
    from .evaluate import run
    from .fmt import latest_model
    model = model or latest_model()
    if not model:
        console.print(Text("No trained model in training/models yet: run `qareed train export`.", style=ui.BAD))
        raise typer.Exit(1)
    bases = sorted((work_dir() / "models").glob("base-*.gguf"), key=lambda f: f.stat().st_mtime)
    base = next((b for b in bases if b.stem.split("-", 1)[1].rsplit("-", 1)[0] in model.name), bases[-1] if bases else None)
    out = run(model, base, data_dir(), n=n, k=k, compare=compare, compare_n=compare_n, say=say)
    summary = json.loads((out / "results.json").read_text(encoding="utf-8"))["summary"]
    from rich.table import Table
    t = Table(border_style=ui.FAINT, header_style=ui.DIM)
    for c in ("", "on meter", "half-verses on meter", "broken units/verse", "meter + rhyme", "poems fully correct",
              "copied half-verses", "s/poem"):
        t.add_column(c, justify="right")
    for name, s in summary.items():
        t.add_row(name, f"{s['on_meter']:.0%}", f"{s['halves_on_meter']:.0%}", f"{s['broken_units_per_verse']:g}", f"{s['on_meter_and_rhyme']:.0%}", f"{s['poems_all_correct']}/{s['requests']}",
                  str(s["copied_hemistichs"]), f"{s['seconds_per_poem']:g}")
    console.print(t)
    say(f"report: {out / 'report.md'}")


@app.command("card")
@friendly
def cmd_card(name: str = typer.Option("main"), gpu: Optional[str] = typer.Option(None, help="GPU name to show")):
    """Write the numbers for the website's "Qareed's own model" section from the training folder."""
    from .card import write
    say(f"saved {write(work_dir(), name, gpu)}")


@app.command("pilot")
@friendly
def cmd_pilot(limit: int = typer.Option(3000), n: int = typer.Option(24), prepare_limit: Optional[int] = typer.Option(None)):
    """A quick test, about half an hour: Qwen3-0.6B on 3,000 poems, then the evaluation. It shows whether training
    helps before the long run."""
    if not (data_dir() / "train.jsonl").exists():
        cmd_prepare(source="auto", min_density=None, max_examples=40000, per_meter=4000, limit=prepare_limit, workers=None)
    base = "Qwen/Qwen3-0.6B"
    if not (run_dir("pilot") / "adapter").exists():
        cmd_run(name="pilot", base=base, epochs=1.0, hours=None, limit=limit, batch_tokens=4096, lr=3e-4, rank=32)
    from .export import short
    found = list((work_dir() / "models").glob(f"qareed-{short(base)}-pilot-*.gguf"))
    if not found:
        cmd_export(name="pilot", small=False, base_too=True)
        found = list((work_dir() / "models").glob(f"qareed-{short(base)}-pilot-*.gguf"))
    cmd_eval(model=found[0], n=n, k=8, compare=None, compare_n=6)


@app.command("all")
@friendly
def cmd_all(name: str = typer.Option("main"), base: str = typer.Option("Qwen/Qwen3-1.7B"),
            hours: Optional[float] = typer.Option(None), limit: Optional[int] = typer.Option(None),
            prepare_limit: Optional[int] = typer.Option(None), n: int = typer.Option(48)):
    """Every step that isn't done yet: prepare, run, export, eval."""
    if not (data_dir() / "train.jsonl").exists():
        cmd_prepare(source="auto", min_density=None, max_examples=40000, per_meter=4000, limit=prepare_limit, workers=None)
    if not (run_dir(name) / "adapter").exists():
        cmd_run(name=name, base=base, epochs=2.0, hours=hours, limit=limit, batch_tokens=4096, lr=2e-4, rank=32)
        if not (run_dir(name) / "adapter").exists():
            return                                      # stopped early on purpose; run again to continue
    from .export import short
    if not list((work_dir() / "models").glob(f"qareed-{short(base)}-{name}-*.gguf")):
        cmd_export(name=name, small=False, base_too=True)
    cmd_eval(model=None, n=n, k=8, compare=None, compare_n=6)
