"""The numbers behind the website's "Qareed's own model" section, read from the training folder.

    qareed train card     writes src/qareed/server/static/model_card.json
"""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path


def build(work: Path, run: str = "main") -> dict:
    stats = json.loads((work / "data" / "stats.json").read_text(encoding="utf-8"))
    r = work / "runs" / run
    summary = json.loads((r / "summary.json").read_text(encoding="utf-8"))
    settings = json.loads((r / "settings.json").read_text(encoding="utf-8"))
    saves = [json.loads(l) for l in (r / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if '"val_loss"' in l]
    evals = sorted((work / "eval").glob("*/results.json"))
    ev = json.loads(evals[-1].read_text(encoding="utf-8")) if evals else {"summary": {}, "k": 8}
    rows = next(iter(ev.get("rows", {}).values()), [])
    return {
        "base": summary["base"], "rank": settings["rank"], "alpha": settings["alpha"], "epochs": settings["epochs"],
        "updates": summary["updates"], "hours": summary["hours"], "verse_tokens": summary["verse_tokens"],
        "val_loss": [saves[0]["val_loss"], saves[-1]["val_loss"]] if saves else None,
        "first_save_minutes": saves[0]["minutes"] if saves else None,
        "data": {"poems": stats["poems"], "threshold": stats["min_density"], "poems_scanned": stats["poems_scanned"],
                 "verses_scanned": stats["verses_scanned"], "verses_that_scan": stats["verses_that_scan"],
                 "train_pieces": stats["train_examples"], "train_verses": stats["train_verses"],
                 "test_pieces": stats["pieces"].get("test", 0), "per_meter": stats["per_meter"]},
        "eval": {"k": ev.get("k", 8), "requests": len(rows), "held_out": sum(x["source"] == "test poem" for x in rows),
                 "benchmark": sum(x["source"] == "benchmark" for x in rows),
                 "rows": [{"name": n, **s} for n, s in ev["summary"].items()]},
    }


def write(work: Path, run: str = "main", gpu: str | None = None) -> Path:
    card = build(work, run)
    if gpu:
        card["gpu"] = gpu
    out = Path(str(resources.files("qareed.server").joinpath("static"))) / "model_card.json"
    out.write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
    return out
