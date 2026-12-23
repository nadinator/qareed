"""The 36 gold cases: al-Hilli's 16 mnemonic lines and 20 classical verses."""
from __future__ import annotations

import json
from importlib import resources

from ..engine import scan_poem


def load_gold() -> dict:
    return json.loads(resources.files("qareed.data").joinpath("gold.json").read_text(encoding="utf-8"))


def run_gold() -> list[dict]:
    g = load_gold()
    cases = [(c["meter"], [c["hemistich"], c["hemistich"]], "mnemonic") for c in g["mnemonics"]]
    cases += [(c["meter"], c["verse"], "verse") for c in g["verses"]]
    out = []
    for want, verse, kind in cases:
        r = scan_poem([verse])
        out.append({"kind": kind, "want": want, "got": r.meter.key, "ok": r.meter.key == want and r.verses[0].ok,
                    "verse": verse if isinstance(verse, str) else verse[0], "margin": r.margin})
    return out
