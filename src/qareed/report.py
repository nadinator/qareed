"""Save each poem as JSON plus a self-contained HTML page (no network needed to open it)."""
from __future__ import annotations

import html
import json
import re
import time
from pathlib import Path

from . import config

CSS = """
:root{--bg:#faf7f2;--ink:#2b2622;--dim:#7d736a;--line:#e7dfd4;--ok:#3d8b57;--bad:#c2414b;--warn:#b7791f;--acc:#c4643f}
@media (prefers-color-scheme:dark){:root{--bg:#1d1b19;--ink:#ece6de;--dim:#a39889;--line:#3a3531;--ok:#7fb77e;--bad:#e5636a;--warn:#e0b25b;--acc:#d97757}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:40px 20px 80px}
.ar{font-family:"Amiri","Noto Naskh Arabic","Scheherazade New","Traditional Arabic","Geeza Pro",serif;direction:rtl}
h1{font-size:34px;margin:0 0 4px;text-align:center}.meta{text-align:center;color:var(--dim)}
.poem{margin:32px 0;border-top:1px solid var(--line)}
.verse{display:grid;grid-template-columns:1fr 1fr 34px;gap:8px 28px;padding:16px 0;border-bottom:1px solid var(--line);align-items:start}
.h{font-size:23px;text-align:center}.feet{font-size:13px;color:var(--dim);text-align:center;margin-top:4px}
.f{display:inline-block;margin:0 3px}.f.z{color:var(--warn)}.f.e{color:var(--bad);font-weight:700}
.st{font:700 18px system-ui;text-align:center}.st.ok{color:var(--ok)}.st.bad{color:var(--bad)}.st.warn{color:var(--warn)}
.tags{grid-column:1/3;font-size:13px;color:var(--dim);text-align:center}
.tags span{margin:0 8px}.err{color:var(--bad)}.warn{color:var(--warn)}
section{margin-top:28px}h2{font-size:15px;text-transform:uppercase;letter-spacing:.06em;color:var(--dim);margin:0 0 8px}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left}
pre{white-space:pre-wrap;background:rgba(127,127,127,.08);padding:12px;border-radius:8px;font-size:15px}
.arudi{font-size:13px;color:var(--dim)}footer{margin-top:40px;color:var(--dim);font-size:13px}
"""


def _feet(h: dict) -> str:
    out = []
    for f in h["feet"]:
        if f["errors"]:
            out.append(f'<span class="f e" title="got {html.escape(f["got"])}">✗ {html.escape(" / ".join(f["allowed"][:2]))}</span>')
        else:
            out.append(f'<span class="f{" z" if f["zihaf"] else ""}">{html.escape(f["name"])}</span>')
    return "".join(out)


def render_html(r: dict) -> str:
    s = r["scan"]
    esc = html.escape
    rows = []
    for i, v in enumerate(s["verses"]):
        fl = r["flags"][i] if i < len(r["flags"]) else {}
        st = ("ok", "✓") if v["verse_ok"] else ("bad", "✗") if not v["ok"] else ("warn", "~")
        cells = "".join(f'<div><div class="h ar">{esc(h["text"])}</div><div class="feet ar">{_feet(h)}</div>'
                        f'<div class="feet ar arudi">{esc(h["arudi"])}</div></div>' for h in v["hemis"])
        tags = [f'<span class="err ar">{esc(e)}</span>' for e in v["errors"]]
        if s["rhyme"] and s["rhyme"]["per"][i]:
            tags.append(f'<span class="warn ar">القافية: {esc("، ".join(s["rhyme"]["per"][i]))}</span>')
        if fl.get("blind") is False and v["ok"]:
            tags.append('<span class="warn">⚑ scans only with these exact vowels: check the vowelling by hand</span>')
        if fl.get("original", {}).get("flagged"):
            tags.append('<span class="err">≈ close to a verse in the training corpus</span>')
        rows.append(f'<div class="verse">{cells}<div class="st {st[0]}">{st[1]}</div>'
                    + (f'<div class="tags">{"".join(tags)}</div>' if tags else "") + "</div>")
    st = r["stats"]
    rh = s["rhyme"]
    meta = f'{esc(s["meter_ar"])}{"" if s["form"] == "تام" else " " + esc(s["form"])}'
    if rh:
        meta += f' · الروي {esc(rh["rawi_name"])} {esc(rh["vowel_name"])}'
    crit = ""
    if r.get("critic"):
        c = r["critic"]
        crit = ("<section><h2>Critic (the model's own opinion, not a measurement)</h2><table>"
                + "".join(f"<tr><td>{esc(k)}</td><td>{v}/5</td></tr>" for k, v in c["scores"].items())
                + f'</table><p class="ar">{esc(c["comment"])}</p>'
                + "".join(f'<p class="ar">• {esc(e)}</p>' for e in c["errors"]) + "</section>")
    reps = ""
    if r["repairs"]:
        reps = "<section><h2>Repairs</h2><table><tr><th>verse</th><th>round</th><th>broken units before → after</th><th></th></tr>" + "".join(
            f'<tr><td>{x["verse"] + 1}</td><td>{x["round"]}</td><td>{x["before"][0]} → {x.get("after", x["before"])[0]}</td>'
            f'<td>{"accepted" if x["accepted"] else "kept the original: no candidate scanned better"}</td></tr>'
            for x in r["repairs"]) + "</table></section>"
    times = " · ".join(f"{k} {v:.1f}s" for k, v in r["timings"].items())
    return f"""<!DOCTYPE html><html lang="ar"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(r["title"])}</title><style>{CSS}</style></head><body><main>
<h1 class="ar">{esc(r["title"])}</h1><div class="meta ar">{meta}</div><div class="meta">{esc(r["provider"])}</div>
<div class="poem">{"".join(rows)}</div>
<section><h2>Checks</h2><table>
<tr><td>Verses that scan and rhyme</td><td>{st["verse_ok"]} / {st["verses"]}</td></tr>
<tr><td>Hemistichs on the meter</td><td>{round(100 * st["meter_accuracy"])}% of verses</td></tr>
<tr><td>Rhyme consistency</td><td>{round(100 * st["rhyme_consistency"])}%</td></tr>
<tr><td>Repairs accepted</td><td>{st["repairs_accepted"]} / {st["repairs_tried"]}</td></tr>
<tr><td>Flagged by the blind re-vocalization test</td><td>{st["blind_review"]}</td></tr>
<tr><td>Close to a corpus verse</td><td>{st["corpus_overlap"]}</td></tr></table></section>
{crit}{reps}
<section><h2>Request</h2><pre class="ar">{esc(r["request"])}</pre></section>
<section><h2>First draft, as the model wrote it</h2><pre class="ar">{esc(r["draft"])}</pre></section>
<footer>Qareed · {times}<br>Green feet are regular, amber ones use a licensed variation (zihaf), red ones are broken.
The second line under each hemistich is its arudi writing: the text as it sounds, which is what the meter is checked on.</footer>
</main></body></html>"""


def save(r: dict, folder: Path | None = None) -> tuple[Path, Path]:
    folder = folder or config.results_dir()
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{r.get('meter') or 'poem'}"
    jp, hp = base.with_suffix(".json"), base.with_suffix(".html")
    jp.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    hp.write_text(render_html(r), encoding="utf-8")
    return jp, hp
