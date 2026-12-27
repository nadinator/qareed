"""Training Qareed's own model: the data step, the prompt format, and the app running the model. No GPU needed;
the model itself is replaced by canned answers."""
import json

import pytest

from qareed.engine import parse_request, scan_poem, strip_marks
from qareed.pipeline.compose import Options, compose
from qareed.train import data, fmt
from qareed.train.evaluate import as_request, best_of, requests, score

SAMPLE = json.loads(open("src/qareed/data/sample_poem.json", encoding="utf-8").read())["verses"]
POEM = [["سَلَامٌ عَلَى أَرْضٍ نَشَأْتُ بِظِلِّهَا", "وَفِيهَا تَعَلَّمْتُ الْهَوَى فِي الْخَمَائِلِ"],
        ["إِذَا غِبْتُ عَنْهَا ظَلَّ قَلْبِي مُعَلَّقًا", "بِهَا مِثْلَ طَيْرٍ حَنَّ نَحْوَ الْمَنَازِلِ"],
        ["نَمَتْ فِي رُبَاهَا ذِكْرَيَاتِي كَأَنَّهَا", "زُهُورٌ سَقَاهَا الْوَبْلُ بَيْنَ الْجَدَاوِلِ"],
        ["فَيَا وَطَنِي مَهْمَا تَبَاعَدَتِ الْخُطَى", "فَحُبُّكَ بَاقٍ فِي الْحَشَا غَيْرُ زَائِلِ"]]
BROKEN = ["بِحُبِّكَ يَا أَرْضَ الْكَرَامَةِ أَهْتَدِي", "وَفِي ظِلِّكَ الْوَارِفِ الْأَمَانِي تَسْطَعُ"]


def row(verses, meter="بحر الطويل", theme="قصيدة وطنيه", url="u", title="في حب الوطن"):
    return {"poem title": title, "poem meter": meter, "poem verses": [h for v in verses for h in v], "poem theme": theme,
            "poem url": url, "poet name": "p", "poem language type": "فصحى"}


@pytest.mark.parametrize("label,key", [("بحر الطويل", "taweel"), ("مجزوء الكامل", "kamel"), ("مخلع البسيط", "baseet"),
                                       ("المتدارك (الخبب)", "mutadarak"), ("خبب", "mutadarak"), ("المتقارب", "mutakareb"),
                                       ("نثرية", None), (None, None), ("عمودية", None)])
def test_meter_labels(label, key):
    assert data.meter_key(label) == key


def test_topics_and_titles():
    assert data.topic_of("قصيدة وطنيه") == "حب الوطن" and data.topic_of("قصيدة عامه") is None and data.topic_of(None) is None
    assert data.title_topic("في حب الوطن", POEM[0][0]) == "في حب الوطن"
    assert data.title_topic("سلام على أرض", POEM[0][0]) is None          # just the first words of the poem


def test_only_runs_of_scanning_verses_are_kept():
    item = {"verses": [POEM[0], POEM[1], BROKEN, POEM[2], POEM[3], SAMPLE[0], SAMPLE[1]], "ok": [1, 1, 0, 1, 1, 1, 1]}
    assert data.pieces({**item, "ok": [bool(x) for x in item["ok"]]}, 2, 8) == [[POEM[0], POEM[1]], [POEM[2], POEM[3], SAMPLE[0], SAMPLE[1]]]
    long = {"verses": [POEM[0]] * 11, "ok": [True] * 11}
    assert [len(p) for p in data.pieces(long, 2, 8)] == [6, 5]


def test_prepare_keeps_vocalized_verses_that_scan(tmp_path):
    rows = [row(POEM[:2] + [BROKEN] + POEM[2:], url="a"), row(SAMPLE, url="b", title="عهد الهوى"),
            row([[strip_marks(a), strip_marks(b)] for a, b in POEM], url="bare"),
            row(POEM, meter="نثرية", url="c"), row(POEM[:1], url="short")]
    src = tmp_path / "c.jsonl"
    src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    st = data.prepare(str(src), tmp_path / "d", min_density=0.6, workers=1, say=lambda m: None)
    assert st["filtered_out"] == {"too few vowel marks": 1, "no known meter": 1, "too short or an odd number of hemistichs": 1}
    pieces = [e for name in ("train", "val", "test") for e in data.read(tmp_path / "d" / f"{name}.jsonl")]
    verses = [v for e in pieces for v in e["verses"]]
    assert BROKEN not in verses and POEM[0] in verses and SAMPLE[0] in verses
    assert all(scan_poem(e["verses"], meter="taweel").meter_accuracy == 1 for e in pieces)
    assert {e["rawi_name"] for e in pieces} >= {"اللام"} and all(e["topic"] == "حب الوطن" for e in pieces)
    seen = set((tmp_path / "d" / "seen.txt").read_text().split())
    assert all(data.digest(h) in seen for e in data.read(tmp_path / "d" / "train.jsonl") for v in e["verses"] for h in v)


def test_prompt_format():
    p = fmt.prompt("kamel", 4, "مجزوء", "الراء", "ضمة", "الرثاء")
    assert p.startswith("<|im_start|>user\n") and p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "البحر: الكامل (مجزوء)" in p and "القافية: الراء المضمومة" in p and "عدد الأبيات: 4" in p and "الموضوع: الرثاء" in p
    bare = fmt.prompt("taweel", 2)
    assert "القافية" not in bare and "الموضوع" not in bare
    assert fmt.completion(POEM[:2]).count(" | ") == 2 and fmt.completion(POEM[:2]).endswith("<|im_end|>")


class Canned:
    """Stands in for OwnModel: same methods. Whole poems come from `poem`; half-verses from `halves`, in order."""
    from qareed.providers.own import OwnModel as _O
    name, local, thinking, instructions, k, on_token = "own", True, None, False, 4, None
    request_prompt = _O.request_prompt
    write_poem = _O.write_poem
    resample_verse = _O.resample_verse

    def __init__(self, poem, halves):
        self.poem, self.halves, self.prompts = poem, list(halves), []

    def complete(self, text, n_predict, temperature, stop):
        self.prompts.append(text)
        if "|" in stop:
            return self.halves.pop(0) if self.halves else "كلام بلا وزن"
        return self.poem

    def describe(self):
        return "canned"

    def generate(self, *a, **k):
        raise AssertionError("the own model is never sent an instruction")


def halves_for(verse, k=4):
    """What the model answers for one verse: k first halves (one good), then k/2 second halves for each of the two
    best openings (one good after the good opening)."""
    return (["كلام بلا وزن", verse[0], "ليس شعرا هنا", "كلام بلا وزن"][:k]
            + [BROKEN[1], verse[1]] + ["كلام بلا وزن", "ليس شعرا هنا"])


def test_the_app_repairs_by_writing_the_verse_again_half_by_half():
    draft = "\n".join(f"{a} | {b}" for a, b in [POEM[0], BROKEN, POEM[2], POEM[3]]) + fmt.END
    p = Canned(draft, halves_for(POEM[1]))
    r = compose("اكتب قصيدة عن حب الوطن على البحر الطويل", p, Options(count=4, rounds=1))
    assert r.verses[1] == POEM[1] and r.stats["verse_ok"] == 4
    assert r.critic is None and all(f["blind"] is None for f in r.flags)         # it can't do those
    redo = p.prompts[1:]
    assert len(redo) == 8 and all(f"{POEM[0][0]} | {POEM[0][1]}\n" in t for t in redo)     # verse 2 after verse 1
    assert sum(t.endswith(f"{POEM[1][0]} | ") for t in redo) == 2          # second halves after the opening that scans
    assert "البحر: الطويل" in p.prompts[0] and "الموضوع: حب الوطن" in p.prompts[0]


def test_a_request_without_a_meter_gets_al_tawil():
    p = Canned("\n".join(f"{a} | {b}" for a, b in POEM) + fmt.END, [])
    r = compose("اكتب قصيدة عن الوطن", p, Options(count=4, rounds=0))
    assert r.meter == "taweel" and r.stats["verse_ok"] == 4


def test_half_verses_are_checked_on_their_own():
    from qareed.engine import hemistich_cost
    assert hemistich_cost(POEM[0][0], "taweel", 0) == 0 and hemistich_cost(POEM[0][1], "taweel", 1) == 0
    assert hemistich_cost(BROKEN[1], "taweel", 1) > 0 and hemistich_cost("", "taweel", 0) == float("inf")


def test_evaluation_picks_the_best_half_verses():
    p = Canned("", [h for v in POEM for h in halves_for(v)])
    req = {"meter": "taweel", "form": "تام", "rawi": None, "rawi_name": None, "topic": "حب الوطن", "count": 4}
    verses, tried = best_of(p, req, 4)
    assert verses == POEM and tried == 16                  # 4 verses, 2 openings x 2 second halves each
    s = score(verses, req, {data.digest(POEM[0][0])})
    assert s["verse_ok"] == 4 and s["halves_ok"] == 8 and s["broken_units"] == 0 and s["copied"] == 1
    s = score([POEM[0], BROKEN], req, set())
    assert s["halves_ok"] == 3 and s["broken_units"] > 0 and s["marks"][1] == "✗"


def test_evaluation_requests_cover_meters_and_the_benchmark(tmp_path):
    rows = [{"meter": m, "form": "تام", "rawi": "ل", "rawi_name": "اللام", "topic": "t", "title": None, "verses": POEM}
            for m in ["taweel"] * 5 + ["kamel"] * 5]
    (tmp_path / "test.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    reqs = requests(tmp_path, 4)
    assert [r["meter"] for r in reqs[:4]] == ["taweel", "kamel", "taweel", "kamel"] and len(reqs) == 10
    assert as_request(reqs[-1]).meter == parse_request(reqs[-1]["text"]).meter == "ramal"


def ashaar_files(tmp_path):
    """The two layouts of the corpus on Hugging Face, as local parquet files."""
    from datasets import ClassLabel, Dataset, Features, Sequence, Value
    desc = [[{"attrs": {"class": "x", "style": None}, "children": [{"text": "شعر"}]}]]
    original = Dataset.from_list([{**row(POEM, url="a"), "poem description": desc[0]},
                                  {**row(SAMPLE, url="b", meter="الطويل"), "poem description": desc[0]}])
    original.to_parquet(tmp_path / "original.parquet")
    names = ["السريع", "الكامل", "الطويل", "النثر"]
    feats = Features({"poem_title": Value("string"), "poem_meter": ClassLabel(names=names),
                      "poem_verses": Sequence(Value("string")), "poem_theme": Value("string"), "poem_url": Value("string"),
                      "poet_name": Value("string"), "poem_language_type": Value("string"), "text": Value("string")})
    authors = Dataset.from_dict({"poem_title": ["t", "u"], "poem_meter": [2, 3],
                                 "poem_verses": [[h for v in POEM for h in v], [h for v in POEM for h in v]],
                                 "poem_theme": ["قصيدة وطنيه", None], "poem_url": ["a", "c"], "poet_name": ["p", "q"],
                                 "poem_language_type": [None, None], "text": ["<|bayt|> ...", "..."]}, features=feats)
    authors.to_parquet(tmp_path / "authors.parquet")
    return tmp_path / "original.parquet", tmp_path / "authors.parquet"


@pytest.mark.parametrize("layout", [0, 1], ids=["original columns", "authors' version, meter as a number"])
def test_both_layouts_of_the_corpus(tmp_path, layout):
    src = ashaar_files(tmp_path)[layout]
    st = data.prepare(str(src), tmp_path / "d", min_density=0.6, workers=1, say=lambda m: None)
    assert st["source"] == str(src) and st["verses_that_scan"] == (len(POEM) + len(SAMPLE) if layout == 0 else len(POEM))
    assert st.get("filtered_out", {}).get("no known meter", 0) == layout          # النثر is prose, not a meter


def test_unavailable_copies_are_skipped(tmp_path, monkeypatch):
    original, _ = ashaar_files(tmp_path)
    monkeypatch.setattr(data, "SOURCES", ("gone/ashaar", "also-gone/ashaar", str(original)))
    real, said = data.open_source, []

    def fake(name):
        if name.endswith("gone/ashaar"):
            raise FileNotFoundError(f"Dataset '{name}' doesn't exist on the Hub or cannot be accessed.")
        return real(name)
    monkeypatch.setattr(data, "open_source", fake)
    st = data.prepare("auto", tmp_path / "d", min_density=0.6, workers=1, say=said.append)
    assert st["source"] == str(original) and any("gone/ashaar can't be opened" in s for s in said)
    monkeypatch.setattr(data, "SOURCES", ("gone/ashaar", "also-gone/ashaar"))
    with pytest.raises(RuntimeError, match="(?s)gone/ashaar: Dataset.*also-gone/ashaar.*--source"):
        data.prepare("auto", tmp_path / "e", workers=1, say=lambda m: None)
    with pytest.raises(RuntimeError, match="(?s)without a login.*train-00001-of-00002.parquet"):
        data.prepare("auto", tmp_path / "e", workers=1, say=lambda m: None)


def test_a_folder_of_parquet_files(tmp_path):
    import shutil
    original, _ = ashaar_files(tmp_path)
    (tmp_path / "two").mkdir()
    for n in "ab":
        shutil.copy(original, tmp_path / "two" / f"{n}.parquet")
    assert data.prepare(str(tmp_path / "two"), tmp_path / "d", workers=1, say=lambda m: None)["poems"] == 4


@pytest.mark.parametrize("use_login", [False, True])
def test_a_saved_login_is_not_sent(tmp_path, use_login):
    """An expired login makes the Hub reject requests for public datasets, so training sends none, and stops once."""
    import http.server, os, subprocess, sys, threading
    sent = []

    class Hub(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            sent.append(self.headers.get("authorization"))
            self.send_response(401 if sent[-1] else 404)
            self.send_header("content-length", "0")
            self.end_headers()
        do_HEAD = do_GET

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    env = {**os.environ, "HF_TOKEN": "hf_EXPIREDSECRET", "QAREED_HF_ENDPOINT": url, "HF_ENDPOINT": url, "PYTHONPATH": "src",
           "HF_HOME": str(tmp_path / "hf"), "QAREED_TRAIN_DIR": str(tmp_path / "t"), "NO_PROXY": "127.0.0.1", "PYTHONUTF8": "1"}
    if use_login:
        env["QAREED_USE_HF_LOGIN"] = "1"
    out = subprocess.run([sys.executable, "-m", "qareed", "train", "prepare"], env=env, capture_output=True, text=True, encoding="utf-8")
    srv.shutdown()
    assert out.returncode == 1 and sent and any(sent) == use_login
    text = out.stdout + out.stderr
    assert text.count("stopped") == 1 and "EXPIREDSECRET" not in text and "Traceback" not in text


def test_optional_gpu_kernels_are_off():
    import os, subprocess, sys
    code = ("from qareed.train.hub import public_access; public_access()\n"
            "from transformers.integrations import hub_kernels as h\n"
            "assert not getattr(h, '_kernels_enabled', lambda: False)()\n")
    env = {k: v for k, v in os.environ.items() if k != "USE_HUB_KERNELS"}
    subprocess.run([sys.executable, "-c", code], env={**env, "PYTHONPATH": "src"}, check=True)


def test_the_server_menu(monkeypatch, tmp_path):
    from qareed import providers
    f = tmp_path / "qareed-qwen3-1.7b-main-q8_0.gguf"
    f.write_bytes(b"GGUF")
    monkeypatch.setenv("QAREED_OWN_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTEST12345")
    monkeypatch.setenv("QAREED_MENU", "gemini,own,fanar,claude")
    names = [a["name"] for a in providers.available()]
    assert names[:3] == ["gemini", "own", "fanar"] and names[3].startswith("claude")
    assert not next(a for a in providers.available() if a["name"] == "claude")["ready"]      # no real Anthropic key
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-...")                                   # a placeholder
    assert not next(a for a in providers.available() if a["name"] == "claude")["ready"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-" + "x" * 40)
    assert next(a for a in providers.available() if a["name"] == "claude")["ready"]
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert not any(n.startswith("qwen") or n == "local" for n in names)
    own = next(a for a in providers.available() if a["name"] == "own")
    assert own["label"] == "Qareed's own model (Qwen3-1.7B fine-tuned)" and own["api"] == "own"
    monkeypatch.delenv("QAREED_MENU")
    assert any(a["name"].startswith("qwen") for a in providers.available())


def test_the_model_card_has_what_the_page_shows(tmp_path):
    import json as j
    from qareed.train.card import build
    shown = j.loads(open("src/qareed/server/static/model_card.json", encoding="utf-8").read())
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "stats.json").write_text(j.dumps({"poems": 9, "min_density": 0.6, "poems_scanned": 3, "verses_scanned": 9,
        "verses_that_scan": 6, "train_examples": 2, "train_verses": 5, "pieces": {"test": 1}, "per_meter": {}}))
    r = tmp_path / "runs" / "main"
    r.mkdir(parents=True)
    (r / "summary.json").write_text(j.dumps({"base": "Qwen/Qwen3-1.7B", "updates": 3, "hours": 0.1, "verse_tokens": 99}))
    (r / "settings.json").write_text(j.dumps({"rank": 32, "alpha": 64, "epochs": 2.0}))
    (r / "metrics.jsonl").write_text('{"update": 1, "loss": 2}\n{"update": 2, "val_loss": 1.9, "minutes": 20}\n{"update": 3, "val_loss": 1.5, "minutes": 40}\n')
    (tmp_path / "eval" / "x").mkdir(parents=True)
    row = {"source": "test poem"}
    (tmp_path / "eval" / "x" / "results.json").write_text(j.dumps({"k": 8, "summary": {"base": shown["eval"]["rows"][0]},
                                                                   "rows": {"base": [row, {"source": "benchmark"}]}}))
    c = build(tmp_path)
    assert c["val_loss"] == [1.9, 1.5] and c["eval"]["held_out"] == 1 and c["eval"]["benchmark"] == 1
    assert set(shown) - {"gpu"} <= set(c) and set(shown["data"]) <= set(c["data"])
    assert set(shown["eval"]["rows"][0]) <= set(c["eval"]["rows"][0])
