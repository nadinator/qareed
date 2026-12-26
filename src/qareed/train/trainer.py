"""LoRA fine-tuning on one NVIDIA GPU (8 GB is enough for Qwen3-1.7B).

A plain PyTorch loop instead of a training framework, so there is little that can break between library
versions. Only the verses count towards the loss, not the request. The loss is computed a slice at a time,
because the full table of next-token scores for a batch (152,000 per token) would not fit in 8 GB.

Progress is saved every `save_minutes`, and running the same command again continues from there.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from . import fmt
from .data import read

BASE = "Qwen/Qwen3-1.7B"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PROBES = [("taweel", "حب الوطن"), ("kamel", "الرثاء"), ("baseet", "الحكمة"), ("wafer", "الأم")]


@dataclass
class Settings:
    base: str = BASE
    epochs: float = 1.0
    lr: float = 2e-4
    rank: int = 32
    alpha: int = 64
    batch_tokens: int = 4096        # tokens in one step on the GPU, padding included
    accum: int = 4                  # steps per weight update
    max_len: int = 1024
    hours: float | None = None      # stop and save after this long; run again to continue
    save_minutes: float = 20
    rawi_drop: float = 0.2          # share of examples that don't name the rhyme, so the model can pick one
    seed: int = 0
    limit: int | None = None        # use only this many training examples (for a quick test)
    extra: dict = field(default_factory=dict)


def example(e: dict, rng: random.Random, rawi_drop: float) -> tuple[str, str]:
    topic = e.get("title") if e.get("title") and rng.random() < 0.5 else e.get("topic")
    keep_rawi = e.get("rawi_name") and rng.random() >= rawi_drop
    p = fmt.prompt(e["meter"], len(e["verses"]), e.get("form"), e["rawi_name"] if keep_rawi else None,
                   e.get("vowel_name") if keep_rawi else None, topic)
    return p, fmt.completion(e["verses"])


def encode(tok, rows: list[dict], s: Settings, seed: int) -> list[tuple[list[int], list[int]]]:
    rng = random.Random(seed)
    out = []
    for e in rows:
        p, c = example(e, rng, s.rawi_drop)
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ci = tok(c, add_special_tokens=False)["input_ids"]
        if len(pi) + len(ci) <= s.max_len:
            out.append((pi + ci, [-100] * len(pi) + ci))
    return out


def batches(data: list, budget: int, seed: int) -> list[list[int]]:
    """Batches of similar length, so little of each batch is padding. Their order is shuffled."""
    rng = random.Random(seed)
    order = list(range(len(data)))
    rng.shuffle(order)
    out = []
    for g in range(0, len(order), 512):
        group = sorted(order[g:g + 512], key=lambda i: len(data[i][0]))
        cur, longest = [], 0
        for i in group:
            n = len(data[i][0])
            if cur and max(longest, n) * (len(cur) + 1) > budget:
                out.append(cur)
                cur, longest = [], 0
            cur.append(i)
            longest = max(longest, n)
        if cur:
            out.append(cur)
    rng.shuffle(out)
    return out


def collate(data: list, idx: list[int], pad: int, torch, device):
    n = max(len(data[i][0]) for i in idx)
    ids = torch.full((len(idx), n), pad, dtype=torch.long)
    lab = torch.full((len(idx), n), -100, dtype=torch.long)
    att = torch.zeros((len(idx), n), dtype=torch.long)
    for r, i in enumerate(idx):
        a, b = data[i]
        ids[r, :len(a)] = torch.tensor(a)
        lab[r, :len(b)] = torch.tensor(b)
        att[r, :len(a)] = 1
    return ids.to(device), att.to(device), lab.to(device)


def parts(model):
    """The decoder and the output layer of a causal LM, inside the LoRA wrapper."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    decoder = getattr(inner, "model", None) or inner.get_decoder()
    return decoder, inner.get_output_embeddings()


def loss_of(model, ids, att, lab, torch, chunk: int = 1024):
    """Mean cross-entropy over the verse tokens, computed a slice at a time."""
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    decoder, head = parts(model)
    h = decoder(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    mask = y != -100
    hs, ys = h[mask], y[mask]
    total = h.new_zeros((), dtype=torch.float32)
    piece = lambda a, b: F.cross_entropy(head(a).float(), b, reduction="sum")
    for i in range(0, hs.shape[0], chunk):
        total = total + checkpoint(piece, hs[i:i + chunk], ys[i:i + chunk], use_reentrant=False)
    return total / max(1, ys.numel()), ys.numel()


def lr_at(step: int, total: int, peak: float) -> float:
    warm = max(1, min(30, total // 20))
    if step < warm:
        return peak * (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def probe(model, tok, torch, device, autocast) -> tuple[int, int, list[str]]:
    """Write one short poem per probe request and count the verses that scan. Shows whether training helps."""
    from ..engine import scan_poem
    from ..pipeline.compose import parse_verse
    ok = total = halves = 0
    shown = []
    model.eval()
    for meter, topic in PROBES:
        ids = tok(fmt.prompt(meter, 2, topic=topic), add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        with torch.no_grad(), autocast():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=160, do_sample=True,
                                 temperature=0.8, top_p=0.95, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False).split(fmt.END)[0]
        verses = [v for v in (parse_verse(l) for l in text.splitlines()) if v][:2]
        total += 2
        if verses:
            s = scan_poem(verses, meter=meter)
            ok += sum(v.ok for v in s.verses)
            halves += sum(h.ok for v in s.verses for h in v.hemis)
            shown.append(text.splitlines()[0][:120])
    model.train()
    return ok, total, shown + [f"{halves} of {2 * total} half-verses scan"]


def train(data_dir: Path, run_dir: Path, s: Settings, say: Callable[[str], None] = print) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "checkpoint"
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    if not cuda:
        say("No NVIDIA GPU found: training on the processor, which is only good for testing the setup.")
    bf16 = cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float32
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if bf16 else (lambda: torch.autocast("cpu", enabled=False))
    torch.manual_seed(s.seed)

    say(f"loading {s.base} (downloaded from Hugging Face the first time)")
    tok = AutoTokenizer.from_pretrained(s.base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        base = AutoModelForCausalLM.from_pretrained(s.base, dtype=dtype, attn_implementation="sdpa")
    except TypeError:                                     # transformers before 4.56 calls it torch_dtype
        base = AutoModelForCausalLM.from_pretrained(s.base, torch_dtype=dtype, attn_implementation="sdpa")
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    resume = (ckpt / "state.pt").exists()
    if resume:
        model = PeftModel.from_pretrained(base, str(ckpt), is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=s.rank, lora_alpha=s.alpha, lora_dropout=0.05, bias="none",
                                                target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.to(device)
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if cuda:
        say(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
    say(f"training {trainable / 1e6:.1f} M of {sum(p.numel() for p in model.parameters()) / 1e9:.2f} B parameters"
        f" on {torch.cuda.get_device_name(0) if cuda else 'the processor'}")

    rows = read(data_dir / "train.jsonl")[:s.limit] if s.limit else read(data_dir / "train.jsonl")
    data = encode(tok, rows, s, s.seed)
    val = encode(tok, read(data_dir / "val.jsonl")[:300], s, s.seed + 1)
    epochs = max(1, math.ceil(s.epochs))
    plan = [b for ep in range(epochs) for b in batches(data, s.batch_tokens, s.seed + ep)]
    plan = plan[:max(1, round(len(plan) * s.epochs / epochs))]
    updates = math.ceil(len(plan) / s.accum)
    tokens_total = sum(sum(1 for t in data[i][1] if t != -100) for b in plan for i in b)
    say(f"{len(data):,} poems, {tokens_total / 1e6:.1f} M verse tokens, {updates:,} updates")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=s.lr, weight_decay=0.0, betas=(0.9, 0.999))
    step, done_tokens, spent = 0, 0, 0.0
    if resume:
        state = torch.load(ckpt / "state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(state["opt"])
        step, done_tokens, spent = state["step"], state["tokens"], state["seconds"]
        if state.get("plan_len", len(plan)) != len(plan):         # batch size changed: keep the share already done
            step = int(state["step"] / state["plan_len"] * len(plan)) // s.accum * s.accum
        say(f"continuing from update {step // s.accum:,} of {updates:,}")
    metrics = open(run_dir / "metrics.jsonl", "a", encoding="utf-8")
    (run_dir / "settings.json").write_text(json.dumps(asdict(s), ensure_ascii=False, indent=1), encoding="utf-8")

    def evaluate() -> float:
        model.eval()
        tot = n = 0.0
        with torch.no_grad(), autocast():
            for b in batches(val, s.batch_tokens, 0):
                l, k = loss_of(model, *collate(val, b, tok.pad_token_id, torch, device), torch)
                tot += l.item() * k
                n += k
        model.train()
        return tot / max(1, n)

    def save(final: bool = False) -> None:
        model.save_pretrained(str(ckpt))
        torch.save({"opt": opt.state_dict(), "step": step, "tokens": done_tokens, "seconds": spent,
                    "plan_len": len(plan)}, ckpt / "state.pt")
        vl = evaluate()
        ok, total, shown = probe(model, tok, torch, device, autocast)
        rec = {"update": step // s.accum, "of": updates, "val_loss": round(vl, 4), "probe_scan": f"{ok}/{total}",
               "minutes": round(spent / 60, 1)}
        metrics.write(json.dumps({**rec, "probe": shown}, ensure_ascii=False) + "\n")
        metrics.flush()
        say(f"saved: validation loss {vl:.3f}, {ok} of {total} probe verses scan ({shown[-1]})" + (" (finished)" if final else ""))

    t_start, last_save, window, window_tokens = time.time(), time.time(), [], 0
    t_window = time.time()
    while step < len(plan):
        lr = lr_at(step // s.accum, updates, s.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        ids, att, lab = collate(data, plan[step], tok.pad_token_id, torch, device)
        try:
            with autocast():
                loss, k = loss_of(model, ids, att, lab, torch)
            (loss / s.accum).backward()
        except torch.cuda.OutOfMemoryError:
            raise RuntimeError(f"The GPU ran out of memory with batches of {s.batch_tokens} tokens. Close other programs "
                               f"that use the GPU, or run again with --batch-tokens {s.batch_tokens // 2}: it continues "
                               "from the last save.") from None
        window.append(loss.item())
        window_tokens += int(att.sum())
        done_tokens += k
        step += 1
        if step % s.accum == 0 or step == len(plan):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            u = step // s.accum
            if u % 10 == 0 or step == len(plan):
                now = time.time()
                rate = window_tokens / max(1e-6, now - t_window)
                left = (len(plan) - step) / max(1, step) * (spent + now - t_start)
                say(f"update {u:,}/{updates:,}  loss {sum(window) / len(window):.3f}  {rate:,.0f} tokens/s  "
                    f"about {left / 3600:.1f} h left" if step > 20 else f"update {u:,}/{updates:,}  loss {sum(window) / len(window):.3f}")
                metrics.write(json.dumps({"update": u, "loss": round(sum(window) / len(window), 4), "lr": lr,
                                          "tokens_per_s": round(rate)}) + "\n")
                window, window_tokens, t_window = [], 0, now
        elapsed = spent + time.time() - t_start
        if time.time() - last_save > s.save_minutes * 60 and step % s.accum == 0:
            spent, t_start = elapsed, time.time()
            save()
            last_save = time.time()
        if s.hours and elapsed > s.hours * 3600 and step % s.accum == 0:
            spent, t_start = elapsed, time.time()
            save()
            say(f"stopped after {s.hours:g} h as asked; run the same command again to continue")
            return {"finished": False, "update": step // s.accum, "of": updates}
    spent += time.time() - t_start
    save(final=True)
    model.save_pretrained(str(run_dir / "adapter"))
    tok.save_pretrained(str(run_dir / "adapter"))
    summary = {"finished": True, "base": s.base, "updates": updates, "hours": round(spent / 3600, 2),
               "examples": len(data), "verse_tokens": tokens_total}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
