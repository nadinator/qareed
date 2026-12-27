/* Qareed web page. It only sends requests and draws answers: composing, scanning and every model call
   happen in the Python server. Everything on the page is English except the poems themselves. */
"use strict";
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = x => (x == null || Number.isNaN(x)) ? "—" : Math.round(x * 100) + "%";
const ar = s => `<span lang="ar" dir="rtl">${esc(s)}</span>`;
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const secs = s => s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;

// ---------- names: English transliteration, with the Arabic in parentheses ----------
const METER_EN = { taweel: "al-Ṭawīl", madeed: "al-Madīd", baseet: "al-Basīṭ", wafer: "al-Wāfir", kamel: "al-Kāmil",
  hazaj: "al-Hazaj", rajaz: "al-Rajaz", ramal: "al-Ramal", saree: "al-Sarīʿ", munsareh: "al-Munsariḥ", khafeef: "al-Khafīf",
  mudhare: "al-Muḍāriʿ", muqtadab: "al-Muqtaḍab", mujtath: "al-Mujtathth", mutakareb: "al-Mutaqārib", mutadarak: "al-Mutadārak" };
const FORM_EN = { "تام": "full", "مجزوء": "majzūʾ", "مخلع": "mukhallaʿ", "مشطور": "mashṭūr", "منهوك": "manhūk" };
const LETTER_EN = { "ء": "hamza", "ب": "bāʾ", "ت": "tāʾ", "ث": "thāʾ", "ج": "jīm", "ح": "ḥāʾ", "خ": "khāʾ", "د": "dāl", "ذ": "dhāl",
  "ر": "rāʾ", "ز": "zāy", "س": "sīn", "ش": "shīn", "ص": "ṣād", "ض": "ḍād", "ط": "ṭāʾ", "ظ": "ẓāʾ", "ع": "ʿayn", "غ": "ghayn",
  "ف": "fāʾ", "ق": "qāf", "ك": "kāf", "ل": "lām", "م": "mīm", "ن": "nūn", "ه": "hāʾ", "و": "wāw", "ي": "yāʾ", "ا": "alif" };
const VOWEL_EN = { "\u064e": ["fatḥa", "فتحة"], "\u064f": ["ḍamma", "ضمة"], "\u0650": ["kasra", "كسرة"], "\u0652": ["sukūn", "سكون"], "?": ["no vowel mark", ""] };
const meterName = (key, arName) => `${esc(METER_EN[key] || key)} (${ar(arName || (state.meters[key] || {}).ar || "")})`;
const formName = f => f && f !== "تام" ? ` ${esc(FORM_EN[f] || f)} (${ar(f)})` : "";
const letterName = ch => `${esc(LETTER_EN[ch] || ch)} (${ar(ch)})`;
const vowelName = v => { const n = VOWEL_EN[v]; return n ? esc(n[0]) + (n[1] ? ` (${ar(n[1])})` : "") : ""; };

// Foot names come vocalized ("فَعُولُنْ"); write them in Latin letters ("faʿūlun").
const LAT = { "ف": "f", "ع": "ʿ", "ل": "l", "ن": "n", "م": "m", "س": "s", "ت": "t", "و": "w", "ي": "y", "ء": "ʾ", "ك": "k", "ر": "r", "د": "d", "ب": "b", "ق": "q", "ه": "h" };
const SHORT = { "\u064e": "a", "\u064f": "u", "\u0650": "i" };
function translit(s) {
  const cs = [...String(s || "").normalize("NFC")];
  let out = "";
  cs.forEach((c, i) => {
    const next = cs[i + 1];
    if (SHORT[c]) out += SHORT[c];
    else if (c === "\u0651") { const m = out.match(/[^aiuāīū]$/); if (m) out += m[0]; }
    else if (c === "ا") out = out.endsWith("a") ? out.slice(0, -1) + "ā" : out + "ā";
    else if (c === "و" && out.endsWith("u") && !SHORT[next]) out = out.slice(0, -1) + "ū";
    else if (c === "ي" && out.endsWith("i") && !SHORT[next]) out = out.slice(0, -1) + "ī";
    else if (LAT[c]) out += LAT[c];
  });
  return out;
}
const SYM = p => [...String(p || "")].map(c => `<span>${c === "1" ? "/" : "o"}</span>`).join("");

// ---------- state ----------
const state = { meters: {}, meterList: [], providers: [], info: null, last: null, round0: null, abort: null };
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* storage unavailable */ } },
};
function saveCode(c) { try { localStorage.setItem("qareed-code", c); } catch (e) { /* ignore */ } window.qareedCode = c; }
function loadCode() { try { return localStorage.getItem("qareed-code") || window.qareedCode || ""; } catch (e) { return window.qareedCode || ""; } }

const EXAMPLES = [                       // example requests: in Arabic, as the task asks
  "اكتب قصيدة عن حب الوطن على البحر الطويل",
  "قصيدة رثاء لصديق على البحر الكامل قافيتها الميم",
  "اكتب ستة أبيات في الحكمة على البحر البسيط بقافية الراء",
  "اكتب أربعة أبيات عن الأم على البحر الوافر",
  "وصف المطر على المتقارب من خمسة أبيات",
  "قصيدة عن الصداقة على مجزوء الرمل",
];

// ---------- rendering a scanned poem ----------
// The tile shows the part of the verse the foot covers, as written (a word split between feet is marked ـ);
// the prosodic (arudi) spelling the engine scanned is in the tooltip.
function footHTML(f) {
  const name = translit(f.name);
  const words = f.text || f.letters;
  const spelled = f.letters ? ` · prosodic spelling (الكتابة العروضية): ${f.letters}` : "";
  if (!f.errors) return `<span class="ft" title="${esc(name + spelled)}"><span class="fl">${esc(words)}</span><span class="sy">${SYM(f.got)}</span><span class="fn">${esc(name)}</span></span>`;
  const allowed = f.allowed.map(translit).join(" or ");
  return `<span class="ft err" title="${esc("expected " + allowed + spelled)}"><span class="fl">${esc(words) || "—"}</span><span class="sy">${SYM(f.got) || "∅"}</span><span class="fn">expected ${esc(name)}</span></span>`;
}
function rhymeIssue(c) {
  if (c.kind === "none") return "No rhyme found at the end of this verse";
  if (c.kind === "rawi") return `Rhyme letter is ${letterName(c.got)}, not ${letterName(c.want)}`;
  if (c.kind === "vowel") return `Rhyme vowel is ${vowelName(c.got)}, not ${vowelName(c.want)}: iqwāʾ (${ar("إقواء")})`;
  if (c.kind === "ridf") return `The long vowel before the rhyme letter (ridf, ${ar("ردف")}) differs from the other verses`;
  if (c.kind === "repeat") return `Repeats the rhyme word of verse ${c.verse}: īṭāʾ (${ar("إيطاء")})`;
  return esc(c.kind);
}
function verseHTML(v, i, extra) {
  const notes = [];
  const broken = v.hemis.map((h, k) => h.feet.some(f => f.errors) || h.cost > 0 ? (k ? `second half (ʿajuz, ${ar("العجز")})` : `first half (ṣadr, ${ar("الصدر")})`) : "").filter(Boolean);
  if (broken.length) notes.push(`<span class="e">Meter breaks in the ${broken.join(" and the ")}</span>`);
  const codes = extra.rhyme && extra.rhyme.codes ? extra.rhyme.codes[i] || [] : [];
  codes.forEach(c => notes.push(`<span class="e">${rhymeIssue(c)}</span>`));
  if (extra.repaired && extra.repaired.has(i)) notes.push('<span class="g">Rewritten after scanning</span>');
  const fl = extra.flags && extra.flags[i];
  if (fl && fl.original && fl.original.flagged) notes.push(`<span class="e">${fl.original.exact ? "A half-verse matches a verse in the corpus" : "Very close to verses in the corpus"}</span>`);
  if (fl && fl.blind === false && v.ok) notes.push('<span class="e">Breaks the meter when vocalized again without being told the meter</span>');
  const bad = !v.verse_ok, fixing = !!extra.fixing && extra.fixing.includes(i);
  if (fixing) notes.unshift('<span class="w">Being rewritten now…</span>');
  return `<div class="verse${bad ? " bad" : ""}${fixing ? " fixing" : ""}" data-i="${i}" dir="rtl"><span class="num" aria-label="Verse ${i + 1}">${i + 1}</span>` +
    v.hemis.map((h, k) => `<div class="hemi ${k ? "a" : "s"}"><span class="txt" lang="ar">${esc(h.text)}</span><div class="feet">${h.feet.map(footHTML).join("")}</div></div>`).join("") +
    (notes.length ? `<div class="vnote">${notes.join("")}</div>` : "") + "</div>";
}
function scoreHTML(k, v, s, cls) { return `<div class="sc ${cls || ""}"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s || ""}</div></div>`; }

// The banner at the top of the sheet says what the sheet is showing: a draft still being worked on (it moves),
// the final poem (static), a stopped run, or the prepared example.
function phaseHTML() {
  const p = state.phase;
  if (!p) return "";
  const dot = p.kind === "working" ? '<span class="dot" aria-hidden="true"></span>' : "";
  const eta = p.kind === "working" ? `<span class="eta" aria-live="off">${esc(etaText())}</span>` : "";
  return `<div class="phase ${p.kind}" role="status">${dot}<div><b>${esc(p.title)}</b><span>${esc(p.detail || "")}</span>${eta}</div></div>`;
}
// The time left comes from the server (pipeline/eta.py); between its updates the page counts down.
const about = s => s < 90 ? `${Math.max(5, Math.round(s / 5) * 5)} s` : s < 300 ? secs(Math.round(s / 30) * 30).replace(" 0 s", "") : `${Math.round(s / 60)} min`;
function etaText() {
  const e = state.eta;
  if (!e) return "";
  const so = secs((Date.now() - e.t0) / 1000) + " so far";
  if (e.left == null) return `${e.loading ? "" : "Working out how long this will take · "}${so}`;
  const left = e.left - (Date.now() - e.at) / 1000;
  const what = e.loading ? " of download left, then the poem" : " left";
  return left > 3 ? `About ${about(left)}${what} · ${so}` : `Almost there, a little slower than estimated · ${so}`;
}
function setEta(left, loading) { if (state.eta) { state.eta.left = left ?? null; state.eta.at = Date.now(); state.eta.loading = !!loading; showEta(); } }
function showEta() { const el = document.querySelector("#sheet .phase .eta"); if (el) el.textContent = etaText(); $("etaLine").textContent = etaText(); $("etaLine").hidden = !state.eta; }
function setPhase(kind, title, detail) {
  state.phase = { kind, title, detail };
  const sheet = $("sheet"), el = sheet.querySelector(".phase");
  if (el) el.outerHTML = phaseHTML(); else sheet.insertAdjacentHTML("afterbegin", phaseHTML());
  sheet.classList.toggle("working", kind === "working");
  $("copyBtn").disabled = kind === "working";
}
function renderSheet(title, scan, opt = {}) {
  const n = scan.verses.length, okN = scan.verses.filter(v => v.verse_ok).length;
  const rh = scan.rhyme;
  const finished = opt.final || state.phase?.kind === "example";
  let h = phaseHTML() + `<h2 lang="ar" dir="rtl">${esc(title || "قصيدة")}</h2>`;
  h += `<div class="meta"><span>Meter <b>${meterName(scan.meter, scan.meter_ar)}${formName(scan.form)}</b></span>` +
    (rh ? `<span>Rhyme <b>${letterName(rh.rawi)}</b>${rh.vowel && rh.vowel !== "?" ? ", with " + vowelName(rh.vowel) : ""}</span>` : "") +
    `<span>${plural(n, "verse")}</span></div>`;
  h += scan.verses.map((v, i) => verseHTML(v, i, { rhyme: rh, repaired: opt.repaired, flags: opt.flags, fixing: opt.fixing })).join("");
  if (!finished) {
    h += '<p class="scores-wait">The scores appear when the poem is finished.</p>';
  } else {
    const sc = [];
    const draftOk = opt.round0 ? opt.round0.verses.filter(v => v.verse_ok).length : null;
    sc.push(scoreHTML("Meter", `${okN}/${n}`, draftOk != null && opt.final ? `${draftOk}/${n} in the first draft` : "verses that scan", okN === n ? "good" : "badv"));
    if (rh) sc.push(scoreHTML("Rhyme", pct(rh.consistency), "same letter and vowel", rh.consistency === 1 ? "good" : "badv"));
    sc.push(scoreHTML("Vowel marks", pct(scan.coverage), "letters that carry one"));
    if (opt.flags) {
      const bl = opt.flags.filter(f => f.blind != null);
      if (bl.length) sc.push(scoreHTML("Blind test", pct(bl.filter(f => f.blind).length / bl.length), "still scans when re-vocalized", bl.every(f => f.blind) ? "good" : ""));
      const bad = opt.flags.filter(f => f.original && f.original.flagged).length;
      sc.push(scoreHTML("Originality", bad ? `${bad} flagged` : "clean", "against 55,440 corpus verses", bad ? "badv" : "good"));
    }
    if (opt.critic && opt.critic.mean) sc.push(scoreHTML("Critic", opt.critic.mean.toFixed(1) + "/5", "meaning, imagery, coherence, language, originality"));
    if (opt.timings && opt.timings.total) sc.push(scoreHTML("Time", secs(opt.timings.total), ["draft", "repair", "blind", "critic"].filter(k => opt.timings[k]).map(k => `${k} ${secs(opt.timings[k])}`).join(" · ")));
    if (opt.usage && opt.usage.dollars != null) sc.push(scoreHTML("API cost", "$" + opt.usage.dollars.toFixed(opt.usage.dollars < 0.1 ? 3 : 2), `${plural(opt.usage.calls, "call")} · ${Math.round((opt.usage.input + opt.usage.output) / 1000)}k tokens`));
    h += `<div class="scores">${sc.join("")}</div>`;
  }
  if (opt.critic && opt.critic.comment) {
    const c = opt.critic;
    h += `<div class="critic"><b>Critic:</b> ${esc(c.comment)}` + (c.errors && c.errors.length ? `<ul>${c.errors.map(e => `<li>${esc(e)}</li>`).join("")}</ul>` : "") + "</div>";
  }
  $("sheet").innerHTML = h;
  $("sheet").classList.toggle("working", state.phase?.kind === "working");
  state.last = { title, verses: scan.verses.map(v => v.hemis.map(x => x.text)) };
  renderMeterCard(scan.meter);
}
function renderDraft(text) {
  const lines = String(text).split("\n");
  let title = "";
  const verses = [];
  lines.forEach((l, i) => {
    const t = l.trim();
    if (t.startsWith("العنوان")) { title = t.split(":").slice(1).join(":").trim(); return; }
    if (t.startsWith("البحر")) return;
    const parts = t.split("|").map(x => x.trim()).filter(Boolean);
    const done = i < lines.length - 1;                         // the last line may still be arriving
    if (parts.length === 2 && done) verses.push(parts);
  });
  if (!title && !verses.length) return;
  state.draftTitle = title;
  $("sheet").innerHTML = phaseHTML() + `<h2 lang="ar" dir="rtl">${esc(title || "…")}</h2>` +
    verses.map((v, i) => `<div class="verse pending" dir="rtl"><span class="num">${i + 1}</span><div class="hemi s"><span class="txt" lang="ar">${esc(v[0])}</span></div><div class="hemi a"><span class="txt" lang="ar">${esc(v[1])}</span></div></div>`).join("") +
    '<p class="scores-wait">Not checked yet: the meter is scanned when the draft is complete.</p>';
}
function renderMeterCard(key) {
  const m = key && state.meters[key];
  if (!m) { $("meterCard").innerHTML = '<div class="mt">Pick a meter or name one in the request, or let the model choose and the checker identify it.</div>'; return; }
  $("meterCard").innerHTML = `<div class="mn">${meterName(m.key, m.ar)}</div><div class="mf" lang="ar" dir="rtl">${esc(m.miftah)}</div>` +
    `<div class="mt">Feet: ${m.foot_names.map(translit).join(" · ")}</div><div class="mt">Rhythm of one half: ${esc(m.pattern.map(p => p.replace(/1/g, "/").replace(/0/g, "o")).join("  "))}</div>`;
}

// ---------- talking to the server ----------
async function api(path, body) {
  const r = await fetch(path, { method: body ? "POST" : "GET", headers: { "Content-Type": "application/json", "X-Access-Code": loadCode() },
    body: body ? JSON.stringify(body) : undefined });
  if (!r.ok) throw await httpError(r);
  return r.json();
}
async function httpError(r) {
  let detail = "";
  try { detail = (await r.json()).detail; } catch (e) { /* not JSON */ }
  if (r.status === 401) { $("codebox").hidden = false; $("codeMsg").textContent = "Enter the access code from your link, then try again."; return new Error("This site needs the access code from your link."); }
  if (r.status === 429) return new Error("The hourly limit for this site was reached. Please try again later.");
  return new Error(typeof detail === "string" && detail ? detail : `The server answered ${r.status}.`);
}
async function stream(path, body, onEvent, signal) {
  const r = await fetch(path, { method: "POST", signal, headers: { "Content-Type": "application/json", "X-Access-Code": loadCode() }, body: JSON.stringify(body) });
  if (!r.ok) throw await httpError(r);
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value;
    let k;
    while ((k = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, k); buf = buf.slice(k + 2);
      let ev = "message", data = "";
      chunk.split("\n").forEach(line => { if (line.startsWith("event:")) ev = line.slice(6).trim(); else if (line.startsWith("data:")) data += line.slice(5).trim(); });
      if (data) onEvent(ev, JSON.parse(data));
    }
  }
}

// ---------- compose ----------
function fillSelect(sel, items, first) {
  sel.innerHTML = (first ? `<option value="">${esc(first)}</option>` : "") + items.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("");
}
const steps = $("steps");
function uiStep(label) {
  const li = document.createElement("li"), t0 = Date.now();
  li.className = "run"; li.innerHTML = `<span>${esc(label)}…</span><span class="t"></span>`; steps.appendChild(li);
  const tick = setInterval(() => { li.querySelector(".t").textContent = secs((Date.now() - t0) / 1000); }, 1000);
  const end = (cls, text) => { clearInterval(tick); li.className = cls; li.querySelector("span").textContent = label + (text ? ": " + text : ""); li.querySelector(".t").textContent = secs((Date.now() - t0) / 1000); };
  return { done: t => end("done", t), fail: t => end("fail", t), stop: () => clearInterval(tick),
    set: text => { li.querySelector("span").textContent = text; } };
}
function localHints() {
  const p = state.providers.find(x => x.name === $("optProvider").value);
  const local = !!(p && p.local);
  $("exNote").textContent = local ? "Small models sometimes copy it; copied verses are dropped." : "";
  $("blindNote").textContent = local ? "Adds a minute or more with a model on this machine." : "";
  $("criticNote").textContent = local ? "Adds a minute or more with a model on this machine." : "";
  $("optEx").checked = true; $("optBlind").checked = false; $("optCritic").checked = false;   // only the first two boxes start ticked
  const own = !!(p && p.api === "own");                 // writes from the request alone: no example, blind test or critic
  ["optEx", "optBlind", "optCritic"].forEach(id => { $(id).disabled = own; if (own) $(id).checked = false; });
  if (own) { $("exNote").textContent = ""; $("blindNote").textContent = $("criticNote").textContent = "Needs a model that follows instructions; not available with this one."; }
  $("optRounds").value = "2";
  const th = p && p.thinking;
  $("thinkRow").hidden = !th;
  $("optThink").checked = !!th; $("optThink").disabled = th === "always";
  $("thinkNote").textContent = th === "always" ? "This model always does." : local
    ? (/4B/.test(p.label) ? "Recommended for this small model. " : "") + "The model works through the meter before the draft and before each repair. Several times slower, even with a GPU." : p && p.api === "fanar" ? "Before each repair only: Fanar-Diwan itself doesn't think. Slower." : "The model works through the meter before the draft and before each repair. Slower, and costs more.";
}

// ---------- the visitor's own API key ----------
// Kept in sessionStorage: this tab only, gone when the tab closes. One per company.
const KEYS = {
  anthropic: { company: "Anthropic", hint: "sk-ant-…", shape: /^sk-ant-[\w-]{10,}$/, wrong: "That doesn't look like an Anthropic API key. Keys start with sk-ant-.",
    msg: "Claude runs on your own Anthropic account, and each poem is billed to it.",
    get: 'Keys are made in the <a href="https://platform.claude.com/settings/keys" target="_blank" rel="noopener">Claude Console</a>.' },
  gemini: { company: "Gemini", hint: "", shape: /^[!-~]{8,}$/, wrong: "That doesn't look like a Gemini API key: it should be one line without spaces.",
    msg: "A key from Google AI Studio is free and needs no billing account. On the free tier, Google may use the requests to improve its products.",
    get: '<a href="https://aistudio.google.com/apikey" target="_blank" rel="noopener">Get a free key</a>.' },
  fanar: { company: "Fanar", hint: "", shape: /^[!-~]{8,}$/, wrong: "That doesn't look like a Fanar API key: it should be one line without spaces.",
    msg: "Fanar runs on QCRI's servers with your own Fanar key.",
    get: '<a href="https://api.fanar.qa/request" target="_blank" rel="noopener">Request a key from Fanar</a>.' },
};
const chosen = () => state.providers.find(x => x.name === $("optProvider").value);
const keyId = p => "qareed." + p.api;
const loadKey = p => { try { return sessionStorage.getItem(keyId(p)) || ""; } catch (e) { return ""; } };
const saveKey = (p, k) => { try { if (k) sessionStorage.setItem(keyId(p), k); else sessionStorage.removeItem(keyId(p)); } catch (e) { /* not remembered */ } };
// A model the server's own key runs, until that key's free daily requests run out: then the visitor's key.
const spent = new Set();
const needsKey = p => !!(p && p.own_key && (!p.ready || spent.has(p.name)));
function keyError(msg) { $("keyErr").textContent = msg || ""; $("keyErr").hidden = !msg; if (msg) $("apiKey").focus(); }
function keyBox() {
  const p = chosen(), need = needsKey(p);
  $("keybox").hidden = !need;
  $("apiKey").value = need ? loadKey(p) : "";
  if (need) {
    const k = KEYS[p.api];
    $("keyLabel").textContent = `Your ${k.company} API key`; $("apiKey").placeholder = k.hint;
    $("keyMsg").textContent = k.msg; $("keyGet").innerHTML = k.get;
  }
  $("keyForget").hidden = !$("apiKey").value;
  keyError("");
}
$("apiKey").addEventListener("input", () => { $("keyForget").hidden = !$("apiKey").value; keyError(""); });
$("keyForget").addEventListener("click", () => { saveKey(chosen(), ""); keyBox(); $("apiKey").focus(); });

const gb = n => (n / 1e9).toFixed(n < 1e10 ? 2 : 1);
function downloadText(d) {
  const name = String(d.what || "").replace(/^model\s+/, "").replace(/-(UD-)?Q\d_K_[A-Z]+\.gguf$/, "").replace(/\.gguf$/, "");
  if (d.what === "loading model into memory") return "Loading the model into memory";
  if (/did not start/.test(d.what)) return d.what;
  const amount = d.total ? `${gb(d.done)} of ${gb(d.total)} GB (${Math.floor(d.done / d.total * 100)}%)` : `${gb(d.done)} GB`;
  return `Downloading ${name} (first use only): ${amount}`;
}

$("composeForm").addEventListener("submit", async e => {
  e.preventDefault();
  if (state.abort) return;
  if ($("code").value.trim()) saveCode($("code").value.trim());
  const body = {
    request: $("req").value.trim(), provider: $("optProvider").value || null,
    meter: $("optMeter").value || null, rawi: $("optRawi").value || null,
    // left alone, the field means "4 unless the request names a number", which the server works out
    verses: state.countSet && $("optCount").value ? Math.max(2, Math.min(12, +$("optCount").value)) : null,
    rounds: +$("optRounds").value, style: $("optStyle").value,
    example: $("optEx").checked, blind: $("optBlind").checked, critic: $("optCritic").checked,
    think: $("optThink").checked,
  };
  if (body.request.length < 2) { $("req").focus(); return; }
  const who = chosen();
  if (needsKey(who)) {
    const key = $("apiKey").value.trim(), k = KEYS[who.api];
    if (!key) return keyError(`Enter your ${k.company} API key to use this model, or pick one of the open models.`);
    if (!k.shape.test(key)) return keyError(k.wrong);
    keyError(""); saveKey(who, key); body.api_key = key;
  }
  steps.innerHTML = "";
  state.abort = new AbortController();
  $("goBtn").disabled = true; $("stopBtn").hidden = false;
  $("sheet").innerHTML = "";
  state.eta = { t0: Date.now(), at: Date.now(), left: null };
  const ticking = setInterval(showEta, 1000); showEta();
  setPhase("working", "Writing the first draft", "This is not the poem yet: every verse is checked, and broken ones are rewritten.");
  let cur = null, scan = null, title = "", repaired = new Set(), rounds = body.rounds, fixing = null;
  state.draftTitle = "";
  const step = label => { if (cur) cur.done(); cur = uiStep(label); };
  const redraw = () => scan && renderSheet(title, scan, { repaired, round0: state.round0, fixing });
  try {
    await stream("api/generate", body, (ev, d) => {
      if (ev === "request") {
        const bits = [d.meter ? meterName(d.meter, d.meter_ar) : "meter: the model picks", d.rawi ? "rhyme " + letterName(d.rawi) : "rhyme: the model picks", plural(d.count, "verse")];
        const li = document.createElement("li"); li.className = "done"; li.innerHTML = `<span>Request read: ${bits.join(" · ")}</span>`; steps.appendChild(li);
        if (d.settings) rounds = d.settings.rounds;
        if (d.meter) renderMeterCard(d.meter);
      } else if (ev === "download") {
        if (!cur || !cur.download) { step("Getting the model ready"); cur.download = true; }
        cur.set(downloadText(d));
        setPhase("working", "Getting the model ready", downloadText(d));
        setEta(d.left, true);
      } else if (ev === "eta") {
        setEta(d.left);
      } else if (ev === "thinking") {
        const far = `${d.tokens.toLocaleString("en")} of up to ${d.budget.toLocaleString("en")} tokens`;
        if (fixing == null) setPhase("working", "Thinking before the draft", `The model is working through the meter: ${far}.`);
        else if (cur && cur.base) cur.set(`${cur.base}: verse ${fixing[0] + 1}, thinking (${far})…`);
      } else if (ev === "stage") {
        step(d.label);
        cur.base = d.label;
        if (d.stage === "vowels") setPhase("working", "Adding vowel marks", "The poem came without vowels, and the meter can't be checked without them. The words stay the same.");
        else if (d.stage === "draft") setPhase("working", "Writing the first draft", "Verses appear as the model writes them. They are checked when the draft is complete.");
        else if (d.stage === "repair") {
          const r = (d.label.match(/round (\d+)/) || [])[1] || "1";
          setPhase("working", `Draft: repair round ${r} of ${rounds}`, `${plural(d.verses.length, "verse")} broke the meter and ${d.verses.length === 1 ? "is" : "are"} being rewritten. Red verses are not final.`);
        } else if (d.stage === "blind") setPhase("working", "Almost done: blind re-vocalization test", "The verses below will not change; one last check of their vowels.");
        else if (d.stage === "critic") setPhase("working", "Almost done: asking the critic", "The verses below will not change.");
      } else if (ev === "draft_text") {
        if (/^Thinking/.test(state.phase?.title)) setPhase("working", "Writing the first draft", "Verses appear as the model writes them. They are checked when the draft is complete.");
        renderDraft(d.text);
      } else if (ev === "scan") {
        scan = d.scan; state.round0 = d.scan;
        const ok = scan.verses.filter(v => v.verse_ok).length, n = scan.verses.length;
        if (cur) cur.done(`${ok} of ${n} verses scan`); cur = null;
        title = state.draftTitle || title;
        setPhase("working", "First draft, checked", ok === n ? "Every verse scans. Running the last checks." :
          rounds ? `${ok} of ${n} verses scan. The others go back to the model next.` : `${ok} of ${n} verses scan. Repairs are off, so this is close to final.`);
        redraw();
      } else if (ev === "repair_start") {
        fixing = d.verses || [d.verse]; redraw();
        if (cur && cur.base) cur.set(d.verses ? `${cur.base}: ${plural(d.verses.length, "verse")} in one request…` : `${cur.base}: verse ${d.verse + 1}…`);
      } else if (ev === "repair_done") {
        if (d.accepted) repaired.add(d.verse);
        fixing = null; scan = d.scan; redraw();
      } else if (ev === "note") {
        const li = document.createElement("li"); li.innerHTML = `<span>${esc(d.text)}</span>`; steps.appendChild(li);
      } else if (ev === "done") {
        if (cur) cur.done(); cur = null;
        const ok = d.scan.verses.filter(v => v.verse_ok).length, n = d.scan.verses.length;
        state.phase = { kind: "final", title: "Final poem", detail: `Finished in ${secs(d.timings.total)} · ${ok} of ${n} verses scan` };
        const rep = new Set((d.repairs || []).filter(r => r.accepted).map(r => r.verse));
        renderSheet(d.title, d.scan, { repaired: rep, round0: state.round0, flags: d.flags, critic: d.critic, timings: d.timings, usage: d.usage, final: true });
        $("copyBtn").disabled = false;
        const li = document.createElement("li"); li.className = "done"; li.innerHTML = `<span>Finished</span><span class="t">${secs(d.timings.total)}</span>`; steps.appendChild(li);
        const h = store.get("qareed.poems.v2", []); h.unshift({ at: Date.now(), request: body.request, title: d.title, verses: d.verses }); store.set("qareed.poems.v2", h.slice(0, 20));
      } else if (ev === "error") {
        const p = chosen();
        if (p && p.api === "gemini" && p.ready && !body.api_key && /No Gemini model could answer/.test(d.message)) {
          spent.add(p.name); keyBox();
          throw new Error("This server's free Gemini requests for today are used up. You can paste your own free Gemini key in the box on the left and press Compose again.");
        }
        throw new Error(d.message);
      }
    }, state.abort.signal);
  } catch (err) {
    const msg = err.name === "AbortError" ? "Stopped." : err.message;
    if (cur) cur.fail(msg); else uiStep("Stopped").fail(msg);
    if (scan) { fixing = null; state.phase = { kind: "failed", title: "Stopped before the poem was finished", detail: `${msg} The verses below are an unfinished draft.` }; redraw(); }
    else { $("sheet").innerHTML = ""; setPhase("failed", "Stopped", msg); }
    $("copyBtn").disabled = false;
  } finally {
    clearInterval(ticking); state.eta = null; showEta();
    state.abort = null; $("goBtn").disabled = false; $("stopBtn").hidden = true;
    $("sheet").classList.remove("working");
  }
});
$("stopBtn").addEventListener("click", () => state.abort && state.abort.abort());

function poemText() {
  if (!state.last) return "";
  return (state.last.title ? state.last.title + "\n\n" : "") + state.last.verses.map(v => v.join("    ")).join("\n");
}
$("copyBtn").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(poemText()); $("copyBtn").textContent = "Copied"; } catch (e) { $("copyBtn").textContent = "Could not copy"; }
  setTimeout(() => { $("copyBtn").textContent = "Copy the poem"; }, 1600);
});
$("scanToggle").addEventListener("click", () => {
  const off = $("sheet").classList.toggle("hide-scan");
  $("scanToggle").textContent = off ? "Show scansion" : "Hide scansion";
});
$("exChips").innerHTML = EXAMPLES.map(t => `<button type="button" lang="ar" dir="rtl">${esc(t)}</button>`).join("");
$("exChips").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { $("req").value = b.textContent; } });
$("optMeter").addEventListener("change", () => renderMeterCard($("optMeter").value));
$("optCount").addEventListener("input", () => { state.countSet = !!$("optCount").value; });
$("optCount").addEventListener("blur", () => { if (!$("optCount").value) $("optCount").value = "4"; });
$("optProvider").addEventListener("change", localHints);
$("optProvider").addEventListener("change", keyBox);

// ---------- meters ----------
function renderMeters() {
  $("meterGrid").innerHTML = state.meterList.map(m => `<div class="mcard"><h3>${meterName(m.key, m.ar)}</h3>` +
    `<div class="ff" lang="ar" dir="rtl">${esc(m.feet)}</div><div class="fm">${m.foot_names.map(translit).join(" · ")}</div><div class="sy">${esc(m.pattern.map(p => p.replace(/1/g, "/").replace(/0/g, "o")).join("  "))}</div>` +
    `<div class="mk" lang="ar" dir="rtl">${esc(m.miftah)}</div>` +
    `<div class="fm">Forms: ${m.forms.map(f => esc(FORM_EN[f] || f) + " (" + ar(f) + ")").join(", ")}</div></div>`).join("");
}

// ---------- method ----------
function renderMethod(d) {
  const B = d.buckets, full = B["full (≥0.70)"];
  const bar = (name, v, cls) => `<div class="hbar ${cls || ""}"><span>${name}</span><span class="bar"><i style="width:${(v * 100).toFixed(1)}%"></i></span><span>${(v * 100).toFixed(1)}%</span></div>`;
  $("methodBody").innerHTML = `
  <div class="big">
    ${scoreHTML("Meter identified, fully vocalized held-out verses", (full.top1 * 100).toFixed(1) + "%", `n = ${full.n}, MetRec test split, no training`)}
    ${scoreHTML("Verses accepted as their labelled meter", (full.pass * 100).toFixed(1) + "%", "exact scan, zero broken feet")}
    ${scoreHTML("False acceptance", (full.fa * 100).toFixed(1) + "%", "scans as another meter")}
    ${scoreHTML("Gold verses and meter keys", `${d.gold.pass}/${d.gold.total}`, "16 al-Ḥillī keys and 20 classical verses")}
  </div>
  <h3>The models on this server</h3>
  <p>The default model is Google Gemini, through Google's free API tier. It thinks before it writes, so a poem takes a minute or two. The free tier allows few requests a day, so a poem uses one request for the draft and one per repair round, in which all broken verses are rewritten together; the blind test and the critic go to a lighter Gemini model. When one model has no requests left, the next is used, and when the server's free requests for the day are gone, the page asks for the visitor's own free key.</p>
  <p>Qareed's own model, described below, runs on this server with llama.cpp. Claude (Anthropic) and Fanar-Diwan, the classical-poetry model of the Qatar Computing Research Institute (QCRI), run on the visitor's own API key, which the page sends with the request and never stores. With Fanar, Fanar-Diwan writes the verses, and Fanar-C-2-27B adds vowel marks when they are missing (three readings, keeping the one that scans best and never changing a letter) and rewrites verses that break the meter. The same meter check applies to every model. Open Qwen models (Qwen3.5-9B and larger) can also run on a local machine with the code; in testing, Qwen3.5-9B rarely kept the meter.</p>
  <div id="ownModel"></div>
  <h3>The prosody engine</h3>
  <p>It rewrites each half-verse in arudi writing, where what is pronounced is written: shadda doubles a letter, tanwīn adds a nūn, the connecting hamza (hamzat al-waṣl, ${ar("همزة الوصل")}) drops inside a line, the sun-letter lām assimilates, hidden long vowels are restored, the silent alif after the plural wāw is removed, and the last vowel of the verse is lengthened (ishbāʿ, ${ar("إشباع")}). Under each verse, every foot shows the part of the verse it covers. Feet cut across words, so a word split between two feet is marked with ـ, and a doubled letter or a long vowel that sounds on both sides of the cut appears in both. Hover over a foot to see its arudi spelling.</p>
  <p>The resulting voweled/silent sequence is aligned against every form of the 16 meters, full and shortened, with their licensed variations (ziḥāfāt, ${ar("زحافات")}, and ʿilal, ${ar("علل")}), as an approximate match with edit costs. The alignment says which foot broke, what was expected and what arrived, and the repair prompt sends exactly that back to the model.</p>
  <h3>Held-out results</h3>
  ${Object.entries(B).map(([k, v]) => bar(`${k.replace("full", "Fully vocalized").replace("partial", "Partly vocalized").replace("sparse", "Barely vocalized")} · n=${v.n}`, v.top1)).join("")}
  <p class="note">Top-1 meter identification by how much of each verse carries vowel marks. That is why the model is always asked for full vocalization.</p>
  <div class="scroll"><table><thead><tr><th>Meter</th><th>Verses</th><th>Top-1</th><th>Accepted</th></tr></thead><tbody>${Object.entries(d.perMeter).sort((a, b) => b[1].n - a[1].n).map(([k, v]) => `<tr><td>${meterName(k)}</td><td>${v.n}</td><td>${(v.top1 * 100).toFixed(0)}%</td><td>${(v.pass * 100).toFixed(0)}%</td></tr>`).join("")}</tbody></table></div>
  <h3>Why the engine and not a trained classifier</h3>
  <p>Meter is a property of the syllable sequence, which bag-of-n-gram models barely see. Baselines trained on MetRec, all on text with the vowel marks removed, against a published sequence model and the engine:</p>
  ${d.classifiers.map(c => bar(esc(c.name), c.acc, c.me ? "me" : "")).join("")}
  <h3>How quality is measured</h3>
  <ul>
    <li><b>Meter</b>: share of verses whose two halves both scan with zero broken feet, in the draft and after repair.</li>
    <li><b>Rhyme</b>: the same rhyme letter (rawī, ${ar("رويّ")}) and vowel in every verse, a consistent ridf, and no repeated rhyme word (īṭāʾ, ${ar("إيطاء")}).</li>
    <li><b>Blind re-vocalization</b>: the vowel marks are removed and the model adds them again without being told the meter. A verse that still scans was not forced by bent case endings.</li>
    <li><b>Originality</b>: a half-verse identical to one in the 55,440-verse corpus, or half its word 4-grams found there, is flagged as borrowed.</li>
    <li><b>Critic</b>: the model scores topic, imagery, coherence, language and originality from 1 to 5. Treat it as a screening signal; the final check is a human reader.</li>
  </ul>
  <h3>Known limits</h3>
  <ul>
    <li>Words split across the two halves (tadwīr, ${ar("تدوير")}), very rare variations and ambiguous unvocalized endings are not modelled.</li>
    <li>Scansion trusts the vowel marks; the blind test and the critic exist to catch vowels bent to fit.</li>
    <li>Small open models, Qareed's own included, still break the meter most of the time and sometimes repeat famous lines; the engine flags both, but it cannot make the wording better.</li>
  </ul>`;
}

function renderOwnModel(c) {
  const D = c.data, E = c.eval, n = x => Number(x).toLocaleString("en"), pc = x => `${Math.round(x * 100)}%`;
  const name = { base: "Untrained Qwen3-1.7B", trained: "Trained, one try", "trained + checker": "Trained, checker picks half-verses" };
  const base = c.base.split("/").pop();
  $("ownModel").innerHTML = `
  <h3>Qareed's own model</h3>
  <p>Qareed also trains a poetry model of its own: ${esc(base)}, a small open model (Apache 2.0), fine-tuned with LoRA on classical verses that pass Qareed's meter checker. The data step, the training and the evaluation are part of the code (<code>qareed train</code>, or <code>train.ps1</code> on Windows) and run on one consumer GPU.</p>
  <ul>
    <li><b>Data</b>: the Ashaar corpus (${n(D.poems)} poems, collected from Arabic poetry websites, for research use). Poems with a known classical meter and at least ${pc(D.threshold)} of their letters carrying vowel marks (${n(D.poems_scanned)} poems) were checked in their labelled meter, and ${n(D.verses_that_scan)} of their ${n(D.verses_scanned)} verses passed. Only runs of consecutive verses that scan and rhyme were kept, in pieces of 2 to 8 verses, with at most 4,000 pieces per meter: ${n(D.train_pieces)} pieces and ${n(D.train_verses)} verses for training, and ${n(D.test_pieces)} pieces from poems held out entirely, for testing.</li>
    <li><b>Format</b>: each example is a short request (meter, rhyme letter, number of verses, topic) followed by the verses, one per line with the halves separated by |. Only the verses count towards the loss.</li>
    <li><b>Training</b>: LoRA of rank ${c.rank} on every attention and feed-forward layer (about 2% of the weights), ${c.epochs} passes over the data, ${n(c.verse_tokens)} verse tokens, ${n(c.updates)} updates, ${c.hours} hours${c.gpu ? " on an " + esc(c.gpu) : ""}. Validation loss went from ${c.val_loss[0]} after ${c.first_save_minutes} minutes to ${c.val_loss[1]} at the end.</li>
    <li><b>Serving</b>: the adapter is merged into the model and converted to an 8-bit GGUF file for llama.cpp. On the site the model writes the poem from the request; each broken verse is then rewritten half by half: ${E.k} first halves, the checker keeps the two that scan best, ${E.k / 2} second halves after each, and the best verse is kept.</li>
  </ul>
  <p>Evaluation: ${E.requests} requests for four-verse poems, ${E.held_out} made from the held-out poems (meter, rhyme and topic) and ${E.benchmark} written like the example in the brief. Every verse is scored by the checker in the meter and rhyme the request named. A broken unit is one syllable added, dropped or with the wrong length.</p>
  <div class="scroll"><table><thead><tr><th></th><th>Verses that scan</th><th>Half-verses that scan</th><th>Broken units per verse</th><th>Scan and rhyme</th><th>Poems fully correct</th><th>Copied half-verses</th><th>Seconds per poem</th></tr></thead><tbody>
  ${E.rows.map(r => `<tr><td>${esc(name[r.name] || r.name)}</td><td>${pc(r.on_meter)}</td><td>${pc(r.halves_on_meter)}</td><td>${r.broken_units_per_verse}</td><td>${pc(r.on_meter_and_rhyme)}</td><td>${r.poems_all_correct} of ${r.requests || E.requests}</td><td>${r.copied_hemistichs}</td><td>${r.seconds_per_poem}</td></tr>`).join("")}
  </tbody></table></div>
  <p class="note">The untrained model was asked in plain Arabic; the trained models in their training format. Seconds per poem were measured on the training GPU; this server is slower.</p>
  <p>Training cut the broken units per verse to a third, and the checker-guided search to a sixth, so verses now miss the meter by about two syllables on average, and none copies the training data. That is still far from usable: few verses scan and no poem was fully correct, which is why Gemini is the default here. Likely reasons: the model is small, and the training verses carry only part of their vowel marks, so the model never learned to mark every syllable, which the checker needs. Next steps would be training on fully vocalized verses (vocalizing the corpus first with a diacritization model), a larger base model, and steering the model with the checker word by word while it writes.</p>`;
}

// ---------- routing and start ----------
const VIEWS = ["compose", "meters", "method"];
function route() {
  const v = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "compose";
  VIEWS.forEach(x => { $("v-" + x).hidden = x !== v; });
  document.querySelectorAll("nav.tabs a").forEach(a => { if (a.dataset.v === v) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
}
addEventListener("hashchange", route);

(async function start() {
  const fromLink = new URLSearchParams(location.search).get("code");
  if (fromLink) { saveCode(fromLink); history.replaceState(null, "", location.pathname + location.hash); }
  route();
  try {
    const info = await api("api/info");
    state.info = info;
    state.meterList = info.meters; info.meters.forEach(m => { state.meters[m.key] = m; });
    state.providers = info.providers.filter(p => (p.ready || p.own_key) && (p.name !== "mock" || info.provider === "mock"));
    fillSelect($("optMeter"), info.meters.map(m => [m.key, `${METER_EN[m.key]} (${m.ar})`]), "From the request, or automatic");
    fillSelect($("optRawi"), info.letters.filter(c => !"اوي".includes(c)).map(c => [c, `${LETTER_EN[c] || c} (${c})`]), "From the request, or automatic");
    const LABELS = state.labels = { openai: "OpenAI-compatible API", ollama: "Ollama on this machine", mock: "Mock model (canned answers, for tests)" };
    fillSelect($("optProvider"), state.providers.map(p => [p.name, needsKey(p) ? `${p.label.split(" (")[0]} (your API key)` : LABELS[p.name] || p.label]));
    if (info.provider && state.providers.some(p => p.name === info.provider)) $("optProvider").value = info.provider;
    const sel = () => state.providers.find(p => p.name === $("optProvider").value);
    const note = () => { const p = sel(); $("availNote").textContent = !p ? "No model is set up on this server." : p.api === "own" ? "Qareed's own model: Qwen3-1.7B fine-tuned on 59,715 classical verses that pass the meter checker. It writes the poem from the request, then rewrites each broken verse half by half while the checker keeps the half-verses that scan best. It is a research model: most of its verses still break the meter (see Method)." : p.local && !p.downloaded ? `The first poem with ${p.label.split(" (")[0]} downloads ${p.download_gb} GB, which takes a few minutes. Bigger models take longer per poem.${/compact/.test(p.label) ? " Compact models are squeezed to fit 18 GB of memory, at some cost in quality; close other big apps first." : ""}` : p.api === "gemini" ? "Uses the strongest free Gemini model that still has requests left today. It thinks before it writes, so a poem can take a few minutes. All broken verses are repaired in one request, to save the daily allowance." : p.api === "fanar" ? "Fanar-Diwan is a poetry model built by the Qatar Computing Research Institute (QCRI). It writes the verses; Fanar-C-2-27B adds vowel marks when they are missing and rewrites verses that break the meter." : p.api === "anthropic" ? `${p.label.split(" (")[0]} runs on Anthropic's servers and thinks before it writes, so a poem takes a minute or two. ${needsKey(p) ? "The cost of each poem shows when it is finished." : "Each poem is billed to the server's API key; its cost shows when the poem is finished."}` : ""; };
    $("optProvider").addEventListener("change", note);
    note();
    $("goBtn").disabled = !state.providers.length;
    if (info.gpu) $("gpuNote").hidden = false;
    if (info.needs_code && !loadCode()) $("codebox").hidden = false;
    localHints();
    keyBox();
    renderMeters();
    const s = info.sample;
    const scan = await api("api/scan", { text: s.verses.map(v => v.join(" | ")).join("\n"), meter: s.meter });
    if (!state.last) {
      state.phase = { kind: "example", title: "Example", detail: "Prepared in advance for the first example request, not generated in this session." };
      renderSheet(s.title, scan, {});
    }
  } catch (e) {
    $("availNote").textContent = e.message;
    $("sheet").innerHTML = `<div class="empty err">${esc(e.message)}</div>`;
  }
  fetch("static/method_data.json").then(r => r.json()).then(renderMethod)
    .then(() => fetch("static/model_card.json")).then(r => r.ok ? r.json() : null).then(c => c && renderOwnModel(c))
    .catch(() => { if (!$("methodBody").innerHTML) $("methodBody").innerHTML = "<p>The results file could not be loaded.</p>"; });
})();
