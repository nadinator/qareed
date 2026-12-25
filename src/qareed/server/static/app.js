// The page only renders. Every model call, scan and check runs in the Python server.
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const EXAMPLES = ["اكتب قصيدة عن حب الوطن على البحر الطويل", "اكتب أربعة أبيات عن الأم على البحر الوافر",
  "اكتب ستة أبيات في الحكمة على البحر البسيط بقافية الراء", "اكتب أبياتًا عن المطر على البحر الكامل",
  "اكتب قصيدة عن الصداقة على مجزوء الرمل"];

const LABELS = {
  claude: "Claude، نموذج تجاري عبر API (أقوى وأسرع)",
  local: "Qwen3.5-2B، نموذج مفتوح يعمل على الخادم",
  openai: "نموذج متوافق مع OpenAI عبر API",
  ollama: "نموذج محلي عبر Ollama",
};
function saveCode(c) { try { localStorage.setItem("qareed-code", c); } catch (e) {} window.qareedCode = c; }
function loadCode() { try { return localStorage.getItem("qareed-code") || window.qareedCode || ""; } catch (e) { return window.qareedCode || ""; } }

function show(v) {
  for (const s of document.querySelectorAll(".view")) s.hidden = s.id !== "v-" + v;
  for (const a of document.querySelectorAll("nav.tabs a")) a.toggleAttribute("aria-current", a.dataset.v === v) && a.setAttribute("aria-current", "page");
}
window.addEventListener("hashchange", () => show(location.hash.slice(1) || "compose"));

async function init() {
  show(location.hash.slice(1) || "compose");
  $("#chips").innerHTML = EXAMPLES.map(e => `<button type="button">${esc(e)}</button>`).join("");
  $("#chips").onclick = e => { if (e.target.tagName === "BUTTON") $("#req").value = e.target.textContent; };
  const info = await (await fetch("api/info")).json();
  const usable = info.providers.filter(p => p.ready && (p.name !== "mock" || p.name === info.provider));
  $("#model").textContent = usable.length > 1 ? "نموذجان للاختيار" : (info.label || "");
  $("#provider").innerHTML = usable
    .map(p => `<option value="${p.name}" ${p.name === info.provider ? "selected" : ""}>${esc(LABELS[p.name] || p.label)}</option>`).join("");
  $("#critic").checked = $("#provider").value !== "local";
  $("#provider").onchange = () => { $("#critic").checked = $("#provider").value !== "local"; };
  const fromLink = new URLSearchParams(location.search).get("code");
  if (fromLink) { saveCode(fromLink); history.replaceState(null, "", location.pathname + location.hash); }
  if (info.needs_code && !loadCode()) $("#codebox").hidden = false;
  $("#smeter").innerHTML += info.meters.map(m => `<option value="${m.key}">${esc(m.ar)}</option>`).join("");
  $("#mtable").innerHTML = `<table class="m"><tr><th>البحر</th><th>التفعيلات</th><th>مفتاح صفي الدين الحلي</th></tr>` +
    info.meters.map(m => `<tr><td class="mn"><b>${esc(m.ar)}</b></td><td>${esc(m.feet)}</td><td class="mn">${esc(m.miftah)}</td></tr>`).join("") + "</table>";
}

function feet(h) {
  return h.feet.map(f => f.errors
    ? `<span class="f e" title="جاءت ${esc(f.got)}">✗ ${esc(f.allowed.slice(0, 2).join(" / "))}</span>`
    : `<span class="f ${f.zihaf ? "z" : ""}">${esc(f.name)}</span>`).join("");
}

function poemHTML(scan, opts = {}) {
  const flags = opts.flags || [];
  const rh = scan.rhyme;
  const verses = scan.verses.map((v, i) => {
    const fl = flags[i] || {};
    const st = v.verse_ok ? ["ok", "✓"] : !v.ok ? ["bad", "✗"] : ["warn", "~"];
    const tags = v.errors.map(e => `<span class="e">${esc(e)}</span>`);
    if (rh && rh.per[i].length) tags.push(`<span class="w">القافية: ${esc(rh.per[i].join("، "))}</span>`);
    if (fl.blind === false && v.ok) tags.push(`<span class="w">⚑ لا يستقيم إلا بهذا الشكل: راجع الحركات</span>`);
    if (fl.original && fl.original.flagged) tags.push(`<span class="e">≈ قريب من بيت في المدوّنة</span>`);
    const cells = v.hemis.map(h => `<div><div class="h">${esc(h.text)}</div><div class="feet">${feet(h)}</div><div class="arudi">${esc(h.arudi)}</div></div>`).join("");
    return `<div class="verse">${cells}<div class="st ${st[0]}">${st[1]}</div>${tags.length ? `<div class="tags">${tags.join("")}</div>` : ""}</div>`;
  }).join("");
  const meta = `<b>${esc(scan.meter_ar)}${scan.form === "تام" ? "" : " " + esc(scan.form)}</b>` +
    (rh ? ` · الروي ${esc(rh.rawi_name)} ${esc(rh.vowel_name)}` : "") + `<br><span class="poem-font">${esc(scan.miftah)}</span>`;
  return `<div class="poem">${opts.title ? `<h2>${esc(opts.title)}</h2>` : ""}<p class="meta">${meta}</p>${verses}</div>`;
}

function steps() {
  const ul = $("#steps"); ul.innerHTML = "";
  let cur = null;
  return {
    start(text) { if (cur) cur.className = "done"; cur = document.createElement("li"); cur.className = "run"; cur.innerHTML = esc(text); ul.append(cur); return cur; },
    note(text) { if (cur) cur.insertAdjacentHTML("beforeend", ` <small>${esc(text)}</small>`); },
    end(ok = true) { if (cur) cur.className = ok ? "done" : "fail"; cur = null; },
  };
}

async function sse(url, body, on) {
  const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json", "X-Access-Code": loadCode()}, body: JSON.stringify(body)});
  if (r.status === 401) { $("#codebox").hidden = false; throw new Error("أدخل رمز الدخول الموجود في الرابط الذي وصلك، ثم أعد المحاولة."); }
  if (r.status === 429) throw new Error("وصل الموقع إلى الحد الأقصى من القصائد لهذه الساعة. أعد المحاولة لاحقًا.");
  if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  for (;;) {
    const {value, done} = await reader.read();
    if (done) break;
    buf += value;
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
      const ev = /^event: (.*)$/m.exec(chunk), data = /^data: (.*)$/m.exec(chunk);
      if (ev && data) on(ev[1], JSON.parse(data[1]));
    }
  }
}

$("#gen").onsubmit = async e => {
  e.preventDefault();
  const go = $("#go"); go.disabled = true;
  if ($("#code").value.trim()) saveCode($("#code").value.trim());
  const st = steps(), draft = $("#draft"), out = $("#result");
  out.innerHTML = ""; draft.hidden = true;
  let dl = null;
  try {
    await sse("api/generate", {request: $("#req").value, verses: +$("#verses").value || null, provider: $("#provider").value || null,
                                critic: $("#critic").checked, blind: $("#blind").checked}, (kind, d) => {
      if (kind === "request") st.start(`الطلب: ${d.meter_ar || "يختار النموذج البحر"} · ${d.rawi_name ? "الروي " + d.rawi_name : "يختار النموذج القافية"} · ${d.count} أبيات`), st.end();
      else if (kind === "download") { if (!dl) { st.start("تنزيل النموذج المحلي (مرة واحدة)"); dl = document.createElement("progress"); $("#steps").append(dl); }
                                     if (d.total) { dl.max = d.total; dl.value = d.done; } }
      else if (kind === "stage") st.start(d.label);
      else if (kind === "draft_text") { draft.hidden = false; draft.textContent = d.text; draft.scrollTop = draft.scrollHeight; }
      else if (kind === "scan") { st.note(`${d.scan.verses.filter(v => v.verse_ok).length}/${d.scan.verses.length} سليمة`); out.innerHTML = poemHTML(d.scan); }
      else if (kind === "repair_done") { st.note(`البيت ${d.verse + 1}: ${d.accepted ? "أُصلح" : "أُبقي"}`); out.innerHTML = poemHTML(d.scan); }
      else if (kind === "note") st.note(d.text);
      else if (kind === "error") { st.end(false); out.innerHTML = `<p class="err">${esc(d.message)}</p>`; }
      else if (kind === "done") { st.end(); draft.hidden = true; out.innerHTML = resultHTML(d); }
    });
  } catch (err) { st.end(false); out.innerHTML = `<p class="err">${esc(err.message)}</p>`; }
  go.disabled = false;
};

const LEGEND = `<p class="note legend"><span class="ok">✓</span> البيت سليم الوزن والقافية ·
  <span class="warn">~</span> الوزن سليم والقافية مختلفة · <span class="bad">✗</span> في البيت تفعيلة مكسورة ·
  ⚑ يستقيم الوزن بهذا الشكل فقط، فراجع الحركات · ≈ قريب من بيت في مدوّنة الشعر.<br>
  تحت كل شطر تفعيلاته: <span class="ok">الأخضر</span> تفعيلة سليمة، و<span class="warn">الكهرماني</span> زحاف جائز،
  و<span class="bad">الأحمر</span> مكسورة، وتحتها الكتابة العروضية للشطر.</p>`;

function resultHTML(r) {
  const s = r.stats, pct = x => Math.round(100 * x) + "%";
  let h = poemHTML(r.scan, {title: r.title, flags: r.flags});
  h += `<div class="stats"><div><b>${s.verse_ok}/${s.verses}</b>أبيات سليمة الوزن والقافية</div><div><b>${pct(s.rhyme_consistency)}</b>اتساق القافية</div>
    <div><b>${s.repairs_accepted}/${s.repairs_tried}</b>إصلاحات مقبولة</div><div><b>${s.blind_review}</b>للمراجعة ⚑</div>
    <div><b>${Math.round(r.timings.total)}s</b>${esc(r.provider)}</div></div>`;
  if (r.critic && r.critic.mean) h += `<div class="critic"><b>الناقد: ${r.critic.mean.toFixed(1)}/5</b> ${esc(r.critic.comment)}<ul>${r.critic.errors.map(e => `<li>${esc(e)}</li>`).join("")}</ul></div>`;
  h += LEGEND;
  return h;
}

$("#scanf").onsubmit = async e => {
  e.preventDefault();
  const out = $("#sresult");
  const r = await fetch("api/scan", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({text: $("#stext").value, meter: $("#smeter").value || null})});
  const d = await r.json();
  if (!r.ok) { out.innerHTML = `<p class="err">${esc(d.detail)}</p>`; return; }
  out.innerHTML = poemHTML(d) + `<p class="note">أقرب البحور: ${d.ranking.slice(0, 3).map(x => `${esc(x.ar)} (${x.cost})`).join(" · ")}</p>`;
};

init();
