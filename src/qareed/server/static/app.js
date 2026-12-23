// The page only renders. Every model call, scan and check runs in the Python server.
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const EXAMPLES = ["اكتب قصيدة عن حب الوطن على البحر الطويل", "اكتب أربعة أبيات عن الأم على البحر الوافر",
  "اكتب ستة أبيات في الحكمة على البحر البسيط بقافية الراء", "اكتب أبياتًا عن المطر على البحر الكامل",
  "اكتب قصيدة عن الصداقة على مجزوء الرمل"];

function show(v) {
  for (const s of document.querySelectorAll(".view")) s.hidden = s.id !== "v-" + v;
  for (const a of document.querySelectorAll("nav.tabs a")) a.toggleAttribute("aria-current", a.dataset.v === v) && a.setAttribute("aria-current", "page");
}
window.addEventListener("hashchange", () => show(location.hash.slice(1) || "compose"));

async function init() {
  show(location.hash.slice(1) || "compose");
  $("#chips").innerHTML = EXAMPLES.map(e => `<button type="button">${esc(e)}</button>`).join("");
  $("#chips").onclick = e => { if (e.target.tagName === "BUTTON") $("#req").value = e.target.textContent; };
  const info = await (await fetch("/api/info")).json();
  $("#model").textContent = info.label || "no model";
  $("#provider").innerHTML = info.providers.filter(p => p.ready && (p.name !== "mock" || p.name === info.provider))
    .map(p => `<option value="${p.name}" ${p.name === info.provider ? "selected" : ""}>${esc(p.label)}</option>`).join("");
  $("#critic").checked = info.provider !== "local";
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
  const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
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
  const st = steps(), draft = $("#draft"), out = $("#result");
  out.innerHTML = ""; draft.hidden = true;
  let dl = null;
  try {
    await sse("/api/generate", {request: $("#req").value, verses: +$("#verses").value || null, provider: $("#provider").value || null,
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

function resultHTML(r) {
  const s = r.stats, pct = x => Math.round(100 * x) + "%";
  let h = poemHTML(r.scan, {title: r.title, flags: r.flags});
  h += `<div class="stats"><div><b>${s.verse_ok}/${s.verses}</b>أبيات سليمة الوزن والقافية</div><div><b>${pct(s.rhyme_consistency)}</b>اتساق القافية</div>
    <div><b>${s.repairs_accepted}/${s.repairs_tried}</b>إصلاحات مقبولة</div><div><b>${s.blind_review}</b>للمراجعة ⚑</div>
    <div><b>${Math.round(r.timings.total)}s</b>${esc(r.provider)}</div></div>`;
  if (r.critic && r.critic.mean) h += `<div class="critic"><b>الناقد: ${r.critic.mean.toFixed(1)}/5</b> ${esc(r.critic.comment)}<ul>${r.critic.errors.map(e => `<li>${esc(e)}</li>`).join("")}</ul></div>`;
  h += `<p class="note" dir="ltr">Saved: ${esc(r.report)}</p>`;
  return h;
}

$("#scanf").onsubmit = async e => {
  e.preventDefault();
  const out = $("#sresult");
  const r = await fetch("/api/scan", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({text: $("#stext").value, meter: $("#smeter").value || null})});
  const d = await r.json();
  if (!r.ok) { out.innerHTML = `<p class="err">${esc(d.detail)}</p>`; return; }
  out.innerHTML = poemHTML(d) + `<p class="note">أقرب البحور: ${d.ranking.slice(0, 3).map(x => `${esc(x.ar)} (${x.cost})`).join(" · ")}</p>`;
};

init();
