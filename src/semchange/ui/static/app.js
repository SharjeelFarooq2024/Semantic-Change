"use strict";
const $ = (s, r = document) => r.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pct = (v, d = 2) => (v == null ? "–" : (v * 100).toFixed(d) + "%");
const num = (v, d = 4) => (v == null ? "–" : Number(v).toFixed(d));
const PALETTE = ["#2a9d8f", "#c2478f", "#6bbf3e", "#3b41c4", "#c06c3b", "#8a8f98", "#d4a72c", "#1e88e5"];

async function api(path, body) {
  const res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined);
  const data = await res.json().catch(() => ({ error: "Invalid server response" }));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}
const fail = (node, err) => { node.innerHTML = `<div class="card"><strong>Error:</strong> ${esc(err.message)}</div>`; };

/* ---------- charts (inline SVG) ---------- */
function hbars(rows, { min = 0, max = 1, fmt = (v) => pct(v, 1) } = {}) {
  const W = 640, L = 170, H = 26, P = 12, h = rows.length * H + 2 * P;
  const x = (v) => L + ((v - min) / (max - min)) * (W - L - 70);
  const bars = rows.map((r, i) => {
    const y = P + i * H, color = r.color || "#2a5bd7";
    const err = r.sd ? `<line x1="${x(r.value - r.sd)}" x2="${x(r.value + r.sd)}" y1="${y + 9}" y2="${y + 9}" stroke="currentColor"/>` : "";
    return `<text x="${L - 8}" y="${y + 13}" text-anchor="end">${esc(r.label)}</text>
      <rect x="${L}" y="${y + 2}" width="${Math.max(1, x(r.value) - L)}" height="14" rx="3" fill="${color}"/>${err}
      <text x="${x(r.value) + 6}" y="${y + 13}">${fmt(r.value)}</text>`;
  }).join("");
  return `<svg viewBox="0 0 ${W} ${h}" role="img"><line class="axis" x1="${L}" x2="${L}" y1="${P}" y2="${h - P}"/>${bars}</svg>`;
}
function stacked(periods, shares, keys) {
  const W = 720, H = 260, L = 40, B = 60, bw = (W - L) / periods.length;
  const color = (k) => PALETTE[keys.indexOf(k) % PALETTE.length];
  const cols = periods.map((p, i) => {
    let y = H - B;
    return Object.entries(shares[p] || {}).map(([k, v]) => {
      const h = v * (H - B - 10); y -= h;
      return `<rect x="${L + i * bw + 6}" y="${y}" width="${bw - 12}" height="${h}" fill="${color(k)}"><title>${esc(p)} · ${esc(k)}: ${pct(v, 1)}</title></rect>`;
    }).join("") + `<text transform="translate(${L + i * bw + bw / 2},${H - B + 14}) rotate(35)" font-size="10">${esc(p)}</text>`;
  }).join("");
  return `<svg viewBox="0 0 ${W} ${H}" role="img"><line class="axis" x1="${L}" x2="${W}" y1="${H - B}" y2="${H - B}"/>${cols}</svg>`;
}
const legend = (keys, prefix = "C") => `<div class="legend">${keys.map((k, i) => `<span><i class="sw" style="background:${PALETTE[i % PALETTE.length]}"></i>${prefix}${esc(k)}</span>`).join("")}</div>`;

/* ---------- tabs ---------- */
const loaded = {};
const loaders = { overview: loadOverview, senses: loadSenses, ablations: loadAblations, corpus: loadCorpus, studio: loadStudio };
function show(tab) {
  document.querySelectorAll("nav button").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === tab));
  if (!loaded[tab]) { loaded[tab] = true; loaders[tab]().catch((e) => fail($("#" + tab), e)); }
}
$("#tabs").addEventListener("click", (e) => e.target.dataset.tab && show(e.target.dataset.tab));
$("#theme").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme !== "dark";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("#theme").textContent = dark ? "Light mode" : "Dark mode";
});

/* ---------- overview ---------- */
async function loadOverview() {
  const d = await api("/api/overview");
  const card = (k, v, sub) => `<div class="card"><div class="k">${esc(k)}</div><div class="v">${v}</div><div class="muted">${esc(sub)}</div></div>`;
  const groupColor = { baseline: "#8a8f98", reference: "#c0392b", ablation: "#2a5bd7" };
  const systems = d.comparison.slice().sort((a, b) => a.official_f1_mean - b.official_f1_mean)
    .map((r) => ({ label: r.system, value: r.official_f1_mean, sd: r.official_f1_sd, color: groupColor[r.group] }));
  const words = Object.entries(d.per_word_f1).sort((a, b) => a[1] - b[1]).map(([w, v]) => ({ label: w, value: v }));
  $("#overview").innerHTML = `<h2>Three-task results</h2><p class="muted">${esc(d.scope)} The three scores use different protocols and are not a combined score.</p>
    <div class="cards">${card("1a · Sense discovery", pct(d.tasks["1a"].value), d.tasks["1a"].label)}
    ${card("1b · Change over time", num(d.tasks["1b"].value), d.tasks["1b"].label)}
    ${card("2 · Target-sense matching", pct(d.tasks["2"].value), d.tasks["2"].label)}
    ${card("2 · Mean over seeds", pct(d.seed_mean.mean) + " ± " + (d.seed_mean.sd * 100).toFixed(2), "seeds " + d.seed_mean.seeds.join(", "))}</div>
    <h3>Subtask 2: systems (official F1, mean ± SD over seeds)</h3>${hbars(systems, { min: 0.4, max: 0.8 })}
    <h3>Subtask 2: per-word F1 of the reference system (seed 42)</h3>${hbars(words, { min: 0.4, max: 1 })}`;
}

/* ---------- senses & change ---------- */
async function loadSenses() {
  const words = await api("/api/words");
  const sel = $("#sense-word");
  sel.innerHTML = words.map((w) => `<option>${esc(w)}</option>`).join("");
  const render = async () => {
    const body = $("#sense-body");
    try {
      const d = await api("/api/senses?word=" + encodeURIComponent(sel.value));
      const keys = [...new Set(Object.values(d.predicted_shares).flatMap((s) => Object.keys(s)))].sort((a, b) => a - b);
      const gkeys = [...new Set(Object.values(d.gold_shares).flatMap((s) => Object.keys(s)))].sort((a, b) => a - b);
      const rows = d.transitions.map((t) => `<tr><td>${esc(t.from)} → ${esc(t.to)}</td><td class="num">${num(t.gold_jsd)}</td><td class="num">${num(t.predicted_jsd)}</td><td>${t.eligible ? "yes" : "no (&lt;10 usages)"}</td></tr>`).join("");
      body.innerHTML = `<div class="cards"><div class="card"><div class="k">1a · B-cubed F1 (this word)</div><div class="v">${pct(d.bcubed.fcubed)}</div><div class="muted">precision ${pct(d.bcubed.precision)} · recall ${pct(d.bcubed.recall)}</div></div>
        <div class="card"><div class="k">Discovered senses</div><div class="v">${d.clusters}</div><div class="muted">${d.usages} usages · anonymous cluster ids</div></div></div>
        <h3>Predicted sense proportions by period</h3>${stacked(d.periods, d.predicted_shares, keys)}${legend(keys)}
        <h3>Gold sense proportions by period</h3>${stacked(d.periods, d.gold_shares, gkeys)}${legend(gkeys, "S")}
        <h3>Adjacent-period change (Jensen–Shannon, base 2)</h3>
        <table><thead><tr><th>Transition</th><th class="num">Gold</th><th class="num">Predicted</th><th>Counted in 1b</th></tr></thead><tbody>${rows}</tbody></table>`;
    } catch (e) { fail(body, e); }
  };
  sel.addEventListener("change", render);
  render();
}

/* ---------- ablations ---------- */
async function loadAblations() {
  const d = await api("/api/ablations");
  const rows = d.rows.map((r) => {
    const sig = r.diff_ci_low != null && (r.diff_ci_low > 0 || r.diff_ci_high < 0);
    return `<tr><td>${esc(r.system)}</td><td>${esc(r.group)}</td><td class="num">${num(r.official_f1_mean)}</td><td class="num">${num(r.official_f1_sd)}</td>
      <td class="num">${r.diff_vs_ref == null ? "–" : num(r.diff_vs_ref)}</td><td class="num">${r.diff_ci_low == null ? "–" : "[" + num(r.diff_ci_low, 3) + ", " + num(r.diff_ci_high, 3) + "]"}</td>
      <td>${sig ? '<span class="tag bad">CI excludes 0</span>' : ""}</td><td class="muted">${esc(r.note)}</td></tr>`;
  }).join("");
  $("#ablations").innerHTML = `<h2>Comparison systems and ablations</h2><p class="muted">Identical grouped splits, seeds 42/100/2026. Intervals are paired bootstraps over the ten words against the reference system; they do not capture retraining variance.</p>
    <table><thead><tr><th>System</th><th>Group</th><th class="num">Official F1</th><th class="num">SD</th><th class="num">Δ vs ref</th><th class="num">95% CI</th><th></th><th>What changes</th></tr></thead><tbody>${rows}</tbody></table>`;
}

/* ---------- corpus ---------- */
const view = { offset: 0, limit: 15 };
function highlighted(r) {
  return esc(r.text.slice(0, r.start)) + "<mark>" + esc(r.text.slice(r.start, r.end)) + "</mark>" + esc(r.text.slice(r.end));
}
async function loadCorpus() {
  const [words, overview] = await Promise.all([api("/api/words"), api("/api/overview")]);
  $("#f-word").innerHTML += words.map((w) => `<option>${esc(w)}</option>`).join("");
  const periods = ["1880-1883", "1888-1891", "1896-1899", "1904-1907", "1912-1915", "2006-2007", "2010-2011", "2014-2015", "2018-2019", "2022-2023"];
  $("#f-period").innerHTML += periods.map((p) => `<option>${p}</option>`).join("");
  void overview;
  const fetchRows = async () => {
    const q = new URLSearchParams({ word: $("#f-word").value, period: $("#f-period").value, outcome: $("#f-outcome").value, q: $("#f-q").value, offset: view.offset, limit: view.limit });
    try {
      const d = await api("/api/usages?" + q);
      $("#corpus-meta").textContent = `${d.total} usages · showing ${d.total ? d.offset + 1 : 0}–${Math.min(d.offset + view.limit, d.total)} · out-of-fold predictions (seed 42)`;
      $("#corpus-rows").innerHTML = d.rows.map((r) => {
        const bad = r.outcome.startsWith("false");
        return `<div class="usage"><span class="tag">${esc(r.word)}</span><span class="tag">${esc(r.period_label)}</span>
          <span class="tag">gold ${r.label}</span><span class="tag ${bad ? "bad" : "good"}">${esc(r.outcome.replace("_", " "))}</span><div>${highlighted(r)}</div></div>`;
      }).join("") || '<div class="muted">No matching usages.</div>';
      $("#prev").disabled = d.offset === 0; $("#next").disabled = d.offset + view.limit >= d.total;
    } catch (e) { fail($("#corpus-rows"), e); }
  };
  const reset = () => { view.offset = 0; fetchRows(); };
  ["f-word", "f-period", "f-outcome"].forEach((id) => $("#" + id).addEventListener("change", reset));
  $("#f-q").addEventListener("input", () => { clearTimeout(view.t); view.t = setTimeout(reset, 250); });
  $("#prev").addEventListener("click", () => { view.offset = Math.max(0, view.offset - view.limit); fetchRows(); });
  $("#next").addEventListener("click", () => { view.offset += view.limit; fetchRows(); });
  fetchRows();
}

/* ---------- studio ---------- */
async function loadStudio() {
  const [words, defs] = await Promise.all([api("/api/words"), api("/api/definitions")]);
  const sel = $("#s-word");
  sel.innerHTML = words.map((w) => `<option>${esc(w)}</option>`).join("");
  const showDef = () => { $("#s-def").textContent = "Defined sense: " + (defs[sel.value] || ""); };
  sel.addEventListener("change", showDef); showDef();
  let span = null;
  $("#s-mark").addEventListener("click", () => {
    const t = $("#s-text"), a = t.selectionStart, b = t.selectionEnd;
    if (a === b) { $("#s-target").textContent = "select the target word first"; return; }
    span = [a, b]; $("#s-target").textContent = t.value.slice(a, b);
  });
  $("#s-text").addEventListener("input", () => { span = null; $("#s-target").textContent = "none"; });
  $("#s-run").addEventListener("click", async () => {
    const out = $("#s-out"); out.hidden = false;
    if (!span) { out.textContent = "Select the target word in the sentence and press “Use selected text as target”."; return; }
    out.textContent = "Classifying… (the first request loads the encoder)";
    $("#s-run").disabled = true;
    try {
      const r = await api("/api/predict", { word: sel.value, text: $("#s-text").value, start: span[0], end: span[1] });
      out.innerHTML = `<div class="k muted">Prediction for “${esc(r.target)}”</div><div class="v">${esc(r.meaning)}</div>
        <div class="muted">score ${num(r.score)} · threshold ${num(r.threshold)} · label ${r.label}</div>
        ${r.training_match ? `<div class="tag bad">In-sample: this text matches training usage ${esc(r.training_match.sentence_id)} (similarity ${num(r.training_match.similarity, 2)}, gold label ${r.training_match.gold_label}). The live model was trained on it, so this is not a test of accuracy; see the Corpus tab for its out-of-fold prediction.</div>` : ""}`;
    } catch (e) { out.textContent = "Error: " + e.message; }
    $("#s-run").disabled = false;
  });
}

show("overview");
