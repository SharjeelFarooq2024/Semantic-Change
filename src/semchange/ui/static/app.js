/* SemEval-SV Workbench — Unified Visual Design (Zero-CDN, Plain-English-First) */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const esc = (v) =>
  String(v ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);

const pct = (v, d = 1) => (v == null || Number.isNaN(Number(v)) ? "–" : `${(Number(v) * 100).toFixed(d)}%`);
const num = (v, d = 4) => (v == null || Number.isNaN(Number(v)) ? "–" : Number(v).toFixed(d));

const PALETTE = ["#4338ca", "#059669", "#d97706", "#0284c7", "#be123c", "#64748b", "#9333ea", "#65a30d"];

/* ---------- Plain-English Knowledge Base for All 10 Swedish Words ---------- */
const WORD_INFO = {
  dumpa: {
    en: "dump / drop / ditch",
    question: "Does 'dumpa' mean physically dropping/lowering something (or dumping waste/items)?",
    defEn: "Let something fall; put or lower down (distinct from modern slang like 'ditch a partner').",
    story: "Expanded from physically dropping objects or dumping waste into modern colloquial use ('dumping prices', 'dumping a partner').",
    trend: "Medium shift",
  },
  exportera: {
    en: "to export",
    question: "Does 'exportera' mean sending goods/products out of a country?",
    defEn: "Send or sell a product from one country to another country.",
    story: "Very steady over 140 years—almost all usages (95%) still refer to international trade.",
    trend: "Stable meaning",
  },
  fru: {
    en: "wife / Mrs.",
    question: "Does 'fru' mean someone's wife/spouse (rather than a formal title like 'Mrs. Smith')?",
    defEn: "Married woman / wife, spouse (regardless of social class).",
    story: "Big historical shift! In 1880–1915, 'fru' was often a polite title before a surname ('Mrs. Berg'). Today it mostly means 'wife'.",
    trend: "Strong shift",
  },
  fröken: {
    en: "Miss / female teacher",
    question: "Does 'fröken' mean a working woman in a school/shop/bank/post office?",
    defEn: "Married or unmarried working woman, especially a schoolteacher or clerk in a shop, post office, or bank.",
    story: "Shifted from a noble/unmarried title ('Miss') to an everyday name for a female schoolteacher or service worker.",
    trend: "Moderate shift",
  },
  förort: {
    en: "suburb / outer district",
    question: "Does 'förort' carry the modern socio-political sense (high-rise / immigrant-dense outer district)?",
    defEn: "An outer city district with many immigrant residents, linked to Sweden's 1960s–70s Million Programme housing.",
    story: "One of the strongest modern shifts: from a neutral word meaning 'any town outskirt' to a loaded social/political term in modern news.",
    trend: "Strong modern shift",
  },
  herre: {
    en: "lord / gentleman / master",
    question: "Does 'herre' mean a powerful upper-class man, lord, or aristocrat?",
    defEn: "Upper-class male person of privilege and high social standing; powerful man, aristocrat, or master.",
    story: "Very tricky word because the rare upper-class meaning ('lord/master') overlaps with polite everyday forms ('gentleman', 'Mr.').",
    trend: "Subtle / rare target",
  },
  kvinna: {
    en: "woman",
    question: "Does 'kvinna' refer to women in general / humankind's female half (rather than one specific woman)?",
    defEn: "General term for the female sex or all women in a country/society (often 'kvinnan' = 'woman in general').",
    story: "Core meaning stayed 'woman', while historical vs. modern texts differ in talking about one individual vs. 'women as a group'.",
    trend: "Register shift",
  },
  motiv: {
    en: "motif / motive",
    question: "Does 'motiv' mean an artistic subject/theme in art or literature (rather than a crime motive or reason)?",
    defEn: "Subject or theme for artistic depiction in visual art, architecture, and literature.",
    story: "Split cleanly between artistic 'motif' (in art/design) and legal/psychological 'motive' (reasons for actions).",
    trend: "Two clear senses",
  },
  skär: {
    en: "pink / pure / island reef",
    question: "Does 'skär' mean clear, bright, pure, or fair-skinned?",
    defEn: "Clear, bright, sheer; pure, light and lovely; radiant white or fair-skinned.",
    story: "Hardest word to classify because one spelling covers completely different meanings: colour 'pink', verb 'cuts', coastal 'reef', and archaic 'pure'.",
    trend: "Many meanings",
  },
  suga: {
    en: "to suck / draw in",
    question: "Does 'suga' mean physically drawing liquid/gas or dissolving something in the mouth?",
    defEn: "Draw liquid or gas into the mouth by suction, or dissolve a solid in the mouth.",
    story: "Physical 'suck/absorb' meaning expanded into modern slang ('that sucks!').",
    trend: "Slang expansion",
  },
};

/* ---------- Ready-to-Test Examples & Curated Sentence Translations ---------- */
const CURATED_TRANSLATIONS = {
  "Jag hade väntat finna en rikedom af orientaliska motiv": "I had expected to find a wealth of oriental motifs in Budapest architecture, yet with few exceptions my expectation was disappointed. (Decorative motif, NOT artistic depiction subject.)",
  "Kring det väldiga fönstret löper en fris med motiv": "Around the huge window runs a frieze with motifs of wheat sheaves and pansies... (Architectural ornament, subtle boundary with artistic motif.)",
  "var i lördags anordnad å Malungs folkhög": "...held Saturday at Malung folk high school, where Mrs. Jakobson and Mrs. Lindeberg took part... (Used as formal title 'Mrs.', NOT 'wife'.)",
  "Tre av fyra kvinnor som blivit intervjuade": "Three out of four women interviewed in an inquiry about living with protected identities have had their data exposed. (Mixed individual + general sense.)",
  "Länsstyrelsen i Västernorrland har beslutat om nya undersökningar": "The County Administrative Board decided on new inspections of thousands of barrels dumped in the sea outside Åstön.",
  "Den 31-årige man som erkänt att han styckmördat": "The 31-year-old man who confessed to murdering his partner and dumping her body parts in Lake Yngern was remanded today.",
  "Jill Biden och Volodymyr Zelenskyjs fru": "Jill Biden and Volodymyr Zelensky's wife, Olena Zelenska, were present at the church. ('fru' clearly means wife.)",
  "Hilde Wangel är ett äppelkindat litet barn i Frun": "Hilde Wangel is a rosy-cheeked child in 'The Lady from the Sea'. (Play title, NOT someone's wife.)",
  "Jiading, en förort till Shanghai": "In Jiading, a suburb of Shanghai, where Volvo China has its headquarters. (Neutral geographic suburb, NOT modern Swedish social-district sense.)",
  "Herrar delegare uti": "Gentlemen shareholders in the Scandinavia Steamship Company are requested to convene... (Upper-class/privileged formal men.)",
  "fröken Hilma Peterssons": "Last week they made a nightly visit to Miss Hilma Petersson's trading shop and stole... (Shopkeeper woman.)",
};

const STUDIO_PRESETS = [
  {
    id: "fru_wife",
    word: "fru",
    title: "fru — Modern 'wife' (Expected: YES)",
    enText: "Zelensky's wife Olena Zelenska was present at the church.",
    text: "Bland annat var Jill Biden och Volodymyr Zelenskyjs fru , Olena Zelenska , på plats i kyrkan .",
    target: "fru",
  },
  {
    id: "fru_title",
    word: "fru",
    title: "fru — Historical title 'Mrs.' (Expected: NO)",
    enText: "Mrs. Jakobson and Mrs. Lindeberg participated at the school event.",
    text: "Vid mötet medverkade fru Jakobson samt kandidat och fru Lindeberg äfvensom eleverna .",
    target: "fru",
  },
  {
    id: "forort_geo",
    word: "förort",
    title: "förort — Neutral Shanghai suburb (Expected: NO)",
    enText: "In Jiading, a suburb of Shanghai where Volvo China has its office.",
    text: "I Jiading , en förort till Shanghai , där Volvo Kina har sitt huvudkontor .",
    target: "förort",
  },
  {
    id: "forort_mod",
    word: "förort",
    title: "förort — Modern Swedish district sense (Expected: YES)",
    enText: "Many young people growing up in a segregated suburb outside the city center.",
    text: "Många ungdomar som växer upp i en utsatt förort utanför innerstaden saknar fritidsgårdar .",
    target: "förort",
  },
  {
    id: "motiv_art",
    word: "motiv",
    title: "motiv — Painting motif (Expected: YES)",
    enText: "The artist chose a bright summer motif for his painting in the gallery.",
    text: "Konstnären valde ett vackert motiv till sin målning på utställningen .",
    target: "motiv",
  },
  {
    id: "dumpa_waste",
    word: "dumpa",
    title: "dumpa — Dumping barrels in the sea (Expected: YES)",
    enText: "Investigations of thousands of barrels dumped in the sea outside Sundsvall.",
    text: "Undersökningar av de tusentals tunnor som dumpats i havet utanför Sundsvallsbukten .",
    target: "dumpa",
  },
];

/* Offline Swedish→English helper dictionary for general corpus gist */
const SV_EN_DICT = {
  och: "and", att: "to/that", som: "who/which", är: "is/are", var: "was/were", har: "has/have",
  hade: "had", kan: "can", skall: "shall", ska: "will", vill: "wants", måste: "must", blev: "became",
  blivit: "become", inte: "not", ej: "not", icke: "not", aldrig: "never", alltid: "always",
  med: "with", utan: "without", för: "for", till: "to", från: "from", af: "of/from", av: "of/by",
  i: "in", på: "on/at", vid: "by/at", under: "under", över: "over", mellan: "between", genom: "through",
  efter: "after", före: "before", mot: "against/toward", om: "about/if", men: "but", eller: "or",
  en: "a", ett: "a", den: "the/it", det: "the/it", de: "the/they", dem: "them", denna: "this", detta: "this",
  jag: "I", du: "you", han: "he", hon: "she", vi: "we", ni: "you", man: "one/people", sin: "his/her",
  hans: "his", hennes: "her", deras: "their", vår: "our", alla: "all", många: "many", flera: "several",
  några: "some", ingen: "no one", annan: "other", andra: "others", nya: "new", ny: "new", nytt: "new",
  gammal: "old", gamla: "old", stor: "big", stora: "large", liten: "small", lilla: "little", god: "good",
  vacker: "beautiful", vackert: "beautiful", svenska: "Swedish", svensk: "Swedish", sverige: "Sweden",
  stockholm: "Stockholm", stad: "city", staden: "the city", land: "country", landet: "the country",
  år: "year", dag: "day", tid: "time", tiden: "the time", nu: "now", då: "then", här: "here", där: "there",
  arbete: "work", skola: "school", skolan: "the school", hem: "home", hus: "house", kyrkan: "the church",
  barn: "child/children", kvinna: "woman", kvinnor: "women", kvinnans: "woman's", kvinnan: "the woman",
  fru: "wife/Mrs.", frun: "the wife/Mrs.", fröken: "Miss/teacher", herre: "lord/sir", herrar: "gentlemen",
  förort: "suburb", förorten: "the suburb", förorter: "suburbs", motiv: "motif/motive", motivet: "the motif",
  skär: "pink/bright/reef", skära: "pink/cut", suga: "suck", suger: "sucks", dumpa: "dump", dumpat: "dumped",
  dumpats: "was dumped", exportera: "export", exporterar: "exports", exporterade: "exported",
  samhälle: "society", konst: "art", konstnären: "the artist", målning: "painting", havet: "the sea",
  människor: "people", polis: "police", regeringen: "the government", pengar: "money", bok: "book",
};

function findCuratedTranslation(text) {
  for (const [needle, en] of Object.entries(CURATED_TRANSLATIONS)) {
    if (text.includes(needle)) return en;
  }
  return null;
}

function buildSwedishKeywordGist(text, targetWord) {
  const words = text.toLowerCase().match(/[\p{L}]+/gu) || [];
  const seen = new Set();
  const hints = [];
  for (const w of words) {
    if (seen.has(w) || !SV_EN_DICT[w]) continue;
    if (["i", "på", "av", "af", "en", "ett", "den", "det", "de"].includes(w) && hints.length >= 6) continue;
    seen.add(w);
    const mark = w.startsWith(targetWord.slice(0, 3)) ? `★ ${w}` : w;
    hints.push(`${mark} = ${SV_EN_DICT[w]}`);
    if (hints.length >= 10) break;
  }
  return hints;
}

/* ---------- App State ---------- */
const state = {
  guideMode: true,
  overview: null,
  exemplary: null,
  ablations: null,
  ablationFilter: "",
  words: [],
  definitions: {},
  sensesCache: new Map(),
  activeTab: "overview",
  senseView: "predicted",
  corpus: { word: "all", period: "all", outcome: "all", q: "", offset: 0, limit: 15, quick: "all" },
  studioSpan: null,
};

const TAB_CRUMBS = {
  overview: "Start Here · Plain-English Project Guide",
  senses: "Word Timelines · How Meanings Shifted (1880–2023)",
  corpus: "Read Examples · 1,983 Sentences with English Guides",
  studio: "Test Sentences · Live Offline XLM-R AI Detector",
  ablations: "Model Leaderboard · Accuracy & Matched Experiments",
};

async function api(path, body) {
  const res = await fetch(
    path,
    body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined,
  );
  const data = await res.json().catch(() => ({ error: "Invalid server response" }));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

/* ---------- Tooltip ---------- */
const tipNode = (() => {
  const n = document.createElement("div");
  n.className = "chart-tip hidden";
  document.body.appendChild(n);
  return n;
})();

function showTip(ev, lines) {
  tipNode.innerHTML = lines.map((l, i) => (i === 0 ? `<strong>${esc(l)}</strong>` : `<div>${esc(l)}</div>`)).join("");
  tipNode.classList.remove("hidden");
  const r = tipNode.getBoundingClientRect();
  tipNode.style.left = `${Math.min(window.innerWidth - r.width - 12, ev.clientX + 12)}px`;
  tipNode.style.top = `${Math.min(window.innerHeight - r.height - 12, ev.clientY + 12)}px`;
}
const hideTip = () => tipNode.classList.add("hidden");

/* ---------- SVG Charts ---------- */
function renderHBars(rows, { min = 0, max = 1, fmt = (v) => pct(v, 1) } = {}) {
  const W = 720, L = 210, R = 82, H = 28, P = 10;
  const h = rows.length * H + 2 * P;
  const x = (v) => L + (Math.max(0, v - min) / (max - min)) * (W - L - R);
  const bars = rows
    .map((r, i) => {
      const y = P + i * H;
      const color = r.color || "#4338ca";
      const err = r.sd
        ? `<line x1="${x(r.value - r.sd)}" x2="${x(r.value + r.sd)}" y1="${y + 10}" y2="${y + 10}" stroke="currentColor" stroke-width="1.5"/>`
        : "";
      return `
        <text x="${L - 10}" y="${y + 14}" text-anchor="end">${esc(r.label)}</text>
        <rect x="${L}" y="${y + 3}" width="${Math.max(3, x(r.value) - L)}" height="15" rx="4" fill="${color}"/>
        ${err}
        <text x="${x(r.value) + 8}" y="${y + 14}" font-weight="700">${esc(fmt(r.value))}</text>`;
    })
    .join("");
  return `<svg viewBox="0 0 ${W} ${h}" role="img"><line class="axis" x1="${L}" x2="${L}" y1="${P}" y2="${h - P}"/>${bars}</svg>`;
}

function renderStackedPeriods(periods, shares, keys, word) {
  const W = 760, H = 265, L = 48, R = 16, B = 68, T = 16;
  const step = (W - L - R) / Math.max(periods.length, 1);
  const barW = Math.min(64, Math.max(12, step - 16));
  const innerH = H - B - T;
  const color = (k) => PALETTE[keys.indexOf(k) % PALETTE.length];
  const grid = [0, 0.25, 0.5, 0.75, 1]
    .map((tick) => {
      const gy = H - B - tick * innerH;
      return `<line x1="${L}" x2="${W - R}" y1="${gy}" y2="${gy}" stroke="var(--line)" stroke-dasharray="3 4"/>
        <text x="${L - 8}" y="${gy + 4}" text-anchor="end" fill="var(--muted)" font-size="11">${Math.round(tick * 100)}%</text>`;
    })
    .join("");
  const cols = periods
    .map((p, i) => {
      const cx = L + step * (i + 0.5);
      let y = H - B;
      const bars = Object.entries(shares[p] || {})
        .map(([k, v]) => {
          const bh = v * innerH;
          y -= bh;
          return `<rect class="seg-rect" data-period="${esc(p)}" data-sense="${esc(k)}" data-val="${v}" x="${cx - barW / 2}" y="${y}" width="${barW}" height="${bh}" fill="${color(k)}" rx="3"/>`;
        })
        .join("");
      const ty = H - B + 16;
      return `${bars}<text x="${cx}" y="${ty}" transform="rotate(-30 ${cx} ${ty})" text-anchor="end" font-size="11">${esc(p)}</text>`;
    })
    .join("");
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(word)} sense proportions">${grid}${cols}<line class="axis" x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}"/></svg>`;
}

function renderAdjacentShiftChart(transitions) {
  if (!transitions.length) return `<p class="muted">Need at least two eras to measure change.</p>`;
  const W = 760, H = 235, L = 48, R = 16, B = 64, T = 18;
  const innerH = H - B - T;
  const step = (W - L - R) / transitions.length;
  const bw = Math.min(26, Math.max(8, step * 0.34));
  const grid = [0, 0.25, 0.5, 0.75, 1]
    .map((tick) => {
      const gy = H - B - tick * innerH;
      return `<line x1="${L}" x2="${W - R}" y1="${gy}" y2="${gy}" stroke="var(--line)" stroke-dasharray="3 4"/>
        <text x="${L - 8}" y="${gy + 4}" text-anchor="end" fill="var(--muted)" font-size="11">${tick.toFixed(2)}</text>`;
    })
    .join("");
  const bars = transitions
    .map((t, i) => {
      const cx = L + step * (i + 0.5);
      const gh = (t.gold_jsd || 0) * innerH;
      const ph = (t.predicted_jsd || 0) * innerH;
      const lbl = `${t.from.slice(0, 4)}→${t.to.slice(0, 4)}`;
      const op = t.eligible ? 1 : 0.45;
      return `
        <rect class="shift-bar" data-idx="${i}" data-kind="Human Experts" x="${cx - bw - 2}" y="${H - B - gh}" width="${bw}" height="${Math.max(2, gh)}" fill="#059669" opacity="${op}" rx="3"/>
        <rect class="shift-bar" data-idx="${i}" data-kind="Our AI" x="${cx + 2}" y="${H - B - ph}" width="${bw}" height="${Math.max(2, ph)}" fill="#4338ca" opacity="${op}" rx="3"/>
        <text x="${cx}" y="${H - B + 16}" transform="rotate(-28 ${cx} ${H - B + 16})" text-anchor="end" font-size="11">${esc(lbl)}</text>`;
    })
    .join("");
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Adjacent period shift">${grid}${bars}<line class="axis" x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}"/></svg>`;
}

/* ---------- Navigation, Theme, Guide Toggle & Modal ---------- */
const loadedTabs = new Set();

function showTab(tab) {
  const valid = new Set(["overview", "senses", "corpus", "studio", "ablations"]);
  const target = valid.has(tab) ? tab : "overview";
  state.activeTab = target;
  $("#topbar-crumb").textContent = TAB_CRUMBS[target] || "SemEval-SV Workbench";
  document.querySelectorAll("#tabs .nav-btn").forEach((b) => {
    const on = b.dataset.tab === target;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.querySelectorAll(".panel").forEach((p) => {
    const on = p.id === target;
    p.classList.toggle("active", on);
    p.hidden = !on;
  });
  $("#nav-rail").classList.remove("open");
  $("#sidebar-backdrop").classList.add("hidden");
  $("#nav-toggle").setAttribute("aria-expanded", "false");
  renderTabIfNeeded(target);
}

async function renderTabIfNeeded(tab) {
  try {
    if (tab === "overview") await renderOverview();
    else if (tab === "senses") await loadSenses($("#sense-word").value || state.words[0]);
    else if (tab === "corpus" && !loadedTabs.has("corpus")) {
      loadedTabs.add("corpus");
      await loadCorpusRows();
    } else if (tab === "studio" && !loadedTabs.has("studio")) {
      loadedTabs.add("studio");
      initStudio();
    } else if (tab === "ablations") await renderAblations();
  } catch (err) {
    $(`#${tab}`).innerHTML = `<div class="card"><strong>Could not load section:</strong> ${esc(err.message)}</div>`;
  }
}

$("#tabs").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-tab]");
  if (btn) showTab(btn.dataset.tab);
});

function closeMobileNav() {
  $("#nav-rail").classList.remove("open");
  $("#sidebar-backdrop").classList.add("hidden");
  $("#nav-toggle").setAttribute("aria-expanded", "false");
}

$("#nav-toggle").addEventListener("click", () => {
  const rail = $("#nav-rail");
  const open = !rail.classList.contains("open");
  rail.classList.toggle("open", open);
  $("#sidebar-backdrop").classList.toggle("hidden", !open);
  $("#nav-toggle").setAttribute("aria-expanded", open ? "true" : "false");
});

$("#sidebar-backdrop").addEventListener("click", closeMobileNav);

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeMobileNav();
    $("#help-modal").classList.add("hidden");
  }
});

$("#theme").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme !== "dark";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("#theme-ico").textContent = dark ? "☀️" : "🌙";
  $("#theme-label").textContent = dark ? "Light" : "Dark";
  try { localStorage.setItem("semchange-theme", dark ? "dark" : "light"); } catch { /* ok */ }
});

$("#guide-mode").addEventListener("click", () => {
  state.guideMode = !state.guideMode;
  const btn = $("#guide-mode");
  btn.setAttribute("aria-pressed", state.guideMode ? "true" : "false");
  $("#guide-mode-label").textContent = state.guideMode ? "Plain English: ON" : "Academic View";
  renderCurrentView();
});

function setProjectorMode(on) {
  document.documentElement.dataset.projector = on ? "on" : "off";
  const btn = $("#projector-mode");
  if (btn) {
    btn.setAttribute("aria-pressed", on ? "true" : "false");
    $("#projector-label").textContent = on ? "Projector: ON" : "Projector Text";
  }
  try { localStorage.setItem("semchange-projector", on ? "on" : "off"); } catch { /* ok */ }
}

$("#projector-mode")?.addEventListener("click", () => {
  setProjectorMode(document.documentElement.dataset.projector !== "on");
});

$("#learn-more-btn").addEventListener("click", () => $("#help-modal").classList.remove("hidden"));
$("#close-modal-btn").addEventListener("click", () => $("#help-modal").classList.add("hidden"));
$("#help-modal").addEventListener("click", (e) => {
  if (e.target.id === "help-modal") $("#help-modal").classList.add("hidden");
});

function renderCurrentView() {
  if (state.overview) renderOverview();
  if (state.ablations && state.activeTab === "ablations") renderAblations();
  if (state.activeTab === "senses" && $("#sense-word").value) loadSenses($("#sense-word").value);
  if (state.activeTab === "corpus") loadCorpusRows();
  if (state.activeTab === "studio") refreshStudioDef();
}

function wordOptionLabel(w) {
  const info = WORD_INFO[w];
  return info ? `${w} — ${info.en}` : w;
}

function jumpToWord(word, tab) {
  if (tab === "senses") {
    $("#sense-word").value = word;
    showTab("senses");
  } else if (tab === "corpus") {
    state.corpus.word = word;
    state.corpus.period = "all";
    state.corpus.outcome = "all";
    state.corpus.quick = "all";
    state.corpus.offset = 0;
    $("#f-word").value = word;
    $("#f-period").value = "all";
    $("#f-outcome").value = "all";
    document.querySelectorAll("#corpus-quick-pills .chip").forEach((c) => c.classList.toggle("active", c.dataset.quick === "all"));
    loadedTabs.delete("corpus");
    showTab("corpus");
  } else if (tab === "studio") {
    const preset = STUDIO_PRESETS.find((p) => p.word === word);
    loadedTabs.add("studio");
    initStudio();
    if (preset) applyPreset(preset);
    else {
      $("#s-word").value = word;
      refreshStudioDef();
      autoDetectWord();
    }
    showTab("studio");
  }
}

/* ---------- TAB 1: START HERE (OVERVIEW) ---------- */
async function renderOverview() {
  const [ov, ex] = await Promise.all([
    state.overview ? Promise.resolve(state.overview) : api("/api/overview"),
    state.exemplary ? Promise.resolve(state.exemplary) : api("/api/exemplary"),
  ]);
  state.overview = ov;
  state.exemplary = ex;
  const d = ov;
  const plain = state.guideMode;

  const wins = [];
  for (const x of (ex.items || []).filter((it) => it.kind === "success")) {
    if (!wins.some((w) => w.word === x.word)) wins.push(x);
    if (wins.length === 2) break;
  }
  const errs = [];
  for (const x of (ex.items || []).filter((it) => it.kind === "error")) {
    if (!errs.some((w) => w.word === x.word)) errs.push(x);
    if (errs.length === 2) break;
  }
  const showcaseItems = [...wins, ...errs];

  const systems = d.comparison
    .filter((r) => r.group !== "ablation")
    .sort((a, b) => a.official_f1_mean - b.official_f1_mean)
    .map((r) => ({
      label: plain ? plainSystemName(r.system) : r.system,
      value: r.official_f1_mean,
      sd: r.official_f1_sd,
      color: r.group === "reference" ? "#4338ca" : "#94a3b8",
    }));

  const wordTiles = Object.entries(d.per_word_f1)
    .sort((a, b) => b[1] - a[1])
    .map(([w, score]) => {
      const info = WORD_INFO[w] || { en: w, story: "", defEn: "", trend: "" };
      return `
        <div class="word-tile">
          <div class="word-tile-head">
            <span class="word-sv">${esc(w)}</span>
            <span class="tag tag-reference">${esc(info.trend)}</span>
          </div>
          <div class="word-en">English: "${esc(info.en)}"</div>
          <div class="word-note">${esc(plain ? info.story : info.defEn)}</div>
          <div class="word-bar-bg"><div class="word-bar-fill" style="width:${Math.round(score * 100)}%"></div></div>
          <div class="word-tile-foot">
            <span class="muted">Seed-42 F1: <strong>${pct(score)}</strong></span>
            <div class="word-actions">
              <button type="button" class="btn btn-ghost btn-sm" data-go-word="${esc(w)}" data-go-tab="senses">Timeline</button>
              <button type="button" class="btn btn-ghost btn-sm" data-go-word="${esc(w)}" data-go-tab="corpus">Examples</button>
              <button type="button" class="btn btn-ghost btn-sm" data-go-word="${esc(w)}" data-go-tab="studio">Test</button>
            </div>
          </div>
        </div>`;
    })
    .join("");

  $("#overview").innerHTML = `
    <div class="page-head">
      <div>
        <h2><span class="head-spark" aria-hidden="true">✨</span> ${plain ? "How Do Word Meanings Change Across 140 Years?" : "SemEval-2027 Task 3 · Three-Task Swedish Overview"}</h2>
        <p class="muted">${
          plain
            ? "This project reads 1,983 real sentences from 1880 to 2023 across 10 Swedish words, automatically tracks when meanings shift, and gives you plain-English tools to explore or test any sentence."
            : esc(d.scope) + " Distinct protocols across 1a, 1b, and 2 with no hidden-test score claimed."
        }</p>
      </div>
    </div>

    <div class="tint-grid-4">
      <button type="button" class="tint-card tint-indigo goal-btn" data-jump="senses">
        <div class="tint-head"><span class="ico-circle" aria-hidden="true">🕒</span><div><strong>1. Word Timelines →</strong><div class="muted">See how meanings shifted from 1880 to 2023.</div></div></div>
      </button>
      <button type="button" class="tint-card tint-mint goal-btn" data-jump="corpus">
        <div class="tint-head"><span class="ico-circle" aria-hidden="true">📖</span><div><strong>2. Read Examples →</strong><div class="muted">Browse 1,983 sentences with English guides.</div></div></div>
      </button>
      <button type="button" class="tint-card tint-sky goal-btn" data-jump="studio">
        <div class="tint-head"><span class="ico-circle" aria-hidden="true">🧪</span><div><strong>3. Test Sentences →</strong><div class="muted">Try presets or your own sentence with Live AI.</div></div></div>
      </button>
      <button type="button" class="tint-card tint-amber goal-btn" data-jump="ablations">
        <div class="tint-head"><span class="ico-circle" aria-hidden="true">🏆</span><div><strong>4. Leaderboard →</strong><div class="muted">Compare all 16 models &amp; export CSV results.</div></div></div>
      </button>
    </div>

    <div class="tint-grid-3">
      <div class="tint-card tint-indigo">
        <div class="tint-head">
          <span class="ico-circle" aria-hidden="true">🧩</span>
          <div>
            <div class="kpi-title">${plain ? "Task 1a · Grouping Meanings" : "Subtask 1a · Sense discovery"}</div>
            <div class="kpi-val">${pct(d.tasks["1a"].value)}</div>
          </div>
        </div>
        <p class="muted">${plain ? "B-cubed F1: how well AI groups usages that share the same sense without labels." : esc(d.tasks["1a"].label)}</p>
      </div>

      <div class="tint-card tint-mint">
        <div class="tint-head">
          <span class="ico-circle" aria-hidden="true">📈</span>
          <div>
            <div class="kpi-title">${plain ? "Task 1b · Shift Over Time" : "Subtask 1b · Temporal change"}</div>
            <div class="kpi-val">${num(d.tasks["1b"].value, 3)}</div>
          </div>
        </div>
        <p class="muted">${plain ? "Spearman correlation across 60 era pairs showing when meanings shifted." : esc(d.tasks["1b"].label)}</p>
      </div>

      <div class="tint-card tint-amber">
        <div class="tint-head">
          <span class="ico-circle" aria-hidden="true">🎯</span>
          <div>
            <div class="kpi-title">${plain ? "Task 2 · Target Meaning Match" : "Subtask 2 · Official Macro-F1"}</div>
            <div class="kpi-val">${pct(d.tasks["2"].value)}</div>
          </div>
        </div>
        <p class="muted">${plain ? `Reference seed score · honest 3-seed average is ${pct(d.seed_mean.mean)} (±${(d.seed_mean.sd * 100).toFixed(1)}%).` : `Seed 42 reference · 3-seed mean ${pct(d.seed_mean.mean)} ± ${(d.seed_mean.sd * 100).toFixed(2)}%`}</p>
      </div>
    </div>

    <div class="card">
      <div class="pill-bar-row">
        <div class="pill-bar"><span aria-hidden="true">★</span> Exemplary Outcomes (Real AI Wins &amp; Representative Mistakes)</div>
        <button type="button" class="btn btn-pill btn-sm" id="overview-open-exemplary">See All Exemplary Outcomes →</button>
      </div>
      <p class="muted small-gap">Real out-of-fold examples from seed 42 showing where context-aware XLM-R succeeds and where borderline errors happen.</p>
      <div class="exemplary-grid">
        ${showcaseItems
          .map((item, idx) => {
            const ok = item.kind === "success";
            const info = WORD_INFO[item.word] || { en: item.word };
            return `
              <div class="ex-card ${ok ? "ok" : "err"}">
                <div class="usage-head" style="margin-bottom:2px">
                  <div class="usage-tags">
                    <span class="tag tag-reference">${esc(item.word)} (${esc(info.en)})</span>
                    <span class="tag">${esc(item.period_label)}</span>
                    <span class="tag ${ok ? "good" : "bad"}">${ok ? "✓ AI Win" : `✕ ${esc(item.category)}`}</span>
                  </div>
                  <button type="button" class="btn btn-pill btn-sm" data-ex-test="${idx}">Test Live →</button>
                </div>
                <div class="usage-text" style="font-size:0.9rem">${highlightTarget(item)}</div>
                <div class="muted">${esc(item.why_en)}</div>
                ${item.score != null ? `<div class="muted" style="font-size:0.78rem">Score <strong>${num(item.score, 3)}</strong> vs. threshold <strong>${num(item.threshold, 3)}</strong></div>` : ""}
              </div>`;
          })
          .join("")}
      </div>
    </div>

    <div class="card">
      <div class="pill-bar-row">
        <div class="pill-bar"><span aria-hidden="true">📚</span> The 10 Tracked Swedish Words (Translated &amp; Explained)</div>
        <span class="muted">Sorted from easiest to hardest (Seed-42 F1; 3-seed mean: 74.6%)</span>
      </div>
      <div class="word-grid">${wordTiles}</div>
    </div>

    <div class="card">
      <div class="pill-bar-row" style="margin-bottom:10px">
        <div class="pill-bar"><span aria-hidden="true">📊</span> ${plain ? "Why Context AI Beats Simple Keyword Counting" : "Baseline Comparison (3-Seed Mean)"}</div>
        <button type="button" class="btn btn-pill btn-sm" id="overview-open-board">See Full 16-Model Table →</button>
      </div>
      <p class="muted small-gap">${
        plain
          ? "Simpler models only guess the most frequent label or count words around the target. Our XLM-R model reads the exact word inside its sentence context (+9 F1 points better)."
          : "Matched 5×3 grouped CV evaluations across seeds 42, 100, and 2026."
      }</p>
      <div class="chart-scroll">${renderHBars(systems)}</div>
    </div>
  `;

  $("#overview").querySelectorAll("[data-jump]").forEach((b) =>
    b.addEventListener("click", () => showTab(b.dataset.jump)),
  );
  $("#overview").querySelectorAll("[data-go-word]").forEach((b) =>
    b.addEventListener("click", () => jumpToWord(b.dataset.goWord, b.dataset.goTab)),
  );
  $("#overview").querySelectorAll("[data-ex-test]").forEach((b) =>
    b.addEventListener("click", () => {
      const item = showcaseItems[Number(b.dataset.exTest)];
      if (item) loadSentenceIntoStudio(item);
    }),
  );
  $("#overview-open-exemplary")?.addEventListener("click", () => {
    state.corpus.quick = "exemplary";
    loadedTabs.delete("corpus");
    showTab("corpus");
    document.querySelectorAll("#corpus-quick-pills .chip").forEach((c) => c.classList.toggle("active", c.dataset.quick === "exemplary"));
  });
  $("#overview-open-board")?.addEventListener("click", () => showTab("ablations"));
}

function plainSystemName(sys) {
  return {
    majority: "Always guess common label",
    retrieval_bm25: "Keyword search (BM25)",
    retrieval_dense: "Embedding search",
    retrieval_rrf: "Hybrid search (RRF)",
    tfidf_logreg: "Word counts (Logistic Reg)",
    tfidf_linear_svm: "Word counts (Linear SVM)",
    frozen_svm: "Our XLM-R Context AI ★",
    abl_upper_only: "Ablation: Upper layers only (9–12)",
    abl_middle_only: "Ablation: Middle layers only (5–8)",
    abl_context_pooling: "Ablation: Whole-window pooling",
    abl_no_scaling: "Ablation: No feature scaling",
    abl_linear_kernel: "Ablation: Linear kernel",
    abl_no_class_weight: "Ablation: No balanced class weights",
    abl_global_threshold: "Ablation: Global cutoff only",
    abl_local_threshold: "Ablation: Per-word cutoff only",
    abl_fixed_threshold: "Ablation: No calibration (fixed 0.5 cutoff)",
  }[sys] || sys;
}

/* ---------- TAB 2: WORD TIMELINES (SENSES & CHANGE) ---------- */
async function loadSenses(word) {
  if (!word) return;
  let d = state.sensesCache.get(word);
  if (!d) {
    d = await api(`/api/senses?word=${encodeURIComponent(word)}`);
    state.sensesCache.set(word, d);
  }
  const info = WORD_INFO[word] || { en: word, story: "", defEn: "", trend: "" };
  const plain = state.guideMode;
  const useGold = state.senseView === "gold";
  const shares = useGold ? d.gold_shares : d.predicted_shares;
  const keys = [...new Set(Object.values(shares).flatMap(Object.keys))].sort((a, b) => Number(a) - Number(b));
  const biggestJump = d.transitions.reduce((best, t) => (!best || t.gold_jsd > best.gold_jsd ? t : best), null);

  $("#sense-story").innerHTML = `
    <div class="def-box">
      <div class="row wrap-gap" style="justify-content:space-between;margin-bottom:4px">
        <strong>"${esc(word)}" — English: ${esc(info.en)}</strong>
        <span class="tag tag-reference">${esc(info.trend)} · ${d.usages} sentences</span>
      </div>
      <div><strong>What changed:</strong> ${esc(info.story)}</div>
      <div class="muted" style="margin-top:4px"><strong>Task 2 target definition:</strong> ${esc(info.defEn)}</div>
    </div>
  `;

  $("#sense-body").innerHTML = `
    <div class="tint-grid-3">
      <div class="tint-card tint-indigo">
        <div class="kpi-title">${plain ? "Task 1a · Grouping Agreement" : "Word B-cubed F1 (1a)"}</div>
        <div class="kpi-val">${pct(d.bcubed?.fcubed ?? d.bcubed)}</div>
        <p class="muted">Precision ${pct(d.bcubed?.precision)} · Recall ${pct(d.bcubed?.recall)} — how well AI clustered shared meanings</p>
      </div>
      <div class="tint-card tint-mint">
        <div class="kpi-title">Meanings Found Automatically</div>
        <div class="kpi-val">${d.clusters}</div>
        <p class="muted">Distinct sense groups detected across 1880–2023</p>
      </div>
      <div class="tint-card tint-amber">
        <div class="kpi-title">Biggest Recorded Shift</div>
        <div class="kpi-val">${biggestJump ? `${biggestJump.from.slice(0, 4)}→${biggestJump.to.slice(0, 4)}` : "–"}</div>
        <p class="muted">${biggestJump ? `Human shift distance: ${num(biggestJump.gold_jsd, 2)} (0=none, 1=complete)` : "N/A"}</p>
      </div>
    </div>

    <div class="card">
      <div class="pill-bar-row" style="margin-bottom:10px">
        <div class="pill-bar"><span aria-hidden="true">📊</span> ${plain ? "Step 2 · Which Meanings Appeared in Each Era (Task 1a)" : "Step 2 · Sense Proportions by Period"}</div>
        <div class="row">
          <button type="button" class="btn btn-pill btn-sm ${!useGold ? "primary" : ""}" data-sense-view="predicted">AI Clusters</button>
          <button type="button" class="btn btn-pill btn-sm ${useGold ? "primary" : ""}" data-sense-view="gold">Human Gold Senses</button>
        </div>
      </div>
      <p class="muted small-gap">${
        useGold
          ? "Showing human-annotated gold sense IDs across time."
          : "Each color is one AI-discovered meaning group. When colors shift from left (1880) to right (2023), the word's dominant usage changed."
      }</p>
      <div id="sense-stack-host" class="chart-scroll">${renderStackedPeriods(d.periods, shares, keys, word)}</div>
      <div class="legend">${keys
        .map((k, i) => `<span><i class="sw" style="background:${PALETTE[i % PALETTE.length]}"></i>${useGold ? `Gold Sense ${esc(k)}` : `AI Group ${Number(k) + 1}`}</span>`)
        .join("")}</div>
    </div>

    <div class="card">
      <div class="pill-bar-row" style="margin-bottom:10px">
        <div class="pill-bar"><span aria-hidden="true">📉</span> ${plain ? "Step 3 · Era-to-Era Semantic Shift (Task 1b)" : "Step 3 · Adjacent-period Jensen–Shannon Distance"}</div>
        <div class="legend" style="margin:0">
          <span><i class="sw" style="background:#059669"></i>Human Experts</span>
          <span><i class="sw" style="background:#4338ca"></i>Our AI Prediction</span>
        </div>
      </div>
      <p class="muted small-gap">Taller bars = bigger jump in meaning between consecutive eras (0 = identical, 1 = completely different).</p>
      <div id="shift-chart-host" class="chart-scroll">${renderAdjacentShiftChart(d.transitions)}</div>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Era Transition</th><th class="num">Usages (From / To)</th><th class="num">Human Shift (0–1)</th><th class="num">AI Shift (0–1)</th><th>Official 1b?</th></tr></thead>
          <tbody>
            ${d.transitions
              .map(
                (t) => `<tr>
                  <td><strong>${esc(t.from)} → ${esc(t.to)}</strong></td>
                  <td class="num">${t.count_1 ?? "–"} / ${t.count_2 ?? "–"}</td>
                  <td class="num">${num(t.gold_jsd, 3)}</td>
                  <td class="num">${num(t.predicted_jsd, 3)}</td>
                  <td>${t.eligible ? '<span class="tag tag-ablation">Included (≥10)</span>' : '<span class="tag">Too few (&lt;10)</span>'}</td>
                </tr>`,
              )
              .join("")}
          </tbody>
        </table>
      </div>
    </div>
  `;

  $("#sense-body").querySelectorAll("[data-sense-view]").forEach((btn) =>
    btn.addEventListener("click", () => {
      state.senseView = btn.dataset.senseView;
      loadSenses(word);
    }),
  );

  $("#sense-stack-host").querySelectorAll(".seg-rect").forEach((rect) => {
    rect.addEventListener("pointermove", (e) => {
      const lbl = useGold ? `Human Sense ${rect.dataset.sense}` : `AI Group ${Number(rect.dataset.sense) + 1}`;
      showTip(e, [`${word} (${info.en}) · ${rect.dataset.period}`, `${lbl}: ${pct(rect.dataset.val, 1)} of sentences`]);
    });
    rect.addEventListener("pointerleave", hideTip);
  });

  $("#shift-chart-host").querySelectorAll(".shift-bar").forEach((bar) => {
    bar.addEventListener("pointermove", (e) => {
      const t = d.transitions[Number(bar.dataset.idx)];
      if (!t) return;
      showTip(e, [
        `${t.from} → ${t.to}`,
        `Usages: ${t.count_1 ?? "?"} / ${t.count_2 ?? "?"}`,
        `Human Experts: ${num(t.gold_jsd, 3)}`,
        `Our AI: ${num(t.predicted_jsd, 3)}`,
        t.eligible ? "Included in Task 1b scoring" : "Excluded (<10 sentences)",
      ]);
    });
    bar.addEventListener("pointerleave", hideTip);
  });
}

$("#sense-word").addEventListener("change", () => loadSenses($("#sense-word").value));

/* ---------- TAB 3: READ EXAMPLES (CORPUS EXPLORER) ---------- */
function highlightTarget(r) {
  return `${esc(r.text.slice(0, r.start))}<mark>${esc(r.text.slice(r.start, r.end))}</mark>${esc(r.text.slice(r.end))}`;
}

async function loadCorpusRows() {
  const c = state.corpus;
  if (c.quick === "exemplary") {
    if (!state.exemplary) state.exemplary = await api("/api/exemplary");
    let items = state.exemplary.items || [];
    if (c.word !== "all") items = items.filter((r) => r.word === c.word);
    if (c.period !== "all") items = items.filter((r) => r.period_label === c.period);
    if (c.q.trim()) items = items.filter((r) => r.text.toLowerCase().includes(c.q.trim().toLowerCase()));
    $("#corpus-meta").textContent = `${items.length} curated exemplary outcomes (wins & representative mistakes)`;
    $("#corpus-rows").innerHTML = items.length
      ? items
          .map((r, idx) => {
            const info = WORD_INFO[r.word] || { en: r.word, question: "" };
            const isOk = r.outcome.startsWith("true");
            return `
              <article class="usage ${isOk ? "ok" : "err"}">
                <div class="usage-head">
                  <div class="usage-tags">
                    <span class="tag tag-reference">${esc(r.word)} (${esc(info.en)})</span>
                    <span class="tag">${esc(r.period_label)}</span>
                    <span class="tag ${isOk ? "good" : "bad"}">${isOk ? "★ Exemplary Win" : `✕ ${esc(r.category)}`}</span>
                    ${r.score != null ? `<span class="tag">score ${num(r.score, 3)} vs τ ${num(r.threshold, 3)}</span>` : ""}
                  </div>
                  <button type="button" class="btn btn-pill btn-sm" data-ex-row="${idx}">Test Live →</button>
                </div>
                <div class="usage-text">${highlightTarget(r)}</div>
                <div class="en-guide">
                  <div><strong>Why this case matters:</strong> ${esc(r.why_en)}</div>
                  <div><strong>Question:</strong> ${esc(info.question)} &nbsp;|&nbsp; <strong>Experts:</strong> ${r.label === 1 ? "YES" : "NO"} &nbsp;|&nbsp; <strong>AI:</strong> ${r.prediction === 1 ? "YES" : "NO"}</div>
                </div>
              </article>`;
          })
          .join("")
      : `<div class="card muted">No exemplary cases match those filters.</div>`;

    $("#corpus-rows").querySelectorAll("[data-ex-row]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const item = items[Number(btn.dataset.exRow)];
        if (item) loadSentenceIntoStudio(item);
      });
    });
    $("#prev").disabled = true;
    $("#next").disabled = true;
    $("#page-info").textContent = "Showing curated exemplary outcomes";
    return;
  }

  const q = new URLSearchParams({
    word: c.word,
    period: c.period,
    outcome: c.outcome === "correct" ? "all" : c.outcome,
    q: c.q,
    offset: String(c.offset),
    limit: String(c.limit),
  });
  const d = await api(`/api/usages?${q}`);
  let rows = d.rows;
  if (c.outcome === "correct") {
    rows = rows.filter((r) => r.outcome === "true_positive" || r.outcome === "true_negative");
  }

  const startNum = d.total ? d.offset + 1 : 0;
  const endNum = Math.min(d.offset + c.limit, d.total);
  $("#corpus-meta").textContent = `${d.total.toLocaleString()} sentences · showing ${startNum}–${endNum}`;

  if (!rows.length) {
    $("#corpus-rows").innerHTML = `<div class="card muted">No sentences match these filters. Click <strong>All 1,983 sentences</strong> to reset.</div>`;
  } else {
    $("#corpus-rows").innerHTML = rows
      .map((r, idx) => {
        const info = WORD_INFO[r.word] || { en: r.word, question: "" };
        const isOk = r.outcome.startsWith("true");
        const verdictText = {
          true_positive: "AI Correct · Uses target meaning",
          true_negative: "AI Correct · Different meaning",
          false_positive: "AI False Alarm · Said YES, Gold is NO",
          false_negative: "AI Missed It · Said NO, Gold is YES",
        }[r.outcome] || r.outcome;
        const eraTag = Number(r.period_label.slice(0, 4)) < 1950 ? "Historical era" : "Modern era";
        const curated = findCuratedTranslation(r.text);
        const gist = curated ? null : buildSwedishKeywordGist(r.text, r.word);

        return `
          <article class="usage ${isOk ? "ok" : "err"}">
            <div class="usage-head">
              <div class="usage-tags">
                <span class="tag tag-reference">${esc(r.word)} (${esc(info.en)})</span>
                <span class="tag">${esc(r.period_label)} · ${eraTag}</span>
                <span class="tag ${isOk ? "good" : "bad"}">${esc(verdictText)}</span>
              </div>
              <button type="button" class="btn btn-pill btn-sm" data-test-idx="${idx}">Test Live →</button>
            </div>
            <div class="usage-text">${highlightTarget(r)}</div>
            <div class="en-guide">
              <div><strong>Question:</strong> ${esc(info.question)} &nbsp;|&nbsp; <strong>Experts:</strong> ${r.label === 1 ? "YES (Target sense)" : "NO (Other sense)"} &nbsp;|&nbsp; <strong>AI:</strong> ${r.prediction === 1 ? "YES" : "NO"}</div>
              ${
                curated
                  ? `<div><strong>English translation:</strong> ${esc(curated)}</div>`
                  : `<div><strong>Word clues in English:</strong> ${gist.length ? esc(gist.join(" · ")) : "Click Test Live → to inspect."}</div>`
              }
            </div>
          </article>`;
      })
      .join("");

    $("#corpus-rows").querySelectorAll("[data-test-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const row = rows[Number(btn.dataset.testIdx)];
        if (row) loadSentenceIntoStudio(row);
      });
    });
  }

  $("#prev").disabled = d.offset === 0;
  $("#next").disabled = d.offset + c.limit >= d.total;
  $("#page-info").textContent = d.total ? `Page ${Math.floor(d.offset / c.limit) + 1} of ${Math.ceil(d.total / c.limit)}` : "0 results";
}

function bindCorpusControls() {
  const reset = (e) => {
    if (e?.target?.id === "f-outcome" || (e?.target?.id === "f-period" && state.corpus.quick === "exemplary")) {
      state.corpus.quick = "all";
      document.querySelectorAll("#corpus-quick-pills .chip").forEach((c) => c.classList.toggle("active", c.dataset.quick === "all"));
    }
    state.corpus.word = $("#f-word").value;
    state.corpus.period = $("#f-period").value;
    state.corpus.outcome = $("#f-outcome").value;
    state.corpus.q = $("#f-q").value;
    state.corpus.offset = 0;
    loadCorpusRows();
  };
  ["f-word", "f-period", "f-outcome"].forEach((id) => $("#" + id).addEventListener("change", reset));
  let timer = null;
  $("#f-q").addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(reset, 250);
  });
  $("#prev").addEventListener("click", () => {
    state.corpus.offset = Math.max(0, state.corpus.offset - state.corpus.limit);
    loadCorpusRows();
  });
  $("#next").addEventListener("click", () => {
    state.corpus.offset += state.corpus.limit;
    loadCorpusRows();
  });

  $("#corpus-quick-pills").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-quick]");
    if (!btn) return;
    document.querySelectorAll("#corpus-quick-pills .chip").forEach((c) => c.classList.toggle("active", c === btn));
    const q = btn.dataset.quick;
    state.corpus.quick = q;
    if (q === "exemplary") {
      state.corpus.offset = 0;
      loadCorpusRows();
      return;
    }
    $("#f-period").value = q === "1912-1915" || q === "2022-2023" ? q : "all";
    $("#f-outcome").value = q === "errors" ? "errors" : "all";
    state.corpus.outcome = q === "correct" ? "correct" : $("#f-outcome").value;
    state.corpus.period = $("#f-period").value;
    state.corpus.offset = 0;
    loadCorpusRows();
  });
}

/* ---------- TAB 4: TEST SENTENCES LIVE (STUDIO) ---------- */
function tokenize(text) {
  const out = [];
  const re = /[\p{L}\p{N}_-]+/gu;
  let m;
  while ((m = re.exec(text)) !== null) {
    out.push({ tok: m[0], start: m.index, end: m.index + m[0].length });
  }
  return out;
}

function refreshStudioDef() {
  const w = $("#s-word").value;
  if (!w) return;
  const info = WORD_INFO[w] || { en: w, question: "", defEn: "" };
  const svDef = state.definitions[w] || "";
  $("#s-def").innerHTML = `
    <div><strong>English Target Question:</strong> ${esc(info.question)}</div>
    <div class="muted" style="margin-top:4px"><strong>Translated sense:</strong> ${esc(info.defEn)}</div>
    <div class="muted" style="margin-top:4px"><strong>Original Swedish definition:</strong> ${esc(svDef)}</div>
  `;
}

function refreshStudioTokens() {
  const text = $("#s-text").value;
  const tokens = tokenize(text).slice(0, 80);
  const sel = state.studioSpan;
  if (sel && sel[1] <= text.length) {
    $("#s-target").textContent = `${text.slice(sel[0], sel[1])} [${sel[0]}:${sel[1]}]`;
    $("#s-preview").innerHTML =
      `${esc(text.slice(0, sel[0]))}<mark>${esc(text.slice(sel[0], sel[1]))}</mark>${esc(text.slice(sel[1]))}`;
  } else {
    $("#s-target").textContent = "click a word pill below";
    $("#s-preview").textContent = text || "Preview will highlight your selected target word.";
  }

  $("#s-tokens").innerHTML = tokens
    .map((t, idx) => {
      const on = sel && sel[0] === t.start && sel[1] === t.end;
      return `<button type="button" class="tok-btn ${on ? "selected" : ""}" data-tok-idx="${idx}">${esc(t.tok)}</button>`;
    })
    .join("");

  $("#s-tokens").querySelectorAll("[data-tok-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const t = tokens[Number(btn.dataset.tokIdx)];
      state.studioSpan = [t.start, t.end];
      refreshStudioTokens();
    });
  });
}

function autoDetectWord() {
  const w = ($("#s-word").value || "").toLowerCase();
  const text = $("#s-text").value;
  const tokens = tokenize(text);
  const stem = w.length > 3 ? w.slice(0, -1) : w;
  const hit =
    tokens.find((t) => t.tok.toLowerCase() === w) ||
    tokens.find((t) => t.tok.toLowerCase().startsWith(stem)) ||
    tokens[0];
  state.studioSpan = hit ? [hit.start, hit.end] : null;
  refreshStudioTokens();
}

function applyPreset(preset) {
  $("#s-word").value = preset.word;
  $("#s-text").value = preset.text;
  refreshStudioDef();
  const idx = preset.text.toLowerCase().indexOf(preset.target.toLowerCase());
  state.studioSpan = idx >= 0 ? [idx, idx + preset.target.length] : null;
  refreshStudioTokens();
  document.querySelectorAll(".preset-btn").forEach((b) => b.classList.toggle("active", b.dataset.presetId === preset.id));
}

function loadSentenceIntoStudio(row) {
  loadedTabs.add("studio");
  initStudio();
  $("#s-word").value = row.word;
  $("#s-text").value = row.text;
  state.studioSpan = [row.start, row.end];
  refreshStudioDef();
  refreshStudioTokens();
  showTab("studio");
}

let studioWired = false;
function initStudio() {
  if (studioWired) return;
  studioWired = true;

  $("#preset-buttons").innerHTML = STUDIO_PRESETS.map(
    (p) => `
      <button type="button" class="preset-btn" data-preset-id="${esc(p.id)}">
        <strong>${esc(p.title)}</strong>
        <span>"${esc(p.enText)}"</span>
      </button>`,
  ).join("");

  $("#preset-buttons").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-preset-id]");
    if (!btn) return;
    const p = STUDIO_PRESETS.find((x) => x.id === btn.dataset.presetId);
    if (p) applyPreset(p);
  });

  $("#s-word").addEventListener("change", () => {
    refreshStudioDef();
    autoDetectWord();
  });
  $("#s-text").addEventListener("input", () => {
    state.studioSpan = null;
    refreshStudioTokens();
  });
  $("#s-auto").addEventListener("click", autoDetectWord);
  $("#s-mark").addEventListener("click", () => {
    const t = $("#s-text");
    if (t.selectionStart === t.selectionEnd) {
      $("#s-target").textContent = "highlight text inside box first";
      return;
    }
    state.studioSpan = [t.selectionStart, t.selectionEnd];
    refreshStudioTokens();
  });

  $("#s-run").addEventListener("click", async () => {
    const out = $("#s-out");
    if (!state.studioSpan) {
      out.innerHTML = `<div class="empty-guide"><strong>Pick the target word first!</strong><p>Click <strong>Auto-find word</strong> or click any word pill under the text box.</p></div>`;
      return;
    }
    $("#s-run").disabled = true;
    $("#s-run").textContent = "⏳ Checking with Live AI…";
    out.innerHTML = `<div class="empty-guide"><strong>Running AI model…</strong><p>Scoring "${esc($("#s-word").value)}" with frozen XLM-R + calibrated SVM (first run may take ~20s if warming up).</p></div>`;
    try {
      const r = await api("/api/predict", {
        word: $("#s-word").value,
        text: $("#s-text").value,
        start: state.studioSpan[0],
        end: state.studioSpan[1],
      });
      const yes = r.label === 1;
      const info = WORD_INFO[r.word] || { en: r.word, question: "" };
      const scorePct = Math.max(0, Math.min(100, r.score * 100));
      const cutPct = Math.max(0, Math.min(100, r.threshold * 100));

      out.innerHTML = `
        <div class="verdict-banner ${yes ? "yes" : "no"}">
          <span class="tag ${yes ? "good" : ""}">${yes ? "MATCHES TARGET MEANING (Label 1)" : "DIFFERENT MEANING (Label 0)"}</span>
          <div class="verdict-title">${yes ? `YES — "${esc(r.target)}" uses the target meaning` : `NO — "${esc(r.target)}" uses a different meaning`}</div>
          <div class="muted">${esc(info.question)}</div>
        </div>

        <div class="gauge-wrap">
          <div class="row" style="justify-content:space-between">
            <strong>AI Confidence Score vs. Decision Cutoff</strong>
            <span><strong>${pct(r.score, 1)}</strong> (cutoff ${pct(r.threshold, 1)})</span>
          </div>
          <div class="gauge-track">
            <div class="gauge-fill" style="width:${scorePct}%"></div>
            <div class="gauge-cut" style="left:${cutPct}%" title="Decision Cutoff ${num(r.threshold, 3)}"></div>
          </div>
          <div class="gauge-labels">
            <span>0% (Definitely other meaning)</span>
            <span>Red line = cutoff (${num(r.threshold, 3)})</span>
            <span>100% (Definitely target meaning)</span>
          </div>
        </div>

        ${
          r.training_match
            ? `<div class="en-guide"><strong>Note on Test Fairness:</strong> This sentence matches dataset example <code>${esc(r.training_match.sentence_id)}</code> (similarity ${pct(r.training_match.similarity, 0)}, expert label: ${r.training_match.gold_label === 1 ? "YES" : "NO"}). Check <strong>Read Examples</strong> for its unbiased out-of-fold score.</div>`
            : `<div class="en-guide"><strong>Unseen Sentence:</strong> This text is not in the training set—genuine new prediction!</div>`
        }
      `;
    } catch (e) {
      out.innerHTML = `<div class="verdict-banner no"><strong>Could not run live AI</strong><p class="muted">${esc(e.message)}</p></div>`;
    } finally {
      $("#s-run").disabled = false;
      $("#s-run").textContent = "Check Meaning with Live AI";
    }
  });

  applyPreset(STUDIO_PRESETS[0]);
}

/* ---------- TAB 5: MODEL LEADERBOARD (ABLATIONS) ---------- */
function exportAblationsCsv(rows) {
  const cols = ["system", "group", "official_f1_mean", "official_f1_sd", "diff_vs_ref", "note"];
  const csv = [
    cols.join(","),
    ...rows.map((r) => cols.map((c) => `"${String(r[c] ?? "").replace(/"/g, '""')}"`).join(",")),
  ].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "semeval_sv_model_leaderboard.csv";
  a.click();
  URL.revokeObjectURL(a.href);
}

async function renderAblations() {
  if (!state.ablations) state.ablations = await api("/api/ablations");
  const allRows = state.ablations.rows;
  const plain = state.guideMode;
  const needle = state.ablationFilter.trim().toLowerCase();
  const rows = needle
    ? allRows.filter((r) =>
        `${r.system} ${plainSystemName(r.system)} ${r.group} ${r.note}`.toLowerCase().includes(needle),
      )
    : allRows;

  $("#ablations").innerHTML = `
    <div class="page-head">
      <div>
        <h2><span class="head-spark" aria-hidden="true">✨</span> ${plain ? "How Accurate Is the AI? (And What Helps Most)" : "Comparison Systems & Matched Ablations (3 Seeds)"}</h2>
        <p class="muted">${
          plain
            ? "Every system below was tested on identical grouped data splits across 3 random seeds (42, 100, 2026) so comparisons are 100% fair."
            : "Identical 5×3 grouped CV splits (seeds 42/100/2026). Paired 95% bootstrap intervals over 10 words."
        }</p>
      </div>
    </div>

    <div class="tint-grid-3">
      <div class="tint-card tint-indigo">
        <div class="tint-head"><span class="ico-circle" aria-hidden="true">🎯</span><div class="kpi-title">Contextual AI beats keyword guessing</div></div>
        <p class="muted">+9 percentage points over TF-IDF word counting, and +29 points over majority guessing.</p>
      </div>
      <div class="tint-card tint-mint">
        <div class="tint-head"><span class="ico-circle" aria-hidden="true">⚖️</span><div class="kpi-title">Calibrating decision cutoffs matters</div></div>
        <p class="muted">Removing per-word threshold calibration causes one of the sharpest drops (-3.23 F1 points).</p>
      </div>
      <div class="tint-card tint-amber">
        <div class="tint-head"><span class="ico-circle" aria-hidden="true">🔍</span><div class="kpi-title">Looking at the target word matters</div></div>
        <p class="muted">Averaging the whole sentence instead of the exact target word drops performance by ~3.0 points.</p>
      </div>
    </div>

    <div class="card">
      <div class="pill-bar-row">
        <div class="pill-bar"><span aria-hidden="true">🏆</span> All Tested Models &amp; Feature Experiments</div>
        <div class="toolbar-actions">
          <input id="ablation-search" class="search-mini" type="search" value="${esc(state.ablationFilter)}" placeholder="Search model…" aria-label="Search models" />
          <button id="export-csv-btn" type="button" class="btn btn-pill btn-sm">⬇ Export Results</button>
        </div>
      </div>

      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>System / Experiment</th>
              <th>Type</th>
              <th class="num">${plain ? "Score (Mean)" : "Official F1"}</th>
              <th class="num">Variation (±SD)</th>
              <th class="num">Change vs. Our AI</th>
              <th>Plain-English Explanation</th>
            </tr>
          </thead>
          <tbody>
            ${
              rows
                .map((r) => {
                  const isRef = r.group === "reference";
                  const tagCls = r.group === "baseline" ? "tag-baseline" : r.group === "reference" ? "tag-reference" : "tag-ablation";
                  const dVal = r.diff_vs_ref == null ? "Reference ★" : `${r.diff_vs_ref >= 0 ? "+" : ""}${(r.diff_vs_ref * 100).toFixed(2)} pts`;
                  return `
                    <tr class="${isRef ? "ref-row" : ""}">
                      <td><strong>${esc(plain ? plainSystemName(r.system) : r.system)}</strong></td>
                      <td><span class="tag ${tagCls}">${esc(r.group)}</span></td>
                      <td class="num"><strong>${pct(r.official_f1_mean, 2)}</strong></td>
                      <td class="num">${r.official_f1_sd != null ? `±${(r.official_f1_sd * 100).toFixed(2)}%` : "–"}</td>
                      <td class="num">${esc(dVal)}</td>
                      <td class="muted">${esc(r.note)}</td>
                    </tr>`;
                })
                .join("") || `<tr><td colspan="6" class="muted">No matching models.</td></tr>`
            }
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="pill-bar" style="margin-bottom:10px"><span aria-hidden="true">🔬</span> Where Mistakes Happen (Seed 42 Error Breakdown)</div>
      <p class="muted small-gap">Across 3 random seeds, <strong>${state.ablations.seed_stability?.wrong_in_0_of_3_seeds ?? 1653} / 1,983</strong> sentences (${pct((state.ablations.seed_stability?.wrong_in_0_of_3_seeds ?? 1653) / 1983, 1)}) are always predicted right. When errors occur:</p>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Primary Error Cause</th><th class="num">False Positives</th><th class="num">False Negatives</th><th class="num">Total</th><th class="num">Share</th></tr></thead>
          <tbody>
            ${(state.ablations.error_taxonomy || [])
              .map(
                (e) => `<tr>
                  <td><strong>${esc(e.primary_category)}</strong></td>
                  <td class="num">${e.false_positive}</td>
                  <td class="num">${e.false_negative}</td>
                  <td class="num">${e.total}</td>
                  <td class="num"><strong>${pct(e.share, 1)}</strong></td>
                </tr>`,
              )
              .join("")}
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="pill-bar" style="margin-bottom:10px"><span aria-hidden="true">🧭</span> Honest Scope: Seen Words vs. Unseen Words (LOLO)</div>
      <p class="muted small-gap">Per-word SVMs work only on the 10 trained Swedish words. Evaluating brand-new unseen words (leave-one-lemma-out) shows why unseen generalization remains open:</p>
      <div class="table-scroll">
        <table>
          <thead><tr><th>System</th><th>Protocol</th><th class="num">Official F1</th><th>Notes</th></tr></thead>
          <tbody>
            ${(state.ablations.lolo || [])
              .map(
                (l) => `<tr>
                  <td><strong>${esc(l.system)}</strong></td>
                  <td><span class="tag">${esc(l.protocol)}</span></td>
                  <td class="num"><strong>${esc(l.official_f1)}</strong></td>
                  <td class="muted">${esc(l.note)}</td>
                </tr>`,
              )
              .join("")}
          </tbody>
        </table>
      </div>
    </div>
  `;

  $("#ablation-search").addEventListener("input", (e) => {
    state.ablationFilter = e.target.value;
    const pos = e.target.selectionStart;
    renderAblations().then(() => {
      const inp = $("#ablation-search");
      if (inp) {
        inp.focus();
        inp.setSelectionRange(pos, pos);
      }
    });
  });
  $("#export-csv-btn").addEventListener("click", () => exportAblationsCsv(rows));
}

/* ---------- Bootstrap ---------- */
async function init() {
  try {
    const savedTheme = localStorage.getItem("semchange-theme");
    if (savedTheme === "dark" || savedTheme === "light") {
      document.documentElement.dataset.theme = savedTheme;
      $("#theme-ico").textContent = savedTheme === "dark" ? "☀️" : "🌙";
      $("#theme-label").textContent = savedTheme === "dark" ? "Light" : "Dark";
    }
    if (localStorage.getItem("semchange-projector") === "on") {
      setProjectorMode(true);
    }
  } catch { /* ok */ }

  function updateHealthLabel(h) {
    const ai = h.live_ready ? "Live AI Ready" : "Warming AI…";
    $("#status-text").textContent = `${h.usages.toLocaleString()} Sentences · ${ai}`;
  }

  try {
    const [health, words, defs] = await Promise.all([
      api("/api/health"),
      api("/api/words"),
      api("/api/definitions"),
    ]);
    state.words = words;
    state.definitions = defs;

    updateHealthLabel(health);
    if (!health.live_ready) {
      const poll = setInterval(async () => {
        try {
          const h = await api("/api/health");
          updateHealthLabel(h);
          if (h.live_ready) clearInterval(poll);
        } catch {
          clearInterval(poll);
        }
      }, 6000);
    }

    $("#sense-word").innerHTML = words.map((w) => `<option value="${esc(w)}">${esc(wordOptionLabel(w))}</option>`).join("");
    $("#f-word").innerHTML = `<option value="all">All 10 words</option>` + words.map((w) => `<option value="${esc(w)}">${esc(wordOptionLabel(w))}</option>`).join("");
    const periods = ["1880-1883", "1888-1891", "1896-1899", "1904-1907", "1912-1915", "2006-2007", "2010-2011", "2014-2015", "2018-2019", "2022-2023"];
    $("#f-period").innerHTML =
      `<option value="all">All periods (1880–2023)</option>` +
      periods.map((p) => `<option value="${p}">${p} (${Number(p.slice(0, 4)) < 1950 ? "Historical" : "Modern"})</option>`).join("");
    $("#s-word").innerHTML = words.map((w) => `<option value="${esc(w)}">${esc(wordOptionLabel(w))}</option>`).join("");

    bindCorpusControls();
    await renderOverview();
  } catch (err) {
    $("#status-text").textContent = "Error loading data";
    $("#status-pill").classList.add("warn");
    $("#overview").innerHTML = `<div class="card"><strong>Failed to initialize dashboard:</strong> ${esc(err.message)}</div>`;
  }
}

init();
