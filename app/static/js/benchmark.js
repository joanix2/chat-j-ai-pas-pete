// Onglet Benchmark : campagnes, runs, comparaison, erreurs, inspection d'un exemple.
// Toutes les valeurs affichées viennent des fichiers de runs réellement exécutés (API /api/benchmark/*).
import { $, esc, http, toast, codeBlock, initShell, pct, fmtMs } from "./common.js";

const state = { run: null, selected: new Set(), offset: 0, rows: [], jobs: new Map() };
const HARD = ["easy", "medium", "hard", "extra"];
const multi = (sel) => [...sel.selectedOptions].map((o) => o.value);
const val = (x) => (x == null ? null : typeof x === "object" ? x.value : x);
const fmtRate = (x) => (x == null ? "–" : `${pct(val(x))}${x.n != null ? ` <small class="muted">(${x.n})</small>` : ""}`);

// ------------------------------------------------------------------ configuration
async function loadDatasets() {
  const ds = await http.get("/api/benchmark/datasets");
  $("bm-dataset").innerHTML = ds.map((d) => `<option value="${esc(d.name)}" ${d.available ? "" : "disabled"}>${esc(d.name)}${d.integrated ? (d.available ? "" : " (absent)") : " (à intégrer)"}</option>`).join("");
  const first = ds.find((d) => d.available);
  if (first) { $("bm-dataset").value = first.name; fillSplits(first); }
  $("bm-dataset").onchange = () => fillSplits(ds.find((d) => d.name === $("bm-dataset").value));
}

function fillSplits(d) {
  const splits = Object.keys(d?.splits || {});
  $("bm-split").innerHTML = splits.map((s) => `<option>${esc(s)}</option>`).join("");
  $("bm-split").onchange = loadSplit;
  loadSplit();
}

async function loadSplit() {
  const info = await http.get(`/api/benchmark/datasets/${$("bm-dataset").value}/${$("bm-split").value}`);
  $("bm-db").innerHTML = Object.entries(info.db_ids).map(([k, n]) => `<option value="${esc(k)}">${esc(k)} (${n})</option>`).join("");
  $("bm-hardness").innerHTML = Object.entries(info.hardness).map(([k, n]) => `<option value="${esc(k)}">${esc(k)} (${n})</option>`).join("");
  $("bm-tier").innerHTML = Object.entries(info.tiers).map(([k, n]) => `<option value="${esc(k)}">${esc(k)} (${n})</option>`).join("");
  const blockers = Object.entries(info.blockers).slice(0, 8).map(([k, n]) => `${esc(k)} ${n}`).join(" · ");
  $("bm-split-info").innerHTML = `<b>${info.n}</b> exemples · couverture DSL actuelle : <b>${info.tiers.current || 0}</b> ` +
    `(${pct((info.tiers.current || 0) / info.n)}) — aucun exemple exclu.<br><small class="muted">Constructions manquantes : ${blockers}</small>`;
}

async function loadEngines() {
  const es = await http.get("/api/benchmark/engines");
  $("bm-engines").innerHTML = es.map((e) => `<option value="${esc(e.name)}" ${e.name === "heuristic" ? "selected" : ""} title="${esc(e.label)}">${esc(e.name)} — ${esc(e.label)}${e.available === false ? " (indisponible)" : ""}</option>`).join("");
}

async function launch() {
  let params = {};
  try { params = $("bm-params").value.trim() ? JSON.parse($("bm-params").value) : {}; } catch { return toast("Paramètres : JSON invalide"); }
  const engines = multi($("bm-engines"));
  if (!engines.length) return toast("Choisissez au moins un moteur");
  for (const engine of engines) {
    const cfg = { dataset: $("bm-dataset").value, split: $("bm-split").value, engine, engine_params: params,
      db_ids: multi($("bm-db")), hardness: multi($("bm-hardness")), tiers: multi($("bm-tier")),
      limit: +$("bm-limit").value || 0, offset: +$("bm-offset").value || 0, stride: +$("bm-stride").value || 1, oracle: $("bm-oracle").checked,
      test_suite: $("bm-ts").checked, hypothesis: $("bm-hyp").value };
    try {
      const r = await http.post("/api/benchmark/runs", cfg);
      state.jobs.set(r.job_id, r);
      toast(`Run ${r.run_id} lancé (${r.n_examples} exemples)`, "info");
    } catch (e) { toast(e.message); }
  }
  pollJobs();
}

let polling = false;
async function pollJobs() {
  if (polling) return;
  polling = true;
  while (state.jobs.size) {
    const html = [];
    for (const [id, info] of state.jobs) {
      let j;
      try { j = await http.get(`/api/jobs/${id}`); } catch { state.jobs.delete(id); continue; }
      html.push(`<div class="card"><div class="row"><b class="grow">${esc(info.run_id)}</b><span class="badge">${esc(j.status)}</span>
        ${j.status === "running" || j.status === "pending" ? `<button data-cancel="${id}">Interrompre</button>` : ""}</div>
        <div class="progress"><span style="width:${(100 * j.progress).toFixed(1)}%"></span></div><small class="muted">${esc(j.message || "")} ${j.error ? esc(j.error) : ""}</small></div>`);
      if (!["pending", "running"].includes(j.status)) { state.jobs.delete(id); loadRuns(); }
    }
    $("bm-jobs").innerHTML = html.join("");
    await new Promise((r) => setTimeout(r, 1200));
  }
  $("bm-jobs").innerHTML = "";
  polling = false;
}

// ------------------------------------------------------------------ runs
async function loadRuns() {
  const runs = await http.get("/api/benchmark/runs");
  $("bm-runs").innerHTML = runs.length ? `<table class="simple"><tr><th></th><th>run</th><th class="num">n</th><th class="num">EX</th><th class="num">EM</th></tr>` +
    runs.map((r) => `<tr data-run="${esc(r.run_id)}" class="${state.run === r.run_id ? "active" : ""}" style="cursor:pointer">
      <td><input type="checkbox" data-sel="${esc(r.run_id)}" ${state.selected.has(r.run_id) ? "checked" : ""}></td>
      <td title="${esc(r.config?.hypothesis || "")}">${esc(r.run_id)}<br><small class="muted">${esc(r.config?.engine)} · ${esc(r.status)}${r.code?.dirty?.length ? " · code modifié" : ""}</small></td>
      <td class="num">${r.n ?? "–"}</td><td class="num">${r.all ? pct(val(r.all.execution)) : "–"}</td><td class="num">${r.all ? pct(val(r.all.exact)) : "–"}</td></tr>`).join("") + "</table>"
    : `<p class="muted">Aucun run. Lancez une campagne.</p>`;
}

function metricsRow(name, b) {
  const ref = b.reference;
  return `<tr><td>${esc(name)}</td><td class="num">${b.n}</td><td class="num">${fmtRate(b.execution)}</td><td class="num">${fmtRate(b.exact)}</td>
    <td class="num">${fmtRate(b.test_suite)}</td><td class="num">${fmtRate(b.valid_dsl)}</td><td class="num">${b.linking_recall == null ? "–" : pct(b.linking_recall)}</td>
    <td class="num">${ref?.transition_accuracy == null ? "–" : pct(ref.transition_accuracy)}</td><td class="num">${ref ? pct(ref.reachable_rate) : "–"}</td>
    <td class="num">${fmtMs(b.latency_ms.mean)}</td><td class="num">${fmtMs(b.latency_ms.p50)}</td><td class="num">${fmtMs(b.latency_ms.p95)}</td><td class="num">${b.decisions_mean ?? "–"}</td></tr>`;
}
const METRICS_HEAD = `<tr><th></th><th class="num">n</th><th class="num">EX</th><th class="num">EM</th><th class="num">TS</th><th class="num">DSL valide</th>
  <th class="num">Schema linking</th><th class="num">Transition acc.</th><th class="num">Atteignable</th><th class="num">lat. moy.</th><th class="num">p50</th><th class="num">p95</th><th class="num">décisions</th></tr>`;

function bars(obj, total) {
  return Object.entries(obj).map(([k, n]) => `<div class="row" style="gap:8px"><span style="width:170px">${esc(k)}</span>
    <div class="bar grow ${k === "correct" ? "ok" : ""}"><span style="width:${(100 * n / total).toFixed(1)}%"></span></div><span class="num" style="width:90px">${n} (${pct(n / total)})</span></div>`).join("");
}

async function openRun(id) {
  state.run = id;
  const r = await http.get(`/api/benchmark/runs/${encodeURIComponent(id)}`);
  const s = r.summary, m = r.meta;
  if (!s) { $("pane-summary").innerHTML = `<p class="muted">Run sans résultat.</p>`; return; }
  const off = s.official?.execution ? `<div class="section-title">Évaluateur officiel (fait foi)</div><table class="simple"><tr><th></th>${Object.keys(s.official.execution).map((k) => `<th class="num">${esc(k)}</th>`).join("")}</tr>` +
    Object.entries(s.official).map(([k, row]) => `<tr><td>${esc(k)}</td>${Object.values(row).map((v) => `<td class="num">${k === "count" ? v : pct(v)}</td>`).join("")}</tr>`).join("") + `</table>` : "";
  $("pane-summary").innerHTML = `
    <div class="row"><h3 class="grow" style="margin:0">${esc(id)}</h3>
      <button id="ex-json">Export JSON</button><button id="ex-csv">Export CSV</button><button id="del-run">Supprimer</button></div>
    <p class="muted">Moteur <b>${esc(m.config.engine)}</b> · ${esc(m.config.dataset)}/${esc(m.config.split)} · ${s.n} exemples · statut ${esc(m.status)} ·
      commit ${esc((m.code?.commit || "").slice(0, 8))}${m.code?.dirty?.length ? ` (+${m.code.dirty.length} fichiers modifiés)` : ""} ·
      ${m.elapsed_s ?? "–"} s · RSS max ${m.max_rss_mb ?? "–"} Mo${m.config.hypothesis ? `<br>Hypothèse : ${esc(m.config.hypothesis)}` : ""}</p>
    <div class="section-title">Métriques</div>
    <table class="simple">${METRICS_HEAD}${metricsRow("tous", s.all)}${metricsRow("sous-ensemble exprimable", s.dsl_supported_subset)}
      ${HARD.filter((h) => s.by_hardness[h]).map((h) => metricsRow(h, s.by_hardness[h])).join("")}
      ${Object.entries(s.by_tier).map(([k, b]) => metricsRow(`couverture : ${k}`, b)).join("")}</table>
    ${off}
    <div class="section-title">Taxonomie des résultats (première composante divergente)</div>${bars(s.categories, s.n)}
    ${s.all.reference ? `<div class="section-title">Trajectoires de référence</div><p>${Object.entries(s.all.reference.status).map(([k, n]) => `${esc(k)} : <b>${n}</b>`).join(" · ")} —
      EX quand le gold est atteignable : ${fmtRate(s.all.reference.execution_when_reachable)} · oracle ${fmtMs(s.all.reference.oracle_ms_mean)}/exemple</p>` : ""}
    <div class="section-title">Par base</div><table class="simple">${METRICS_HEAD}${Object.entries(s.by_db).map(([k, b]) => metricsRow(k, b)).join("")}</table>`;
  $("ex-json").onclick = () => { location.href = `/api/benchmark/runs/${encodeURIComponent(id)}/export.json`; };
  $("ex-csv").onclick = () => { location.href = `/api/benchmark/runs/${encodeURIComponent(id)}/export.csv`; };
  $("del-run").onclick = async () => { if (!confirm(`Supprimer définitivement ${id} ?`)) return; await http.del(`/api/benchmark/runs/${encodeURIComponent(id)}`); state.run = null; loadRuns(); };
  const opt = (sel, obj, label) => { $(sel).innerHTML = `<option value="">${label}</option>` + Object.keys(obj).map((k) => `<option>${esc(k)}</option>`).join(""); };
  opt("f-category", s.categories, "catégorie");
  opt("f-hardness", s.by_hardness, "difficulté");
  opt("f-tier", s.by_tier, "couverture");
  state.offset = 0;
  loadRecords();
  loadRuns();
}

// ------------------------------------------------------------------ erreurs
async function loadRecords(append = false) {
  if (!state.run) return;
  const q = new URLSearchParams({ category: $("f-category").value, hardness: $("f-hardness").value, tier: $("f-tier").value,
    correct: $("f-correct").value, reference: $("f-reference").value, q: $("f-q").value, offset: state.offset, limit: 200 });
  const r = await http.get(`/api/benchmark/runs/${encodeURIComponent(state.run)}/records?${q}`);
  state.rows = append ? state.rows.concat(r.rows) : r.rows;
  $("f-count").textContent = `${r.total} exemples`;
  $("f-more").hidden = state.rows.length >= r.total;
  $("bm-records").innerHTML = `<tr><th>id</th><th>base</th><th>diff.</th><th>couv.</th><th>question</th><th>catégorie</th><th>EX</th><th>EM</th><th>réf.</th><th class="num">ms</th></tr>` +
    state.rows.map((x) => `<tr data-ex="${esc(x.id)}" style="cursor:pointer"><td>${esc(x.id.split("/").pop())}</td><td>${esc(x.db_id)}</td><td>${esc(x.hardness)}</td><td>${esc(x.tier)}</td>
      <td>${esc(x.question)}</td><td><span class="badge ${x.exec ? "ok" : "bad"}">${esc(x.category)}</span></td><td>${x.exec ? "✓" : "✗"}</td><td>${x.exact ? "✓" : "✗"}</td>
      <td>${esc(x.reference || "")}${x.transition_accuracy != null ? ` ${pct(x.transition_accuracy)}` : ""}</td><td class="num">${fmtMs(x.ms)}</td></tr>`).join("");
}

function factsDiff(g, p) {
  const keys = ["tables", "joins", "select", "aggregation", "where_columns", "where_operators", "where_values", "group_by", "order_limit", "distinct"];
  return `<table class="simple"><tr><th>composante</th><th>attendu</th><th>produit</th></tr>` + keys.map((k) => {
    const a = JSON.stringify(g?.[k]), b = JSON.stringify(p?.[k]);
    return `<tr><td>${k}</td><td><code>${esc(a)}</code></td><td><code class="${a === b ? "" : "bad"}" style="${a === b ? "" : "color:var(--danger)"}">${esc(b)}</code></td></tr>`;
  }).join("") + "</table>";
}

async function openExample(id) {
  const r = await http.get(`/api/benchmark/runs/${encodeURIComponent(state.run)}/example?id=${encodeURIComponent(id)}`);
  const ref = r.reference;
  const div = ref?.divergence;
  const decisions = (r.decisions || []).map((d, i) => {
    const isDiv = div && div.step === i;
    return `<tr style="${isDiv ? "background:var(--accent-soft)" : ""}"><td class="num">${i}</td><td>${esc(d.rule || "")}</td><td><b>${esc(d.selected?.label || d.selected?.id || JSON.stringify(d.selected) || "")}</b>${isDiv ? ` <span class="badge bad">première divergence</span><br><small>attendu : ${div.good.map((g) => esc(g.label)).join(" / ")}</small>` : ""}</td>
      <td><small>${(d.candidates || []).map((c) => `${esc(c.label || c.id)}${c.p != null ? ` ${(100 * c.p).toFixed(0)}%` : c.probability != null ? ` ${(100 * c.probability).toFixed(0)}%` : ""}`).join(" · ")}</small></td></tr>`;
  }).join("");
  $("pane-example").innerHTML = `
    <h3 style="margin:0">${esc(r.question)}</h3>
    <p class="muted">${esc(r.id)} · base ${esc(r.db_id)} · ${esc(r.hardness)} · couverture ${esc(r.tier)}${r.blockers?.length ? ` (${r.blockers.map(esc).join(", ")})` : ""} ·
      statut ${esc(r.status)} · <span class="badge ${r.exec ? "ok" : "bad"}">${esc(r.category)}</span> · EX ${r.exec ? "✓" : "✗"} · EM ${r.exact ? "✓" : "✗"} · ${fmtMs(r.ms)}</p>
    <div class="form-grid"><div>${codeBlock(r.gold_sql, "sql", { label: "SQL attendu" })}</div><div>${codeBlock(r.pred_sql || "(aucun programme)", "sql", { label: "SQL produit" })}</div></div>
    ${r.dsl ? codeBlock(r.dsl, "dsl", { label: "DSL produit" }) : ""}
    <div class="section-title">Première composante divergente : ${esc(r.divergence || "aucune")}</div>${factsDiff(r.gold_facts, r.pred_facts)}
    <div class="section-title">Liaison au schéma</div><p>Rappel ${r.linking?.recall == null ? "–" : pct(r.linking.recall)} · éléments reliés : ${(r.linked || []).map((x) => `<code>${esc(x)}</code>`).join(" ")}</p>
    <div class="section-title">Trajectoire de décision${ref ? ` — référence : ${esc(ref.status)}${ref.accuracy != null ? `, Transition Accuracy ${pct(ref.accuracy)} (${ref.correct}/${ref.decisions})` : ""}` : " (lancer avec « Trajectoires de référence » pour la divergence)"}</div>
    <table class="simple"><tr><th>#</th><th>règle</th><th>action choisie</th><th>candidats</th></tr>${decisions}</table>
    ${ref?.reference_path ? `<details><summary>Trajectoire de référence (${ref.reference_path.length} actions)</summary><pre class="json">${esc(ref.reference_path.join("\n"))}</pre></details>` : ""}
    ${r.warnings?.length ? `<div class="section-title">Avertissements</div><ul>${r.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : ""}`;
  showPane("example");
}

// ------------------------------------------------------------------ comparaison
async function compareRuns() {
  const ids = [...state.selected];
  if (ids.length < 1) return toast("Cochez des runs à comparer");
  const c = await http.get(`/api/benchmark/compare?runs=${ids.map(encodeURIComponent).join(",")}`);
  const head = `<tr><th>run</th><th>moteur</th><th class="num">n</th><th class="num">EX</th><th class="num">EM</th><th class="num">TS</th><th class="num">DSL valide</th><th class="num">Transition acc.</th><th class="num">p50</th><th class="num">p95</th><th class="num">RSS max</th></tr>`;
  const rows = c.runs.map((r) => { const s = r.summary?.all || {}; return `<tr><td>${esc(r.run_id)}</td><td>${esc(r.config.engine)}</td><td class="num">${s.n ?? "–"}</td><td class="num">${fmtRate(s.execution)}</td><td class="num">${fmtRate(s.exact)}</td><td class="num">${fmtRate(s.test_suite)}</td><td class="num">${fmtRate(s.valid_dsl)}</td><td class="num">${s.reference?.transition_accuracy == null ? "–" : pct(s.reference.transition_accuracy)}</td><td class="num">${fmtMs(s.latency_ms?.p50)}</td><td class="num">${fmtMs(s.latency_ms?.p95)}</td><td class="num">${r.summary?.resources?.max_rss_mb ?? "–"} Mo</td></tr>`; }).join("");
  const byHard = `<table class="simple"><tr><th>EX par difficulté</th>${c.runs.map((r) => `<th class="num">${esc(r.config.engine)}<br><small>${esc(r.run_id.slice(0, 15))}</small></th>`).join("")}</tr>` +
    HARD.map((h) => `<tr><td>${h}</td>${c.runs.map((r) => `<td class="num">${fmtRate(r.summary?.by_hardness?.[h]?.execution)}</td>`).join("")}</tr>`).join("") + "</table>";
  const d = c.diff;
  const list = (xs) => xs.length ? `<table class="simple">${xs.map((x) => `<tr><td>${esc(x.id)}</td><td>${esc(x.hardness)}</td><td>${esc(x.question)}</td><td>${esc(x.before)} → ${esc(x.after)}</td></tr>`).join("")}</table>` : `<p class="muted">aucun</p>`;
  $("pane-compare").innerHTML = `<table class="simple">${head}${rows}</table><br>${byHard}` + (d ? `
    <div class="section-title">Différences sur ${d.common} exemples communs (${esc(ids[0])} → ${esc(ids[1])})</div>
    <p>Gagnés : <b>${d.gained.length}</b> · perdus (régressions) : <b>${d.lost.length}</b> · corrects dans les deux : ${d.both_correct}</p>
    <div class="section-title">Régressions</div>${list(d.lost)}<div class="section-title">Gains</div>${list(d.gained)}` : "");
  showPane("compare");
}

// ------------------------------------------------------------------ navigation
function showPane(name) {
  for (const b of document.querySelectorAll(".subtab")) b.classList.toggle("active", b.dataset.pane === name);
  for (const p of document.querySelectorAll(".pane")) p.classList.toggle("active", p.id === `pane-${name}`);
}

document.addEventListener("click", (e) => {
  const tab = e.target.closest(".subtab");
  if (tab) return showPane(tab.dataset.pane);
  const cancel = e.target.closest("[data-cancel]");
  if (cancel) return http.post(`/api/jobs/${cancel.dataset.cancel}/cancel`);
  const sel = e.target.closest("[data-sel]");
  if (sel) { sel.checked ? state.selected.add(sel.dataset.sel) : state.selected.delete(sel.dataset.sel); return; }
  const run = e.target.closest("[data-run]");
  if (run) { openRun(run.dataset.run).catch((err) => toast(err.message)); showPane("summary"); return; }
  const ex = e.target.closest("[data-ex]");
  if (ex) openExample(ex.dataset.ex).catch((err) => toast(err.message));
});

for (const id of ["f-category", "f-hardness", "f-tier", "f-correct", "f-reference"]) $(id).addEventListener("change", () => { state.offset = 0; loadRecords(); });
let qTimer;
$("f-q").addEventListener("input", () => { clearTimeout(qTimer); qTimer = setTimeout(() => { state.offset = 0; loadRecords(); }, 300); });
$("f-more").onclick = () => { state.offset = state.rows.length; loadRecords(true); };
$("bm-launch").onclick = launch;
$("bm-compare").onclick = () => compareRuns().catch((e) => toast(e.message));
$("bm-refresh").onclick = loadRuns;

(async () => {
  await initShell();
  try {
    await Promise.all([loadDatasets(), loadEngines(), loadRuns()]);
    const jobs = await http.get("/api/jobs");
    for (const j of jobs) if (j.kind === "benchmark" && ["pending", "running"].includes(j.status)) state.jobs.set(j.id, { run_id: j.message || j.id });
    if (state.jobs.size) pollJobs();
  } catch (e) { toast(e.message); }
})();
