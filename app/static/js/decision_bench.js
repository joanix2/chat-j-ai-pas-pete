// Panneau « Modèles & benchmark » de l'onglet Décision : modèles, entraînement, estimateur de taille,
// Decision Playground (expériences A–H) et benchmark externe. Seuls des résultats mesurés sont affichés.
import { $, esc, http, toast, pollJob, pct, download, DataTable } from "./common.js";

let ctx = { onModelsChanged: async () => {} };
const B = { models: null, corpus: null, lastCorpus: null, lastPlay: null };

const num = (x, d = 3) => (x == null ? "–" : typeof x === "number" ? (Number.isInteger(x) ? String(x) : x.toFixed(d)) : esc(x));
const rate = (r) => (r == null ? "–" : `${pct(r.rate)} <span class="muted">(n=${r.n})</span>`);

function jobBox(id) { return `<div id="${id}" class="job-box"></div>`; }
function renderJob(el, j) {
  el.innerHTML = `<div class="row"><span class="badge ${j.status === "done" ? "ok" : j.status === "error" ? "bad" : ""}">${esc(j.status)}</span><span class="muted">${esc(j.message || "")}</span><span class="spacer"></span><span class="muted">${j.elapsed_s} s</span>${["pending", "running"].includes(j.status) ? `<button data-cancel="${j.id}">Annuler</button>` : ""}</div>
    <div class="progress"><span style="width:${(100 * j.progress).toFixed(1)}%"></span></div>${j.error ? `<div class="card" style="border-color:var(--danger)">${esc(j.error)}</div>` : ""}`;
}
async function runJob(url, body, boxId) {
  const el = $(boxId);
  const j = await http.post(url, body);
  renderJob(el, j);
  return pollJob(j.id, (x) => renderJob(el, x));
}

// ------------------------------------------------------------------ modèles disponibles
function renderModels() {
  const m = B.models;
  const rows = m.models.map((x) => `<tr><td><b>${esc(x.label)}</b></td><td>${x.conditioned ? "oui" : "non"}</td><td>${x.available ? '<span class="badge ok">disponible</span>' : `<span class="badge">${esc(x.reason || "indisponible")}</span>`}</td><td class="muted">${esc(x.description)}</td></tr>`).join("");
  const trained = (m.models.find((x) => x.name === "neural")?.trained || []).map((t) => `<tr><td><code>${esc(t.id)}</code></td><td>${esc(t.arch || "")}</td><td>${esc(t.encoder || "")}</td><td class="num">${t.params ?? "–"}</td><td>${esc(t.source || "")}${t.schema ? ` · ${esc(t.schema)}` : ""}</td><td><button data-delmodel="${esc(t.id)}">✕</button></td></tr>`).join("");
  const archs = Object.entries(m.architectures).map(([k, v]) => `<span class="pill ${v.available ? "" : "hyp"}" title="${esc(v.reason || "")}">${k}</span>`).join("");
  $("bm-models").innerHTML = `<table class="simple"><tr><th>modèle</th><th>conditionné</th><th>état</th><th>description</th></tr>${rows}</table>
    <div class="section-title">Politiques apprises (${(m.models.find((x) => x.name === "neural")?.trained || []).length})</div>
    ${trained ? `<table class="simple"><tr><th>id</th><th>arch.</th><th>encodeur</th><th class="num">param.</th><th>origine</th><th></th></tr>${trained}</table>` : '<p class="muted">Aucune : entraîner une politique ci-dessous ou lancer le Decision Playground. Aucun modèle neuronal non entraîné n\'est proposé.</p>'}
    <p class="muted">Architectures (PyTorch / ncps) : ${archs}</p>`;
}

// ------------------------------------------------------------------ entraînement
function trainForm() {
  const archs = Object.entries(B.models.architectures).map(([k, v]) => `<option value="${k}" ${v.available ? "" : "disabled"}>${k}${v.available ? "" : " — " + esc(v.reason)}</option>`).join("");
  return `<form id="bm-train" class="form-grid">
    <label>Architecture <select name="arch">${archs}</select></label>
    <label>Encodeur de question <select name="encoder"><option value="hashing">hashing (local)</option><option value="liquid">liquid (LFM2.5, repli signalé)</option></select></label>
    <label>Taille cachée <input name="hidden" type="number" value="48" min="4" max="512"></label>
    <label>Couches <input name="layers" type="number" value="1" min="1" max="6"></label>
    <label>Époques <input name="epochs" type="number" value="30" min="1" max="300"></label>
    <label>Questions synthétiques <input name="n_questions" type="number" value="120" min="8" max="3000"></label>
    <div class="wide row"><button class="primary" type="submit">Entraîner sur le schéma actif</button></div></form>
    <p class="muted" style="font-size:12px">Cible : trajectoires de l'enseignant heuristique (pas de trajectoires annotées). Le score mesure la fidélité à l'enseignant.</p>
    ${jobBox("bm-train-job")}<div id="bm-train-out"></div>`;
}

async function train(e) {
  e.preventDefault();
  const f = new FormData(e.target);
  const body = Object.fromEntries([...f.entries()].map(([k, v]) => [k, ["arch", "encoder"].includes(k) ? v : Number(v)]));
  try {
    const j = await runJob("/api/decision/train", body, "bm-train-job");
    const r = j.result;
    const hist = r.history.map((h) => `<tr><td class="num">${h.epoch}</td><td class="num">${num(h.loss, 4)}</td><td class="num">${num(h.val_action_accuracy)}</td><td class="num">${num(h.val_choice_accuracy)}</td></tr>`).join("");
    $("bm-train-out").innerHTML = `<p>Modèle <code>${esc(r.model_id)}</code> : ${r.params} paramètres, ${r.train_traces} traces d'entraînement / ${r.val_traces} de validation, meilleure époque ${r.best_epoch}, ${num(r.train_seconds, 1)} s.${r.skipped_count ? ` ${r.skipped_count} question(s) non dérivables écartées.` : ""}</p>
      ${r.encoder_warning ? `<div class="card" style="border-color:var(--warn)">${esc(r.encoder_warning)}</div>` : ""}
      <details><summary>Courbe d'apprentissage</summary><table class="simple"><tr><th class="num">époque</th><th class="num">perte</th><th class="num">exactitude actions (val.)</th><th class="num">exactitude choix (val.)</th></tr>${hist}</table></details>`;
    await refreshModels();
  } catch (err) { toast(err.message); }
}

// ------------------------------------------------------------------ estimateur
async function estimate(e) {
  e?.preventDefault();
  const f = new FormData($("bm-est"));
  try {
    const q = new URLSearchParams({ arch: f.get("arch"), hidden: f.get("hidden"), layers: f.get("layers") });
    if (f.get("encoder")) q.set("encoder", f.get("encoder"));
    const [one, tab] = await Promise.all([
      http.get(`/api/decision/estimate?${q}`),
      http.get(`/api/decision/estimate/table?hidden=${encodeURIComponent(f.get("grid") || "32,64,128")}&layers=${f.get("layers")}`),
    ]);
    const size = (s) => (s ? `${num(s.fp32.mb, 3)} Mo fp32 · ${num(s.fp16.mb, 3)} fp16 · ${num(s.int8.mb, 3)} int8` : "–");
    const archs = [...new Set(tab.rows.map((r) => r.arch))];
    const hs = [...new Set(tab.rows.map((r) => r.hidden))];
    const cell = (a, h) => tab.rows.find((r) => r.arch === a && r.hidden === h)?.params;
    $("bm-est-out").innerHTML = `<p>Tête de décision ${esc(one.arch)} h=${one.hidden}, ${one.layers} couche(s) : <b>${one.decision_head?.params?.toLocaleString("fr") ?? "?"}</b> paramètres (${esc(one.method)}) — ${size(one.decision_head?.sizes)}</p>
      ${one.encoder ? `<p>Encodeur ${esc(one.encoder.name)} : ${one.encoder.params.toLocaleString("fr")} paramètres — ${size(one.encoder.sizes)}<br>Total : <b>${one.total?.params?.toLocaleString("fr") ?? "?"}</b> — ${size(one.total?.sizes)}</p>` : ""}
      ${one.note ? `<p class="muted">${esc(one.note)}</p>` : ""}
      <table class="simple"><tr><th>arch.</th>${hs.map((h) => `<th class="num">h=${h}</th>`).join("")}</tr>${archs.map((a) => `<tr><td>${a}</td>${hs.map((h) => `<td class="num">${cell(a, h)?.toLocaleString("fr") ?? "–"}</td>`).join("")}</tr>`).join("")}</table>`;
  } catch (err) { toast(err.message); }
}

// ------------------------------------------------------------------ Decision Playground A–H
function playForm() {
  const exps = Object.entries(B.models.experiments).map(([k, l]) => `<label class="check"><input type="checkbox" name="exp" value="${k}" ${["A", "B", "C", "D", "F"].includes(k) ? "checked" : ""}> ${k} · ${esc(l)}</label>`).join("<br>");
  return `<form id="bm-play"><div style="margin-bottom:6px">${exps}</div><div class="form-grid">
    <label>Questions d'entraînement <input name="n_train" type="number" value="120" min="8"></label>
    <label>Validation <input name="n_val" type="number" value="30" min="4"></label>
    <label>Test (AST plus profonds) <input name="n_deep" type="number" value="30" min="4"></label>
    <label>Test (schéma inédit) <input name="n_unseen" type="number" value="40" min="4"></label>
    <label>Questions évaluées / split <input name="n_eval" type="number" value="30" min="1"></label>
    <label>Époques <input name="epochs" type="number" value="40" min="1"></label>
    <label>Taille cachée <input name="hidden" type="number" value="48" min="4"></label>
    <label>Encodeur C–H <select name="encoder"><option value="liquid">liquid (repli hashing signalé)</option><option value="hashing">hashing</option></select></label>
    <div class="wide row"><button class="primary" type="submit">Lancer les expériences</button></div></div></form>${jobBox("bm-play-job")}<div id="bm-play-out"></div>`;
}

async function play(e) {
  e.preventDefault();
  const f = new FormData(e.target);
  const body = { experiments: f.getAll("exp") };
  for (const k of ["n_train", "n_val", "n_deep", "n_unseen", "n_eval", "epochs", "hidden"]) body[k] = Number(f.get(k));
  body.encoder = f.get("encoder");
  try {
    const j = await runJob("/api/decision/playground", body, "bm-play-job");
    B.lastPlay = j.result;
    renderPlay(j.result);
    await refreshModels();
  } catch (err) { toast(err.message); }
}

function renderPlay(r) {
  const fr = (x, split, k) => x.metrics?.[split]?.free_run?.[k];
  const tf = (x, split) => x.metrics?.[split]?.teacher_forced?.choice_accuracy;
  const rows = r.experiments.map((x) => x.status !== "ok"
    ? `<tr><td>${x.id}</td><td>${esc(x.label)}</td><td colspan="11"><span class="badge">${esc(x.status)}</span> ${esc(x.reason || "")}</td></tr>`
    : `<tr><td>${x.id}</td><td>${esc(x.label)}${x.encoder_warning ? ` <span class="badge warn" title="${esc(x.encoder_warning)}">encodeur ${esc(x.encoder_used)}</span>` : ""}</td>
      <td class="num">${x.params?.toLocaleString("fr") ?? "–"}</td><td class="num">${num(x.train_seconds, 1)}</td>
      <td class="num">${pct(tf(x, "val"))}</td><td class="num">${pct(fr(x, "val", "exact_ast"))}</td><td class="num">${pct(fr(x, "val", "sql_result_accuracy"))}</td>
      <td class="num">${pct(fr(x, "test_unseen_schema", "exact_ast"))}</td><td class="num">${pct(fr(x, "test_unseen_schema", "sql_result_accuracy"))}</td>
      <td class="num">${pct(fr(x, "test_deeper", "exact_ast"))}</td>
      <td class="num">${num(x.latency?.decision_ms_mean, 3)}</td><td class="num">${num(x.latency?.question_ms_mean, 1)}</td>
      <td class="num">${x.energy?.joules_per_question != null ? num(x.energy.joules_per_question, 4) + " J" : num(x.energy?.cpu_ms_per_question, 1) + " ms CPU"}</td></tr>`).join("");
  $("bm-play-out").innerHTML = `<table class="simple" style="margin-top:8px"><tr><th></th><th>expérience</th><th class="num">param.</th><th class="num">entr. (s)</th>
    <th class="num" title="teacher forcing, validation">choix (val.)</th><th class="num">AST (val.)</th><th class="num">SQL (val.)</th><th class="num">AST (schéma inédit)</th><th class="num">SQL (schéma inédit)</th><th class="num">AST (plus profond)</th>
    <th class="num">ms / décision</th><th class="num">ms / question</th><th class="num">énergie / question</th></tr>${rows}</table>
    <p class="muted">Données : ${Object.entries(r.data.splits).map(([k, v]) => `${k} ${v.questions} traces (prof. moy. ${v.mean_ast_depth})`).join(" · ")} · ${r.data.skipped_count} question(s) écartée(s) · ${num(r.elapsed_s, 1)} s</p>
    <ul class="muted">${r.caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>
    <button id="bm-play-export">Exporter le JSON</button>`;
}

// ------------------------------------------------------------------ benchmark externe
function corpusForm() {
  const c = B.corpus;
  if (!c.available) return `<p class="muted">Corpus introuvable (${esc(c.root)}). Définir <code>GP_BENCHMARK_DIR</code> vers le dossier <code>neurosymbolic_benchmark/</code>.</p>`;
  const trained = (B.models.models.find((x) => x.name === "neural")?.trained || []);
  return `<p>${c.schemas.length} domaines · ${Object.entries(c.splits).map(([k, v]) => `${k} : ${v.examples} exemples (${v.schemas.join(", ")})`).join(" · ")} · ${c.semantic_probes} sondes sémantiques</p>
    <form id="bm-corpus" class="form-grid">
      <label>Splits <select name="splits" multiple size="3">${Object.keys(c.splits).map((s) => `<option selected>${s}</option>`).join("")}</select></label>
      <label>Domaines (vide = tous) <select name="schemas" multiple size="3">${c.schemas.map((s) => `<option>${s}</option>`).join("")}</select></label>
      <label>Variantes (vide = toutes) <select name="variants" multiple size="4">${["direct", "paraphrase", "alternative", "typo"].map((s) => `<option>${s}</option>`).join("")}</select></label>
      <label>Modèles <select name="models" multiple size="4"><option value="heuristic" selected>heuristic</option><option value="random">random (référence non conditionnée)</option>${trained.map((t) => `<option value="neural:${esc(t.id)}">neural:${esc(t.id)}</option>`).join("")}</select></label>
      <label>Limite par split (0 = tout) <input name="limit" type="number" value="0" min="0"></label>
      <label>Dérivations échantillonnées <input name="samples" type="number" value="6" min="0" max="50"></label>
      <div class="wide row"><button class="primary" type="submit">Évaluer</button></div>
    </form>${jobBox("bm-corpus-job")}<div id="bm-corpus-out"></div>
    <div class="section-title">Importer des domaines dans l'espace de travail</div>
    <div class="row">${c.schemas.map((s) => `<label class="check"><input type="checkbox" name="imp" value="${s}"> ${s}</label>`).join("")}<button id="bm-import">Importer (schéma + base)</button></div>`;
}

async function corpusEval(e) {
  e.preventDefault();
  const f = e.target;
  const sel = (n) => [...f.elements[n].selectedOptions].map((o) => o.value);
  const body = { splits: sel("splits"), schemas: sel("schemas"), variants: sel("variants"), models: sel("models"), limit: Number(f.elements.limit.value), samples: Number(f.elements.samples.value) };
  try {
    const j = await runJob("/api/decision/corpus/evaluate", body, "bm-corpus-job");
    B.lastCorpus = j.result;
    renderCorpus(j.result);
  } catch (err) { toast(err.message); }
}

function blockRow(name, b) {
  return `<tr><td>${esc(name)}</td><td class="num">${b.n}</td><td class="num">${rate(b.result_exact)}</td><td class="num">${rate(b.ast_exact)}</td><td class="num">${rate(b.answered)}</td>
    <td class="num">${rate(b.values)}</td><td class="num">${rate(b.correction)}</td><td class="num">${num(b.schema_linking?.recall)} / ${num(b.schema_linking?.precision)}</td><td class="num">${rate(b.navigation)}</td>
    <td>${Object.entries(b.status || {}).map(([k, v]) => `${k} ${v}`).join(", ")}</td><td class="num">${b.latency_ms ? `${b.latency_ms.p50} / ${b.latency_ms.p95}` : "–"}</td></tr>`;
}

function renderCorpus(r) {
  const head = `<tr><th></th><th class="num">n</th><th class="num">résultat exact</th><th class="num">AST exact</th><th class="num">« answered »</th><th class="num">valeurs</th><th class="num">orthographe</th><th class="num">liens schéma R / P</th><th class="num">navigation UML</th><th>statuts</th><th class="num">ms p50 / p95</th></tr>`;
  const per = r.models.map((m, mi) => {
    const s = m.summary;
    const group = (k, label) => `<details><summary>par ${label}</summary><table class="simple">${head}${Object.entries(s[k]).map(([n, b]) => blockRow(n, b)).join("")}</table></details>`;
    return `<div class="card"><b>${esc(m.model)}</b><table class="simple">${head}${blockRow("global", s.overall)}</table>
      ${group("by_split", "split")}${group("by_variant", "variante")}${group("by_intent", "intention")}${group("by_schema", "domaine")}
      <details><summary>Exemples (${m.examples.length})</summary><label class="check"><input type="checkbox" data-wrong="${mi}"> erreurs seulement</label><div data-ex="${mi}"></div></details></div>`;
  }).join("");
  const p = r.semantic_probes;
  $("bm-corpus-out").innerHTML = per +
    `<p>Sondes sémantiques (encodeur ${esc(p.encoder)}) : ${Object.entries(p.by_split || {}).map(([k, v]) => `${k} top-1 ${pct(v.top1)} · MRR ${num(v.mrr)} (n=${v.n})`).join(" ; ")}${p.ignored_non_schema_targets ? ` · ${p.ignored_non_schema_targets} cible(s) hors schéma ignorée(s)` : ""}</p>
    <p class="muted">Non mesurable : ${Object.entries(r.not_measurable).map(([k, v]) => `<b>${esc(k)}</b> — ${esc(v)}`).join(" ; ")} · mémoire max ${num(r.memory.max_rss_mb, 0)} Mo · ${num(r.elapsed_s, 1)} s</p>
    <ul class="muted">${r.caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul><button id="bm-corpus-export">Exporter le JSON</button>`;
  r.models.forEach((m, mi) => showExamples(mi, false));
}

function showExamples(mi, wrongOnly) {
  const el = $("bm-corpus-out").querySelector(`[data-ex="${mi}"]`);
  const ex = B.lastCorpus.models[mi].examples.filter((x) => !wrongOnly || !x.result_exact);
  new DataTable(el, { name: "exemples", pageSize: 15 }).set({
    columns: ["id", "variante", "question", "statut", "résultat", "AST", "DSL produit", "DSL attendu"],
    rows: ex.map((x) => [x.id, x.variant, x.question, x.status, x.result_exact ? "oui" : "non", x.ast_exact ? "oui" : "non", x.dsl || "", x.gold_dsl || ""]),
  });
}

// ------------------------------------------------------------------ assemblage
async function refreshModels() {
  B.models = await http.get("/api/decision/models");
  renderModels();
  await ctx.onModelsChanged();
}

export async function initBench(el, options = {}) {
  ctx = { ...ctx, ...options };
  el.innerHTML = '<span class="muted">Chargement…</span>';
  try {
    [B.models, B.corpus] = await Promise.all([http.get("/api/decision/models"), http.get("/api/decision/corpus")]);
  } catch (err) { el.innerHTML = `<div class="card">${esc(err.message)}</div>`; return; }
  el.innerHTML = `<div class="bench-grid">
    <div class="card"><div class="section-title">Modèles de décision</div><div id="bm-models"></div></div>
    <div class="card"><div class="section-title">Entraîner une politique (pointeur sur les actions autorisées)</div>${trainForm()}</div>
    <div class="card"><div class="section-title">Estimateur de taille</div>
      <form id="bm-est" class="form-grid">
        <label>Architecture <select name="arch">${Object.keys(B.models.architectures).map((a) => `<option ${a === "gru" ? "selected" : ""}>${a}</option>`).join("")}</select></label>
        <label>Encodeur Liquid <select name="encoder"><option value="">aucun</option><option>LFM2.5-Encoder-230M</option><option>LFM2.5-Encoder-350M</option></select></label>
        <label>Taille cachée <input name="hidden" type="number" value="64" min="1" max="1024"></label>
        <label>Couches <input name="layers" type="number" value="1" min="1" max="6"></label>
        <label class="wide">Grille de tailles cachées <input name="grid" value="32,64,128,256"></label>
        <div class="wide row"><button type="submit">Estimer</button></div></form><div id="bm-est-out"></div></div>
  </div>
  <div class="card"><div class="section-title">Decision Playground — expériences A–H (données synthétiques internes, enseignant heuristique)</div>${playForm()}</div>
  <div class="card"><div class="section-title">Benchmark externe (neurosymbolic_benchmark)</div><div id="bm-corpus-wrap">${corpusForm()}</div></div>`;
  renderModels();
  el.addEventListener("submit", (e) => {
    if (e.target.id === "bm-train") train(e);
    else if (e.target.id === "bm-est") estimate(e);
    else if (e.target.id === "bm-play") play(e);
    else if (e.target.id === "bm-corpus") corpusEval(e);
  });
  el.addEventListener("click", async (e) => {
    const t = e.target;
    try {
      if (t.dataset.cancel) await http.post(`/api/jobs/${t.dataset.cancel}/cancel`);
      else if (t.dataset.delmodel) { await http.del(`/api/decision/models/${encodeURIComponent(t.dataset.delmodel)}`); await refreshModels(); }
      else if (t.id === "bm-play-export") download("decision_playground.json", JSON.stringify(B.lastPlay, null, 2), "application/json");
      else if (t.id === "bm-corpus-export") download("benchmark_externe.json", JSON.stringify(B.lastCorpus, null, 2), "application/json");
      else if (t.id === "bm-import") {
        const schemas = [...el.querySelectorAll('input[name="imp"]:checked')].map((x) => x.value);
        if (!schemas.length) return toast("Cocher au moins un domaine.");
        const r = await http.post("/api/decision/corpus/import", { schemas });
        toast(`Importé : ${r.imported.join(", ")} — sélectionnable dans le sélecteur de schéma.`, "info");
        const { refreshSchemas } = await import("./common.js");
        await refreshSchemas();
      }
    } catch (err) { toast(err.message); }
  });
  el.addEventListener("change", (e) => {
    if (e.target.dataset.wrong !== undefined) showExamples(Number(e.target.dataset.wrong), e.target.checked);
  });
  estimate();
}

