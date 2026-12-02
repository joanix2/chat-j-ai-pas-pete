// Onglet Décision : grammaire, graphe statique / réseau dynamique des actions, modèles de décision interchangeables,
// génération (libre, conditionnée, manuelle) pas à pas avec probabilités, AST, SQL, exécution, export, benchmark.
import { GrammarGraph } from "./grammar_graph.js";
import { AstTree } from "./ast_tree.js";
import {
  $, esc, http, request, ApiError, toast, initShell, shell, DataTable, codeBlock, tabLinks, setQuestionProvider,
  statusBadge, fmtMs,
} from "./common.js";
import { initBench } from "./decision_bench.js";

const api = {
  compile: (g) => http.post("/api/grammar/compile", g),
  graph: (g) => http.post("/api/grammar/graph", g),
  init: (p) => http.post("/api/transition/init", p),
  actions: (p) => http.post("/api/transition/actions", p),
  step: (p) => http.post("/api/transition/step", p),
  generate: (p) => http.post("/api/generate", p),
  answer: (p) => http.post("/api/answer", p),
  examples: () => http.get("/api/examples"),
  async exportDataset(params, format) {
    const res = await request("POST", "/api/export", { ...params, format });
    const name = /filename="([^"]+)"/.exec(res.headers.get("Content-Disposition") || "")?.[1] || `dataset.${format}`;
    return { blob: await res.blob(), name };
  },
};
setQuestionProvider(() => $("p-question").value);

const S = {
  examples: [],
  models: [],
  start: null, // symbole initial choisi explicitement (sinon : @start / première règle)
  compiled: null,
  rules: new Map(),
  extraDiagnostics: [],
  mode: "generated", // "generated" | "manual"
  result: null,
  index: 0,
  step: 0,
  view: "derivation", // "derivation" | "ast"
  graphView: "static",
  manual: null,
  playTimer: null,
  compileToken: 0,
};

// ---------------------------------------------------------------- utilitaires
function reportError(e) {
  if (e instanceof ApiError) {
    S.extraDiagnostics = e.diagnostics.length ? [] : [{ severity: "error", code: "API", message: e.message }];
    if (e.diagnostics.length) renderDiagnostics(e.diagnostics);
    else renderDiagnostics();
  }
  toast(e.message || String(e));
}

function grammarRequest() {
  return { grammar: $("grammar-input").value, start: S.start };
}

function parseWeights() {
  const raw = $("p-weights").value.trim();
  if (!raw) return {};
  try {
    const w = JSON.parse(raw);
    if (w === null || typeof w !== "object" || Array.isArray(w)) throw new Error();
    return w;
  } catch {
    throw new Error("Pondérations : objet JSON attendu, ex. {\"Table#0\": 3}");
  }
}

function setWeight(productionId, value) {
  const w = parseWeights();
  if (value === "" || Number.isNaN(Number(value))) delete w[productionId];
  else w[productionId] = Number(value);
  $("p-weights").value = Object.keys(w).length ? JSON.stringify(w) : "";
}

function decisionParams() {
  const question = $("p-question").value.trim() || null;
  const model = $("p-model").value || "random";
  return {
    question, model, greedy: $("p-greedy").checked,
    neural_id: model === "neural" ? $("p-neural").value || null : null,
  };
}

function formParams() {
  const seed = $("p-seed").value;
  return {
    ...grammarRequest(),
    ...decisionParams(),
    count: Number($("p-count").value) || 1,
    max_depth: Number($("p-depth").value),
    max_nodes: Number($("p-nodes").value) || 200,
    seed: seed === "" ? null : Number(seed),
    weights: parseWeights(),
    execute: $("p-execute").checked,
  };
}

function partialExpression(tree, k) {
  const parts = [];
  (function walk(n) {
    if (n.created > k) return;
    if (n.type === "terminal") parts.push(n.name);
    else if (n.expanded == null || n.expanded > k) parts.push(`‹${n.name}›`);
    else n.children.forEach(walk);
  })(tree);
  return parts.join(" ");
}

function subExpression(n) {
  const parts = [];
  (function walk(x) {
    if (x.type === "terminal" || x.type === "token") parts.push(x.name ?? x.value);
    else if (x.children?.length) x.children.forEach(walk);
    else if (x.value != null) parts.push(x.value);
  })(n);
  return parts.join(" ");
}

const currentGen = () => (S.mode === "generated" && S.result ? S.result.generations[S.index] : null);

// ---------------------------------------------------------------- composants
const graph = new GrammarGraph($("graph-svg"), { onSelect: inspectGraphNode });
const tree = new AstTree($("tree-svg"), { onSelect: inspectTreeNode });

// ---------------------------------------------------------------- éditeur
function renderGutter(diagnostics = S.compiled?.diagnostics || []) {
  const lines = $("grammar-input").value.split("\n").length;
  const marks = new Map();
  for (const d of diagnostics) {
    if (!d.line || d.severity === "info") continue;
    const cur = marks.get(d.line);
    if (!cur || (d.severity === "error" && cur.severity !== "error")) marks.set(d.line, d);
  }
  $("gutter").innerHTML = Array.from({ length: lines }, (_, i) => {
    const m = marks.get(i + 1);
    return `<div${m ? ` class="${m.severity === "error" ? "err" : "warn"}" title="${esc(m.message)}"` : ""}>${i + 1}</div>`;
  }).join("");
  $("gutter").scrollTop = $("grammar-input").scrollTop;
}

function jumpToLine(line) {
  const ta = $("grammar-input");
  const lines = ta.value.split("\n");
  const offset = lines.slice(0, line - 1).reduce((s, l) => s + l.length + 1, 0);
  ta.focus();
  ta.setSelectionRange(offset, offset + (lines[line - 1] || "").length);
  ta.scrollTop = Math.max(0, (line - 4) * 18);
}

function renderDiagnostics(extra) {
  const diags = [...(extra || S.compiled?.diagnostics || []), ...S.extraDiagnostics];
  const errors = diags.filter((d) => d.severity === "error").length;
  const warnings = diags.filter((d) => d.severity === "warning").length;
  const badge = $("diag-count");
  badge.textContent = errors || warnings || diags.length;
  badge.className = "count" + (errors ? " err" : warnings ? " warn" : "");
  $("tab-diagnostics").innerHTML = diags.length
    ? diags.map((d) => `<div class="diag ${d.severity}" data-line="${d.line || ""}"><span class="sev">${d.severity === "error" ? "erreur" : d.severity === "warning" ? "alerte" : "info"}</span>` +
      `<span class="loc">${d.line ? `L${d.line}${d.column ? ":" + d.column : ""}` : ""}</span><span>${esc(d.message)}</span></div>`).join("")
    : '<span class="muted">Aucun diagnostic.</span>';
}

$("tab-diagnostics").addEventListener("click", (e) => {
  const line = Number(e.target.closest(".diag")?.dataset.line);
  if (line) jumpToLine(line);
});

let compileTimer = null;
function scheduleCompile() {
  clearTimeout(compileTimer);
  compileTimer = setTimeout(compileNow, 350);
}

async function compileNow() {
  const token = ++S.compileToken;
  const req = grammarRequest();
  try {
    const [compiled, g] = await Promise.all([api.compile(req), api.graph(req)]);
    if (token !== S.compileToken) return;
    S.compiled = compiled;
    S.rules = new Map(compiled.rules.map((r) => [r.name, r]));
    const sel = $("start-select");
    sel.innerHTML = compiled.rules.map((r) => `<option>${esc(r.name)}</option>`).join("");
    if (compiled.start) sel.value = compiled.start;
    if (S.start && !S.rules.has(S.start)) S.start = null;
    const errors = compiled.diagnostics.filter((d) => d.severity === "error").length;
    const warns = compiled.diagnostics.filter((d) => d.severity === "warning").length;
    const status = $("compile-status");
    status.textContent = errors ? `✗ ${errors} erreur(s)` : `✓ ${compiled.rules.length} règle(s)${warns ? `, ${warns} alerte(s)` : ""}`;
    status.className = "status " + (errors ? "err" : "ok");
    renderGutter();
    renderDiagnostics();
    graph.setData(g);
    $("graph-info").textContent = `${g.nodes.filter((n) => n.kind === "nonterminal").length} NT · ${g.nodes.filter((n) => n.kind === "production").length} prod. · ${g.nodes.filter((n) => n.kind === "terminal").length} term.`;
    renderOverlay();
  } catch (e) {
    if (token === S.compileToken) reportError(e);
  }
}

// ---------------------------------------------------------------- inspecteurs
function inspectGraphNode(n) {
  const box = $("graph-inspector");
  if (!n) { box.innerHTML = ""; return; }
  const weights = (() => { try { return parseWeights(); } catch { return {}; } })();
  const weightInput = (p) => `<input type="number" min="0" step="any" placeholder="1" data-weight="${esc(p.id)}" value="${weights[p.id] ?? ""}" title="Poids de tirage">`;
  if (n.kind === "nonterminal") {
    const r = S.rules.get(n.rule);
    const tags = [
      n.start ? '<span class="tag ok">initial</span>' : "",
      n.recursive ? '<span class="tag rec">récursif</span>' : "",
      n.undefined ? '<span class="tag bad">non défini</span>' : "",
      !n.undefined && n.productive === false ? '<span class="tag bad">non productif</span>' : "",
      !n.undefined && n.reachable === false ? '<span class="tag">inaccessible</span>' : "",
    ].join("");
    box.innerHTML = `<div class="inspector-title">${esc(n.rule)} ${tags}</div>` +
      `<dl class="kv"><dt>profondeur min.</dt><dd>${n.min_depth ?? "∞"}</dd><dt>nœuds min.</dt><dd>${n.min_nodes ?? "∞"}</dd></dl>` +
      (r ? `<ul class="prod-list">${r.productions.map((p) => `<li class="${p.recursive ? "rec" : ""}"><span>${esc(p.id)}</span><span>${esc(p.text)}${p.label ? ` → ${esc(p.label)}` : ""}</span>${weightInput(p)}</li>`).join("")}</ul>` : "");
  } else if (n.kind === "production") {
    box.innerHTML = `<div class="inspector-title">${esc(n.production_id)} ${n.recursive ? '<span class="tag rec">récursive</span>' : ""}</div>` +
      `<div style="font-family:var(--mono)">${esc(n.rule)} ::= ${esc(n.text)}</div>` +
      `<dl class="kv"><dt>étiquette AST</dt><dd>${esc(n.ast_label ?? "—")}</dd><dt>poids</dt><dd>${weightInput({ id: n.production_id })}</dd></dl>`;
  } else {
    const users = graphUsers(n.id);
    box.innerHTML = `<div class="inspector-title">Terminal ${esc(n.label)}</div><div class="muted">Utilisé dans : ${users.map(esc).join(", ") || "—"}</div>`;
  }
}

function graphUsers(id) {
  return graph.links.filter((l) => l.tid === id).map((l) => l.sid.replace("prod:", ""));
}

$("graph-inspector").addEventListener("change", (e) => {
  const id = e.target.dataset?.weight;
  if (!id) return;
  try { setWeight(id, e.target.value); } catch (err) { toast(err.message); }
});

function inspectTreeNode(n) {
  const box = $("tree-inspector");
  if (!n) { box.innerHTML = '<span class="muted">Sélectionner un nœud pour l\'inspecter.</span>'; return; }
  const ast = S.view === "ast" && S.mode === "generated";
  const rows = ast
    ? [["id", n.id], ["type", n.type], ["valeur", n.value ?? "—"], ["production", n.production ?? "—"], ["enfants", n.children.length], ["expression", subExpression(n)]]
    : [["id", n.id], ["type", n.type === "terminal" ? "terminal" : "non-terminal"], ["symbole", n.name], ["production", n.production ? `${n.production} : ${productionText(n.production)}` : "— (en attente)"],
      ["profondeur", n.depth], ["créé à l'étape", n.created], ["développé à l'étape", n.expanded ?? "—"], ["enfants", n.children.length], ["expression", subExpression(n)]];
  box.innerHTML = `<div class="inspector-title">${esc(ast ? n.type : n.name)}</div><dl class="kv">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`;
}

function productionText(pid) {
  const rule = pid.slice(0, pid.lastIndexOf("#"));
  return S.rules.get(rule)?.productions.find((p) => p.id === pid)?.text ?? "";
}

// ---------------------------------------------------------------- rendu génération / manuel
function stepCount(g) { return g.trajectory.length; }

function currentView() {
  if (S.mode === "manual") {
    const st = S.manual.resp.state;
    return { derivation: st.tree, ast: null, expression: st.expression, json: { tree: st.tree, ast: null, generation: S.manual.resp } };
  }
  const g = currentGen();
  if (!g) return null;
  const partial = S.step < stepCount(g);
  return {
    derivation: g.tree, ast: g.ast, json: { tree: g.tree, ast: g.ast, generation: g },
    expression: partial ? partialExpression(g.tree, S.step) : g.expression,
  };
}

function renderAll({ fit = true } = {}) {
  renderNav();
  renderTree(fit);
  renderStepBar();
  renderBottom();
  renderOverlay();
}

function renderNav() {
  const n = S.result?.generations.length ?? 0;
  $("tree-nav").textContent = S.mode === "manual" ? "manuel" : n ? `${S.index + 1} / ${n}` : "0 / 0";
  $("tree-prev").disabled = S.mode === "manual" || S.index <= 0;
  $("tree-next").disabled = S.mode === "manual" || S.index >= n - 1;
  const g = currentGen();
  $("tab-ast").disabled = !(g && g.ast);
  if (!(g && g.ast) && S.view === "ast") S.view = "derivation";
  $("tab-ast").classList.toggle("active", S.view === "ast");
  $("tab-derivation").classList.toggle("active", S.view === "derivation");
}

function renderTree(fit) {
  const v = currentView();
  if (!v) { tree.setTree(null, "derivation"); return; }
  if (S.view === "ast" && v.ast) { tree.setTree(v.ast, "ast", { fit }); return; }
  tree.setTree(v.derivation, "derivation", { fit, keepCollapsed: !fit, ...stepOptions() });
}

function stepOptions() {
  if (S.mode === "manual") return { focusId: S.manual.resp.state.focus };
  const g = currentGen();
  return S.step < stepCount(g) ? { step: S.step, focusId: g.trajectory[S.step].node_id } : {};
}

function renderStepBar() {
  const g = currentGen();
  const enabled = !!g;
  const n = g ? stepCount(g) : 0;
  for (const id of ["step-first", "step-prev", "step-play", "step-next", "step-last", "step-range"]) $(id).disabled = !enabled;
  $("step-range").max = n;
  $("step-range").value = S.step;
  $("step-label").textContent = g ? `${S.step} / ${n}` : S.mode === "manual" ? `${S.manual.resp.state.trajectory.length}` : "–";
  if (g) {
    $("step-first").disabled = $("step-prev").disabled = S.step <= 0;
    $("step-next").disabled = $("step-last").disabled = S.step >= n;
  }
}

function setStep(k, { fromPlay = false } = {}) {
  const g = currentGen();
  if (!g) return;
  if (!fromPlay) stopPlay();
  S.step = Math.max(0, Math.min(stepCount(g), k));
  if (S.step < stepCount(g) && S.view === "ast") S.view = "derivation";
  renderNav();
  renderTree(false);
  renderStepBar();
  renderBottom();
  renderOverlay();
}

function stopPlay() {
  clearInterval(S.playTimer);
  S.playTimer = null;
  $("step-play").textContent = "▶";
}

function togglePlay() {
  const g = currentGen();
  if (!g) return;
  if (S.playTimer) return stopPlay();
  if (S.step >= stepCount(g)) setStep(0);
  $("step-play").textContent = "⏸";
  S.playTimer = setInterval(() => {
    if (S.step >= stepCount(g)) return stopPlay();
    setStep(S.step + 1, { fromPlay: true });
  }, 550);
}

function renderOverlay() {
  if (S.graphView !== "dynamic") { graph.setOverlay(null); return; }
  const g = currentGen();
  if (g) {
    const k = S.step, n = stepCount(g);
    const counts = {};
    for (const s of g.trajectory.slice(0, k)) if (s.selected.production_id) counts[s.selected.production_id] = (counts[s.selected.production_id] || 0) + 1;
    const next = k < n ? g.trajectory[k] : null;
    graph.setOverlay({ focusRule: next?.kind === "production" ? next.rule : null, available: next?.available.filter((a) => a.production_id).map((a) => a.production_id) || [], chosen: next?.selected.production_id, counts });
  } else if (S.mode === "manual") {
    const r = S.manual.resp, counts = {};
    for (const p of r.state.trajectory) if (S.rules.has(p.slice(0, p.lastIndexOf("#")))) counts[p] = (counts[p] || 0) + 1;
    graph.setOverlay({ focusRule: r.state.pending[0]?.[1], available: r.actions.filter((a) => a.production_id).map((a) => a.production_id), chosen: null, counts });
  } else graph.setOverlay(null);
}

// ---------------------------------------------------------------- panneau inférieur
function renderBottom() {
  const v = currentView();
  const g = currentGen();
  $("expression-big").innerHTML = v ? (v.expression ? esc(v.expression) : '<span class="muted">(expression vide)</span>') : '<span class="muted">Aucune génération.</span>';
  $("expr-list").innerHTML = S.result && S.mode === "generated"
    ? S.result.generations.map((x, i) => `<li data-i="${i}" class="${i === S.index ? "active" : ""}"><span class="n">${i + 1}</span>${esc(x.expression) || "<i>(vide)</i>"}</li>`).join("")
    : "";
  renderJson(v);
  if (S.mode === "manual") renderManualTrajectory();
  else renderTrajectory(g);
  renderSql();
}

// ---------------------------------------------------------------- SQL et résultats
const sqlTable = { el: null, table: null };
function renderSql() {
  const box = $("tab-sql");
  const comp = S.mode === "manual" ? S.manual?.resp.compiled : currentGen()?.compiled;
  if (!comp) {
    box.innerHTML = `<span class="muted">${S.mode === "manual" ? "Terminer la dérivation pour compiler l'AST." : "Aucun AST compilé (la grammaire n'a peut-être pas de règles « -> Label »)."}</span>`;
    return;
  }
  if (!comp.ok) { box.innerHTML = `<div class="card" style="border-color:var(--danger)">Compilation impossible : ${esc(comp.error)}</div>`; return; }
  let html = "";
  if (comp.target === "arithmetic") html += `<div class="card">Expression : <code>${esc(comp.expression)}</code> = <b>${esc(comp.value)}</b></div>`;
  else {
    html += codeBlock(comp.text, "sql", { label: "SQL (paramètres nommés)" });
    if (comp.params && Object.keys(comp.params).length) html += codeBlock(JSON.stringify(comp.params, null, 2), "json", { label: "paramètres" });
    if (comp.execution_error) html += `<div class="card" style="border-color:var(--danger)">${esc(comp.execution_error)}</div>`;
    if (comp.result) html += `<div class="section-title">Résultat (base du schéma actif, lecture seule)</div><div id="sql-result-table"></div>`;
    else if (!comp.execution_error) html += '<p class="muted">Non exécuté (cocher « exécuter le SQL »).</p>';
  }
  if (S.mode === "generated" && S.result?.model && !S.models.find((m) => m.name === S.result.model)?.conditioned)
    html = `<div class="card" style="border-color:var(--warn)">Modèle non conditionné (${esc(S.result.model)}) : ce programme explore la grammaire, ce n'est pas une réponse à une question.</div>` + html;
  box.innerHTML = html;
  if (comp.result) new DataTable($("sql-result-table"), { name: "resultats", pageSize: 20 }).set(comp.result);
}

function renderJson(v = currentView()) {
  const kind = $("json-kind").value;
  const data = v ? v.json[kind] : null;
  $("json-view").textContent = data ? JSON.stringify(data, null, 2) : kind === "ast" && v ? "// aucune règle de transformation AST dans cette grammaire" : "";
}

function renderTrajectory(g) {
  const box = $("tab-trajectory");
  if (!g) { box.innerHTML = '<span class="muted">Aucune trajectoire. Générer un arbre pour voir les décisions successives.</span>'; return; }
  const k = S.step, n = stepCount(g);
  const cur = k < n ? g.trajectory[k] : null;
  const head = cur
    ? `<div style="margin-bottom:6px">Prochaine décision (étape ${k + 1}/${n}) : décider <b>${esc(cur.rule)}</b> (nœud ${cur.node_id}) — ${cur.available.length} action(s) autorisée(s), ${cur.forbidden.length} interdite(s), choisie : <b class="sel" style="color:var(--focus)">${esc(cur.selected.label)}</b></div>`
    : `<div style="margin-bottom:6px">Dérivation complète : ${n} décision(s), profondeur ${g.depth}, ${g.node_count} nœuds, graine ${g.seed}.</div>`;
  const prob = (p) => (p == null ? "" : `${(100 * p).toFixed(1)} %<span class="prob" style="width:${Math.round(40 * p)}px"></span>`);
  const rows = g.trajectory.map((s, i) => {
    const cls = ["clickable", i === k ? "current" : ""].join(" ");
    const order = s.available.map((a, j) => j);
    if (s.probabilities) order.sort((a, b) => s.probabilities[b] - s.probabilities[a]);
    const avail = order.slice(0, 8).map((j) => {
      const a = s.available[j], p = s.probabilities ? ` ${(100 * s.probabilities[j]).toFixed(0)}%` : "";
      return j === s.selected_index ? `<span class="sel">${esc(a.label)}${p}</span>` : `<span title="${esc(a.id)}">${esc(a.label)}${p}</span>`;
    }).join(" · ") + (s.available.length > 8 ? ` · … (${s.available.length})` : "");
    const forb = s.forbidden.length ? `<span title="${esc(s.forbidden.slice(0, 12).map((f) => `${f.label} : ${f.reason}`).join("\n"))}">${s.forbidden.length}</span>` : "0";
    const sp = s.probabilities ? s.probabilities[s.selected_index] : null;
    return `<tr class="${cls}" data-step="${i}" style="${i > k ? "opacity:.55" : ""}"><td>${s.step}</td><td>${esc(s.rule)}#${s.node_id}</td><td><span class="tag">${s.kind === "candidate" ? "symbole" : "production"}</span>${esc(s.selected.label)}</td><td>${prob(sp)}</td><td>${avail}</td><td>${forb}</td><td>${s.node_depth}/${s.depth}</td><td>${s.node_count}</td></tr>`;
  }).join("");
  box.innerHTML = head + `<table class="traj"><thead><tr><th>#</th><th>nœud</th><th>action choisie</th><th>p(choix)</th><th>actions autorisées (probabilité du modèle)</th><th title="actions interdites par le moteur (survol : raisons)">interdites</th><th>prof.</th><th>nœuds</th></tr></thead><tbody>${rows}</tbody></table>`;
  box.querySelector("tr.current")?.scrollIntoView({ block: "nearest" });
}

$("tab-trajectory").addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-step]");
  if (tr && S.mode === "generated") setStep(Number(tr.dataset.step));
  const btn = e.target.closest("button[data-action]");
  if (btn) manualStep(btn.dataset.action);
  if (e.target.closest("#manual-undo")) manualUndo();
  if (e.target.closest("#manual-random")) {
    const acts = S.manual.resp.actions;
    if (acts.length) manualStep(acts[Math.floor(Math.random() * acts.length)].id);
  }
});

$("expr-list").addEventListener("click", (e) => {
  const li = e.target.closest("li[data-i]");
  if (li) selectTree(Number(li.dataset.i));
});

for (const tab of document.querySelectorAll(".tab")) {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.toggle("active", c.id === `tab-${tab.dataset.tab}`));
  });
}

function showBottomTab(name) {
  document.querySelector(`.tab[data-tab="${name}"]`).click();
}

$("json-kind").addEventListener("change", () => renderJson());
$("json-copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("json-view").textContent); } catch { toast("Copie impossible"); }
});

// ---------------------------------------------------------------- génération
function selectTree(i) {
  const n = S.result?.generations.length ?? 0;
  if (S.mode !== "generated" || !n) return;
  stopPlay();
  S.index = Math.max(0, Math.min(n - 1, i));
  S.step = stepCount(S.result.generations[S.index]);
  renderAll();
  inspectTreeNode(null);
}

async function generate(e) {
  e?.preventDefault();
  let params;
  try { params = formParams(); } catch (err) { return toast(err.message); }
  const btn = $("btn-generate");
  btn.disabled = true;
  try {
    S.result = await api.generate(params);
    S.mode = "generated";
    S.manual = null;
    S.extraDiagnostics = [];
    $("p-seed").placeholder = `dernière : ${S.result.seed}`;
    stopPlay();
    S.index = 0;
    S.step = stepCount(S.result.generations[0]);
    renderDiagnostics();
    renderAll();
    inspectTreeNode(null);
  } catch (err) {
    reportError(err);
    showBottomTab("diagnostics");
  } finally {
    btn.disabled = false;
  }
}

async function exportDataset(format) {
  let params;
  try { params = formParams(); } catch (err) { return toast(err.message); }
  if (params.seed == null && S.result) params.seed = S.result.seed; // exporte ce qui est affiché
  params.include_grammar = $("p-include-grammar").checked;
  try {
    const { blob, name } = await api.exportDataset(params, format);
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
    a.click();
    URL.revokeObjectURL(a.href);
  } catch (err) { reportError(err); }
}

// ---------------------------------------------------------------- mode manuel
function manualParams() {
  const p = formParams();
  // la question (si fournie) conditionne les fournisseurs @input.* et les explications du modèle heuristique
  return { grammar: p.grammar, start: p.start, max_depth: p.max_depth, max_nodes: p.max_nodes, question: p.question, explain: !!p.question };
}

async function manualStart() {
  try {
    stopPlay();
    const params = manualParams();
    S.manual = { params, resp: await api.init(params) };
    S.mode = "manual";
    S.view = "derivation";
    renderAll();
    showBottomTab("trajectory");
  } catch (err) { reportError(err); showBottomTab("diagnostics"); }
}

async function manualStep(action) {
  const m = S.manual;
  try {
    m.resp = await api.step({ ...m.params, trajectory: m.resp.state.trajectory, action });
    renderAll({ fit: false });
  } catch (err) { reportError(err); }
}

async function manualUndo() {
  const m = S.manual, traj = m.resp.state.trajectory.slice(0, -1);
  if (m.resp.state.trajectory.length === 0) return;
  try {
    m.resp = await api.actions({ ...m.params, trajectory: traj });
    renderAll({ fit: false });
  } catch (err) { reportError(err); }
}

function renderManualTrajectory() {
  const { resp } = S.manual;
  const st = resp.state;
  const focus = st.pending[0];
  const weights = resp.actions.map((a) => a.explanation?.weight ?? null);
  const total = weights.every((w) => w != null) ? weights.reduce((x, y) => x + y, 0) : 0;
  const buttons = resp.actions.map((a, i) => {
    const p = total ? ` · ${(100 * weights[i] / total).toFixed(0)} %` : "";
    const why = a.explanation ? `\n${Object.entries(a.explanation.factors || {}).map(([k, v]) => `${k} ×${v}`).join("\n")}` : "";
    return `<button class="action-btn" data-action="${esc(a.id)}" title="${esc(a.id)}${esc(why)}">${esc(a.label)}${p}</button>`;
  }).join("");
  const forbidden = (resp.forbidden || []).slice(0, 30).map((f) => `<li><code>${esc(f.label)}</code> — ${esc(f.reason)}</li>`).join("");
  const done = st.trajectory.map((p, i) => `<tr><td>${i + 1}</td><td>${esc(p)}</td><td>${esc(productionText(p))}</td></tr>`).join("");
  $("tab-trajectory").innerHTML =
    `<div style="margin-bottom:6px"><b>Dérivation manuelle</b> — profondeur ${st.depth}/${st.budget?.max_depth ?? "?"}, ${st.nodes}/${st.budget?.max_nodes ?? "?"} nœuds. ` +
    (st.terminal ? "<b>État terminal : arbre complet</b> (voir SQL &amp; résultats). " : focus ? `Décider <b>${esc(focus[1])}</b> (nœud ${focus[0]}) : ` : "") +
    (resp.dead_end ? '<span class="badge bad">impasse : aucune action ne mène à un arbre complet</span>' : "") + `</div>` +
    (total ? '<div class="muted" style="margin-bottom:4px">Pourcentages : distribution du modèle heuristique conditionné par la question (survol : facteurs).</div>' : "") +
    `<div style="margin-bottom:8px">${buttons}</div>` +
    (forbidden ? `<details style="margin-bottom:8px"><summary>${resp.forbidden.length} action(s) interdite(s) par le moteur</summary><ul>${forbidden}</ul></details>` : "") +
    `<div style="margin-bottom:8px"><button id="manual-random" ${st.terminal ? "disabled" : ""}>Action aléatoire</button> <button id="manual-undo" ${st.trajectory.length ? "" : "disabled"}>Annuler</button></div>` +
    `<table class="traj"><thead><tr><th>#</th><th>production appliquée</th><th>corps</th></tr></thead><tbody>${done}</tbody></table>`;
}

// ---------------------------------------------------------------- mise en page
function setupResizers() {
  const root = document.documentElement;
  const saved = JSON.parse(localStorage.getItem("gp-layout") || "{}");
  for (const [k, v] of Object.entries(saved)) root.style.setProperty(k, v);
  for (const handle of document.querySelectorAll(".resizer")) {
    handle.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      handle.setPointerCapture(e.pointerId);
      handle.classList.add("dragging");
      const kind = handle.dataset.resize;
      const move = (ev) => {
        const ws = $("workspace").getBoundingClientRect();
        let name, value;
        if (kind === "left") { name = "--left-w"; value = Math.min(Math.max(ev.clientX, 220), ws.width * 0.5); }
        else if (kind === "right") { name = "--right-w"; value = Math.min(Math.max(ws.right - ev.clientX, 260), ws.width * 0.55); }
        else { name = "--bottom-h"; value = Math.min(Math.max(ws.bottom - ev.clientY, 80), ws.height * 0.7); }
        root.style.setProperty(name, `${Math.round(value)}px`);
      };
      const up = () => {
        handle.classList.remove("dragging");
        handle.removeEventListener("pointermove", move);
        handle.removeEventListener("pointerup", up);
        const layout = {};
        for (const k of ["--left-w", "--right-w", "--bottom-h"]) if (root.style.getPropertyValue(k)) layout[k] = root.style.getPropertyValue(k);
        localStorage.setItem("gp-layout", JSON.stringify(layout));
      };
      handle.addEventListener("pointermove", move);
      handle.addEventListener("pointerup", up);
    });
  }
}

function setGraphView(view) {
  S.graphView = view;
  graph.setView(view);
  $("view-static").classList.toggle("active", view === "static");
  $("view-dynamic").classList.toggle("active", view === "dynamic");
  renderOverlay();
}

function setTreeView(view) {
  if (view === "ast" && !currentGen()?.ast) return;
  S.view = view;
  if (view === "ast") S.step = stepCount(currentGen());
  renderAll();
  inspectTreeNode(null);
}

// ---------------------------------------------------------------- événements
function bind() {
  const input = $("grammar-input");
  input.addEventListener("input", () => { renderGutter(); scheduleCompile(); });
  input.addEventListener("scroll", () => { $("gutter").scrollTop = input.scrollTop; });
  input.addEventListener("keydown", (e) => {
    if (e.key !== "Tab") return;
    e.preventDefault();
    input.setRangeText("    ", input.selectionStart, input.selectionEnd, "end");
    input.dispatchEvent(new Event("input"));
  });
  $("example-select").addEventListener("change", (e) => {
    const ex = S.examples.find((x) => x.id === e.target.value);
    if (!ex) return;
    applyExample(ex);
    loadAndGenerate();
  });
  $("start-select").addEventListener("change", (e) => { S.start = e.target.value; compileNow(); });
  $("gen-form").addEventListener("submit", generate);
  $("btn-manual").addEventListener("click", manualStart);
  $("btn-export-json").addEventListener("click", () => exportDataset("json"));
  $("btn-export-jsonl").addEventListener("click", () => exportDataset("jsonl"));

  $("btn-answer").addEventListener("click", answerPipeline);
  $("p-model").addEventListener("change", (e) => { $("p-neural-wrap").hidden = e.target.value !== "neural"; });

  $("view-static").addEventListener("click", () => setGraphView("static"));
  $("view-dynamic").addEventListener("click", () => setGraphView("dynamic"));
  $("reach-dir").addEventListener("change", (e) => graph.setReachMode(e.target.value));
  $("graph-fit").addEventListener("click", () => graph.fit());
  $("graph-relayout").addEventListener("click", () => graph.relayout());

  $("tab-derivation").addEventListener("click", () => setTreeView("derivation"));
  $("tab-ast").addEventListener("click", () => setTreeView("ast"));
  $("tree-prev").addEventListener("click", () => selectTree(S.index - 1));
  $("tree-next").addEventListener("click", () => selectTree(S.index + 1));
  $("tree-expand").addEventListener("click", () => tree.expandAll());
  $("tree-collapse").addEventListener("click", () => tree.collapseAll());
  $("tree-fit").addEventListener("click", () => tree.fit());

  $("step-first").addEventListener("click", () => setStep(0));
  $("step-prev").addEventListener("click", () => setStep(S.step - 1));
  $("step-next").addEventListener("click", () => setStep(S.step + 1));
  $("step-last").addEventListener("click", () => setStep(Infinity));
  $("step-play").addEventListener("click", togglePlay);
  $("step-range").addEventListener("input", (e) => setStep(Number(e.target.value)));
}

function applyExample(ex) {
  $("grammar-input").value = ex.grammar;
  S.start = null;
  $("p-weights").value = Object.keys(ex.weights || {}).length ? JSON.stringify(ex.weights) : "";
}

async function loadAndGenerate() {
  await compileNow();
  graph.fit();
  await generate();
}

// ---------------------------------------------------------------- pipeline complet (comme le Chat)
async function answerPipeline() {
  const q = $("p-question").value.trim();
  if (!q) return toast("Saisir une question.");
  const p = decisionParams();
  const btn = $("btn-answer");
  btn.disabled = true;
  showBottomTab("pipeline");
  $("tab-pipeline").innerHTML = '<span class="muted">Pipeline en cours…</span>';
  try {
    const r = await api.answer({ question: q, model: p.model === "weighted" ? "weighted" : p.model, greedy: p.greedy, neural_id: p.neural_id, schema_name: shell.active });
    const steps = r.pipeline.map((s) => `<tr><td>${esc(s.label)}</td><td>${esc(s.status)}</td><td class="num">${fmtMs(s.ms)}</td></tr>`).join("");
    $("tab-pipeline").innerHTML = `<div class="row">${statusBadge(r.status)}<b>${esc(r.reformulation || "Pas de programme")}</b><span class="muted">${fmtMs(r.total_ms)}</span><span class="spacer"></span>${tabLinks(q, "decision")}</div>
      ${(r.warnings || []).map((w) => `<div class="card" style="border-color:var(--warn)">${esc(w)}</div>`).join("")}
      ${r.clarification ? `<div class="card">Clarification : ${esc(r.clarification)}</div>` : ""}
      <div class="bench-grid"><div><table class="simple"><tr><th>étape</th><th>statut</th><th class="num">durée</th></tr>${steps}</table></div>
      <div>${r.program ? codeBlock(r.program.dsl, "dsl", { label: "DSL" }) + (r.program.sql ? codeBlock(r.program.sql, "sql", { label: "SQL" }) : "") : ""}</div></div>
      <div id="pipe-result"></div>`;
    if (r.result?.kind === "table") new DataTable($("pipe-result"), { name: "resultats" }).set(r.result);
    else if (r.result?.kind === "value") $("pipe-result").innerHTML = `<div class="card">Valeur : <b>${esc(r.result.value)}</b></div>`;
    // la trajectoire retenue est rejouable dans le mode manuel de la grammaire correspondante
    if (r.grammar && S.examples.some((x) => x.id === r.grammar)) {
      const ex = S.examples.find((x) => x.id === r.grammar);
      if ($("example-select").value !== ex.id) { $("example-select").value = ex.id; applyExample(ex); await compileNow(); }
      S.manual = { params: manualParams(), resp: await api.actions({ ...manualParams(), trajectory: r.trajectory }) };
      S.mode = "manual";
      S.view = "derivation";
      renderAll();
    }
  } catch (err) { $("tab-pipeline").innerHTML = `<div class="card" style="border-color:var(--danger)">${esc(err.message)}</div>`; } finally { btn.disabled = false; }
}

async function loadModels() {
  const m = await http.get("/api/decision/models");
  S.models = m.models;
  const sel = $("p-model");
  const cur = sel.value;
  sel.innerHTML = m.models.filter((x) => x.name !== "manual").map((x) => `<option value="${x.name}" ${x.available ? "" : "disabled"} title="${esc(x.description)}">${esc(x.label)}${x.conditioned ? "" : " (non conditionné)"}${x.available ? "" : " — indisponible"}</option>`).join("");
  sel.value = cur || ($("p-question").value.trim() ? "heuristic" : "random");
  if (!sel.value) sel.value = "random";
  const trained = m.models.find((x) => x.name === "neural")?.trained || [];
  $("p-neural").innerHTML = trained.map((t) => `<option value="${esc(t.id)}">${esc(t.label || t.id)}</option>`).join("");
  $("p-neural-wrap").hidden = sel.value !== "neural";
  return m;
}

async function main() {
  await initShell();
  setupResizers();
  bind();
  setGraphView("static");
  shell.onSchemaChange(() => (S.result ? generate() : null));
  try {
    const [examples] = await Promise.all([api.examples(), loadModels()]);
    S.examples = examples;
    $("example-select").innerHTML = S.examples.map((x) => `<option value="${esc(x.id)}" title="${esc(x.description)}">${esc(x.name)}${x.uses_input ? " (question)" : ""}</option>`).join("");
    initBench($("tab-bench"), { onModelsChanged: loadModels });
    if (!$("p-question").value.trim()) $("p-question").value = "Quelles commandes dépassent 500 euros ?";
    $("p-model").value = "heuristic";
    if (S.examples.length) {
      applyExample(S.examples[0]);
      if (shell.question) { $("p-count").value = 1; }
      await loadAndGenerate();
      if (shell.question) answerPipeline();
    }
  } catch (e) { reportError(e); }
}

main();
