// Onglet Chat : questions -> pipeline commun (/api/chat/...), conversations persistées, réponses structurées.
import {
  $, esc, http, toast, initShell, shell, refreshSchemas, codeBlock, markdown, DataTable, statusBadge, tabLinks,
  setQuestionProvider, fmtMs,
} from "./common.js";

const S = { convs: [], current: null, messages: [], busy: false, models: [] };
const EXAMPLES = [
  "Combien de commandes ?",
  "Quelles commandes dépassent 500 euros ?",
  "Quel est le montant moyen des commandes depuis janvier ?",
  "Quels clients habitent à Paris ?",
  "Combien fait vingt-deux plus trois ?",
];

setQuestionProvider(() => $("ask-input").value || S.messages.filter((m) => m.role === "user").at(-1)?.content || "");

// ------------------------------------------------------------------ rendu d'une réponse
function understood(r) {
  const a = r.analysis_summary || {};
  const parts = [];
  if (a.tables?.length) parts.push(`tables : ${a.tables.map((t) => `<span class="pill">${esc(t)}</span>`).join("")}`);
  if (a.attributes?.length) parts.push(`attributs : ${a.attributes.map((t) => `<span class="pill">${esc(t)}</span>`).join("")}`);
  const short = (v) => (v && typeof v === "object" ? Object.entries(v).filter(([, x]) => x !== null && x !== false).map(([k, x]) => `${k}=${x}`).join(", ") : String(v));
  if (a.values?.length) parts.push(`valeurs : ${a.values.map((v) => `<span class="pill" title="${esc(v.id || "")}">${esc(v.type)} ${esc(short(v.value))}</span>`).join("")}`);
  if (a.operators?.length) parts.push(`opérateurs : ${a.operators.map((t) => `<span class="pill">${esc(typeof t === "object" ? t.name : t)}</span>`).join("")}`);
  if (a.aggregations?.length) parts.push(`agrégats : ${a.aggregations.map((t) => `<span class="pill">${esc(t)}</span>`).join("")}`);
  if (a.unrecognized?.length) parts.push(`non reconnus : ${a.unrecognized.map((u) => `<span class="pill hyp">${esc(u.text)}</span>`).join("")}`);
  if (a.corrections?.length) parts.push(`corrections : ${a.corrections.map((c) => `<span class="pill">${esc(c.original)} → ${esc(c.suggestion)}</span>`).join("")}`);
  return parts.length ? `<ul>${parts.map((p) => `<li>${p}</li>`).join("")}</ul>` : '<p class="muted">Aucun élément du schéma ni aucune valeur reconnus.</p>';
}

function programBlock(r, idx) {
  const p = r.program;
  if (!p) return "";
  const views = { dsl: p.dsl, sql: p.sql, ast: JSON.stringify(p.ast, null, 2) };
  if (p.target === "arithmetic") { views.sql = null; views.expr = p.expression; }
  const tabs = [["dsl", "DSL"], ["sql", "SQL"], ["expr", "Expression"], ["ast", "AST JSON"]].filter(([k]) => views[k]);
  const lang = { dsl: "dsl", sql: "sql", ast: "json", expr: "dsl" };
  const note = p.dsl?.includes("BetweenDates")
    ? '<p class="muted" style="font-size:12px">BetweenDates(colonne, début, fin) : <b>début inclus, fin exclue</b> (début ≤ colonne &lt; fin).</p>' : "";
  const params = p.sql && p.params && Object.keys(p.params).length
    ? codeBlock(JSON.stringify(p.params, null, 2), "json", { label: "paramètres liés" }) +
      (p.sql_inlined ? codeBlock(p.sql_inlined, "sql", { label: "SQL avec valeurs (lecture seule)" }) : "") : "";
  return `<h4>Programme</h4><div class="prog-switch" data-msg="${idx}">` +
    tabs.map(([k, l], i) => `<button type="button" data-view="${k}" class="${i === 0 ? "active" : ""}">${l}</button>`).join("") + `</div>` +
    tabs.map(([k], i) => `<div class="prog-view" data-view="${k}" ${i ? "hidden" : ""}>${codeBlock(views[k], lang[k])}${k === "sql" ? params : ""}</div>`).join("") + note;
}

function technical(r) {
  const steps = (r.pipeline || []).map((s) => `<span class="${esc(s.status)}" title="${esc(s.label)}">${esc(s.step)} ${s.ms ? fmtMs(s.ms) : ""}</span>`).join("");
  const dec = (r.decisions || []).filter((d) => d.available > 1);
  const decRows = dec.map((d) => `<tr><td>${d.step}</td><td>${esc(d.rule)}</td><td><b>${esc(d.selected.label)}</b></td><td class="num">${d.selected.probability != null ? (100 * d.selected.probability).toFixed(1) + " %" : "–"}</td><td>${d.available}</td><td>${d.candidates.filter((c) => !c.selected).slice(0, 3).map((c) => `${esc(c.label)}${c.probability != null ? ` (${(100 * c.probability).toFixed(0)} %)` : ""}`).join(" · ")}</td></tr>`).join("");
  const cov = r.coverage;
  const covHtml = cov ? `<p>Couverture de la question : ${(100 * cov.ratio).toFixed(0)} % — utilisés : ${cov.used.map((u) => `<span class="pill">${esc(u.text)}</span>`).join("") || "–"}${cov.unused.length ? ` · ignorés : ${cov.unused.map((u) => `<span class="pill hyp">${esc(u.text)} (${esc(u.type)})</span>`).join("")}` : ""}</p>` : "";
  const sem = (r.semantic_matches?.search || []).slice(0, 6).map((m) => {
    const c = m.candidates[0];
    return `<tr><td>${esc(m.fragment)}</td><td>${esc(c.concept.label)}</td><td class="num">${c.score.toFixed(2)}</td><td>${Object.entries(c.components).map(([k, v]) => `${k.slice(0, 4)} ${v == null ? "–" : v.toFixed(2)}`).join(" · ")}</td></tr>`;
  }).join("");
  const attempts = (r.attempts || []).map((a) => `<li>${esc(a.grammar)} : ${a.ok ? `dérivation retenue n° ${a.chosen_derivation} sur ${a.derivations}, couverture ${a.coverage_ratio}` : `échec — ${esc(a.error || "")}`}</li>`).join("");
  return `<details><summary>Détails techniques (${fmtMs(r.total_ms)})</summary>
    <h4>Pipeline</h4><div class="steps-line">${steps}</div>
    <h4>Compris</h4>${understood(r)}
    ${covHtml}
    ${sem ? `<h4>Recherche sémantique</h4><table class="simple"><tr><th>fragment</th><th>concept</th><th class="num">score</th><th>composantes</th></tr>${sem}</table>` : ""}
    ${decRows ? `<h4>Décisions avec alternatives (${dec.length} / ${(r.decisions || []).length})</h4><table class="simple"><tr><th>#</th><th>règle</th><th>choix</th><th class="num">p</th><th>actions</th><th>alternatives</th></tr>${decRows}</table>` : ""}
    ${attempts ? `<h4>Grammaires essayées</h4><ul>${attempts}</ul>` : ""}
    ${r.ambiguities?.length ? `<h4>Ambiguïtés</h4>${codeBlock(JSON.stringify(r.ambiguities, null, 2), "json")}` : ""}
    <h4>Contexte symbolique</h4>${codeBlock(JSON.stringify(r.symbolic_context, null, 2), "json")}
  </details>`;
}

function renderAssistant(r, idx) {
  const head = `<div class="meta">${statusBadge(r.status)}<span>schéma ${esc(r.schema)}</span><span>modèle ${esc(r.model?.label || r.model?.name || r.model || "")}</span><span>${fmtMs(r.total_ms)}</span></div>`;
  let body = "";
  if (r.status === "failed") {
    body += `<div class="bad-box">Je n'ai pas trouvé de programme valide : aucune réponse n'est donnée plutôt qu'une réponse inventée.</div>`;
    body += `<h4>Ce que j'ai compris</h4>${understood(r)}`;
  } else if (r.reformulation) {
    body += `<div class="refo">${esc(r.reformulation)}</div>`;
  }
  for (const w of r.warnings || []) body += `<div class="warn-box">${esc(w)}</div>`;
  if (r.clarification) body += `<div class="clar"><b>Clarification :</b> ${esc(r.clarification)}</div>`;
  if (r.result?.kind === "value") body += `<div class="answer-value">${esc(r.result.value)}</div>`;
  if (r.result?.kind === "table") {
    if (r.result.rows.length === 1 && r.result.columns.length === 1) {
      const v = r.result.rows[0][0];
      body += v === null
        ? `<div class="answer-value">NULL</div><div class="muted">Valeur vide : aucune ligne ne satisfait les conditions (un agrégat sur un ensemble vide vaut NULL).</div>`
        : `<div class="answer-value">${esc(v)}</div>`;
    } else if (!r.result.rows.length) body += '<div class="muted">Aucune ligne ne satisfait les conditions du programme.</div>';
    body += `<h4>Résultats</h4><div class="result-table" data-msg="${idx}"></div>`;
  }
  body += programBlock(r, idx);
  body += technical(r);
  body += `<div class="meta">Ouvrir dans : ${tabLinks(r.question, "chat")}</div>`;
  return `<div class="msg assistant" data-idx="${idx}"><div class="bubble">${head}${body}</div></div>`;
}

function renderMessages() {
  const box = $("messages");
  if (!S.messages.length && !S.busy) {
    box.innerHTML = `<div class="empty-chat"><h2>Interroger les données en langage naturel</h2>
      <p>Chaque réponse est calculée par le pipeline symbolique : analyse, concepts du schéma, décisions sous contraintes de la grammaire, AST, SQL, exécution en lecture seule. Le programme et les résultats réels sont toujours affichés.</p>
      <div class="examples">${EXAMPLES.map((q) => `<button type="button" data-q="${esc(q)}">${esc(q)}</button>`).join("")}</div></div>`;
    return;
  }
  box.innerHTML = S.messages.map((m, i) => (m.role === "user"
    ? `<div class="msg user"><div class="bubble">${esc(m.content)}</div></div>`
    : m.error ? `<div class="msg assistant"><div class="bubble"><div class="bad-box">Erreur : ${esc(m.error)}</div></div></div>`
      : renderAssistant(m.response, i))).join("") +
    (S.busy ? `<div class="msg assistant"><div class="bubble"><div class="typing"><i></i><i></i><i></i></div> <span class="muted">analyse, décisions, compilation et exécution…</span></div></div>` : "");
  for (const el of box.querySelectorAll(".result-table")) {
    const r = S.messages[Number(el.dataset.msg)].response.result;
    new DataTable(el, { pageSize: 15, name: "resultats" }).set(r);
  }
  box.scrollTop = box.scrollHeight;
}

$("messages").addEventListener("click", (e) => {
  const b = e.target.closest(".prog-switch button");
  if (b) {
    const bubble = b.closest(".bubble");
    b.parentElement.querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
    bubble.querySelectorAll(".prog-view").forEach((v) => { v.hidden = v.dataset.view !== b.dataset.view; });
  }
  const ex = e.target.closest("button[data-q]");
  if (ex) { $("ask-input").value = ex.dataset.q; ask(); }
});

// ------------------------------------------------------------------ conversations
async function loadConvs() {
  S.convs = await http.get("/api/chat/conversations");
  $("conv-list").innerHTML = S.convs.map((c) => `<li data-id="${esc(c.id)}" class="${c.id === S.current ? "active" : ""}" title="${esc(c.updated_at)}"><span class="t">${esc(c.name)}</span><button class="del" data-del="${esc(c.id)}" title="Supprimer">✕</button></li>`).join("")
    || '<li class="muted">Aucune conversation.</li>';
}

async function openConv(id) {
  const doc = await http.get(`/api/chat/conversations/${id}`);
  S.current = id;
  S.messages = doc.payload.messages || [];
  const sch = doc.payload.schema_name;
  if (sch && shell.schemas.some((s) => s.name === sch) && sch !== shell.active) {
    $("schema-select").value = sch;
    await http.post(`/api/schema/activate/${encodeURIComponent(sch)}`);
    shell.active = sch;
  }
  if (doc.payload.model && [...$("model-select").options].some((o) => o.value === doc.payload.model && !o.disabled)) $("model-select").value = doc.payload.model;
  renderMessages();
  await loadConvs();
}

function newConv() {
  S.current = null;
  S.messages = [];
  renderMessages();
  loadConvs();
  $("ask-input").focus();
}

$("conv-list").addEventListener("click", async (e) => {
  const del = e.target.closest("[data-del]");
  try {
    if (del) {
      e.stopPropagation();
      if (!confirm("Supprimer cette conversation ?")) return;
      await http.del(`/api/chat/conversations/${del.dataset.del}`);
      if (S.current === del.dataset.del) newConv();
      else await loadConvs();
      return;
    }
    const li = e.target.closest("li[data-id]");
    if (li) await openConv(li.dataset.id);
  } catch (err) { toast(err.message); }
});

// ------------------------------------------------------------------ envoi
function askParams(question) {
  const model = $("model-select").value;
  return {
    question, model, schema_name: shell.active, encoder: $("encoder-select").value,
    neural_id: model === "neural" ? $("neural-select").value || null : null,
  };
}

async function ask(e) {
  e?.preventDefault();
  const q = $("ask-input").value.trim();
  if (!q || S.busy) return;
  S.busy = true;
  $("ask-btn").disabled = true;
  $("ask-input").value = "";
  S.messages.push({ role: "user", content: q });
  renderMessages();
  try {
    if (!S.current) {
      const c = await http.post("/api/chat/conversations", { title: "Nouvelle conversation", schema_name: shell.active, model: $("model-select").value });
      S.current = c.id;
    }
    const r = await http.post(`/api/chat/conversations/${S.current}/messages`, askParams(q));
    S.messages.push({ role: "assistant", response: r.response });
    await loadConvs();
  } catch (err) {
    S.messages.push({ role: "assistant", error: err.message });
  } finally {
    S.busy = false;
    $("ask-btn").disabled = false;
    renderMessages();
    $("ask-input").focus();
  }
}

$("ask-form").addEventListener("submit", ask);
$("ask-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); }
});
$("ask-input").addEventListener("input", (e) => {
  e.target.style.height = "auto";
  e.target.style.height = `${Math.min(200, e.target.scrollHeight)}px`;
});
$("new-conv").addEventListener("click", newConv);
$("model-select").addEventListener("change", (e) => { $("neural-wrap").hidden = e.target.value !== "neural"; });

async function loadModels() {
  const [m, enc] = await Promise.all([http.get("/api/decision/models"), http.get("/api/semantics/encoders")]);
  S.models = m.models;
  $("model-select").innerHTML = m.models.map((x) => `<option value="${x.name}" ${x.available ? "" : "disabled"} title="${esc(x.description)}${x.reason ? " — " + esc(x.reason) : ""}">${esc(x.label)}${x.conditioned ? "" : " (non conditionné)"}${x.available ? "" : " — indisponible"}</option>`).join("");
  $("model-select").value = "heuristic";
  const trained = m.models.find((x) => x.name === "neural")?.trained || [];
  $("neural-select").innerHTML = trained.map((t) => `<option value="${esc(t.id)}">${esc(t.label || t.id)}</option>`).join("");
  $("encoder-select").innerHTML = enc.encoders.map((x) => `<option value="${x.name}" ${x.available ? "" : "disabled"} title="${esc(x.description)}">${esc(x.name)}${x.semantic ? "" : " (non sémantique)"}${x.available ? "" : " — " + esc(x.reason || "indisponible")}</option>`).join("");
}

async function main() {
  await initShell();
  shell.onSchemaChange(async () => { await refreshSchemas(); });
  try {
    await Promise.all([loadModels(), loadConvs()]);
  } catch (err) { toast(err.message); }
  renderMessages();
  if (shell.question) { $("ask-input").value = shell.question; ask(); }
}

main();
