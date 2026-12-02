// Onglet Syntaxe : débogage du pipeline NLP (15 étapes), jetons, dépendances (D3), valeurs typées avec positions.
import { $, esc, http, toast, initShell, shell, codeBlock, tabLinks, setQuestionProvider, fmtMs } from "./common.js";

const STEP_LABELS = {
  language_detection: "Détection de la langue", unicode_normalization: "Normalisation Unicode",
  typographic_normalization: "Normalisation typographique", tokenization: "Segmentation en jetons",
  protected_segments: "Segments protégés", spelling_correction: "Correction orthographique",
  lemmatization: "Lemmes", morphosyntax: "Parties du discours (POS)", dependencies: "Dépendances syntaxiques",
  named_entities: "Entités nommées (NER)", value_extraction: "Valeurs (nombres en lettres, dates, unités…)",
  value_normalization: "Normalisation des valeurs / unités", concept_identification: "Concepts du schéma",
  ambiguity_resolution: "Ambiguïtés", symbolic_context: "Contexte symbolique",
};
const S = { steps: [], disabled: new Set(), corrections: {}, analysis: null, selectedStep: null };

setQuestionProvider(() => $("syn-input").value);

function config() {
  const steps = {};
  for (const s of S.steps) steps[s] = { enabled: !S.disabled.has(s) };
  const cfg = { language: $("syn-lang").value, steps, corrections: S.corrections };
  if ($("syn-date").value) cfg.reference_date = $("syn-date").value;
  return cfg;
}

async function analyze(e) {
  e?.preventDefault();
  const text = $("syn-input").value.trim();
  if (!text) return;
  $("syn-run").disabled = true;
  try {
    S.analysis = await http.post("/api/nlp/analyze", { text, config: config(), use_database_values: $("syn-dbvalues").checked });
    if (!$("syn-date").value) $("syn-date").value = S.analysis.reference_date;
    render();
  } catch (err) { toast(err.message); } finally { $("syn-run").disabled = false; }
}

// ------------------------------------------------------------------ rendu
function renderSteps() {
  const trace = new Map((S.analysis?.trace || []).map((t) => [t.name, t]));
  $("syn-steps").innerHTML = S.steps.map((s, i) => {
    const t = trace.get(s);
    const warn = t?.warnings?.length ? ` <span class="badge warn" title="${esc(t.warnings.join("\n"))}">${t.warnings.length}</span>` : "";
    const err = t?.error ? ' <span class="badge bad">erreur</span>' : "";
    return `<li data-step="${s}" class="${S.selectedStep === s ? "active" : ""} ${S.disabled.has(s) ? "disabled" : ""}">
      <input type="checkbox" data-toggle="${s}" ${S.disabled.has(s) ? "" : "checked"} title="Activer / désactiver l'étape">
      <span>${i + 1}. ${esc(STEP_LABELS[s] || s)}</span>${warn}${err}<span class="ms">${t ? fmtMs(t.duration_ms) : ""}</span></li>`;
  }).join("");
}

function annotate(text, spans) {
  // spans : [{start, end, cls, title}] non chevauchants de préférence ; les chevauchements sont ignorés
  const sorted = [...spans].sort((a, b) => a.start - b.start || b.end - a.end);
  let pos = 0;
  let out = "";
  for (const s of sorted) {
    if (s.start < pos) continue;
    out += esc(text.slice(pos, s.start)) + `<mark class="${esc(s.cls)}" title="${esc(s.title)}">${esc(text.slice(s.start, s.end))}</mark>`;
    pos = s.end;
  }
  return out + esc(text.slice(pos));
}

function valueText(v) {
  if (v === null || v === undefined) return "";
  if (typeof v !== "object") return String(v);
  return Object.entries(v).filter(([, x]) => x !== null && x !== false && x !== undefined).map(([k, x]) => `${k}=${typeof x === "object" ? JSON.stringify(x) : x}`).join(", ");
}

// valeur normalisée -> forme lisible (« deux cent cinquante euros » -> « 250 EUR », « depuis janvier » -> « ≥ 2026-01-01 »)
const VALUE_TYPES = new Set(["INTEGER", "DECIMAL", "MONEY", "PERCENT", "QUANTITY", "DURATION", "DATE", "DATE_RANGE", "TIME", "BOOLEAN"]);
function canonicalValue(c) {
  const v = c.normalized_value;
  if (v === null || v === undefined || typeof v !== "object") return String(v);
  switch (c.type) {
    case "MONEY": return `${v.amount} ${v.currency}`;
    case "PERCENT": return `${v.percent} %`;
    case "QUANTITY": return `${v.value} ${v.unit}`;
    case "DATE_RANGE":
      if (v.open_end) return `≥ ${v.start}`;
      if (v.open_start) return `< ${v.end_exclusive ?? v.end}`;
      return `[${v.start} ; ${v.end_exclusive}[`;
    default:
      if ("value" in v && "unit" in v) return `${v.value} ${v.unit}`;
      if ("value" in v) return String(v.value);
      return valueText(v);
  }
}

// texte original où les corrections appliquées et les valeurs retenues sont remplacées par leur forme normalisée
function canonicalText(a, preferred) {
  const reps = preferred.filter((c) => VALUE_TYPES.has(c.type)).map((c) => ({ start: c.start, end: c.end, text: canonicalValue(c), value: true }));
  for (const c of a.corrections.filter((x) => x.applied)) {
    if (!reps.some((r) => r.start < c.end && c.start < r.end)) reps.push({ start: c.start, end: c.end, text: c.suggestion });
  }
  reps.sort((x, y) => x.start - y.start);
  let pos = 0, out = "";
  for (const r of reps) {
    if (r.start < pos) continue;
    out += esc(a.original.slice(pos, r.start)) + `<mark class="${r.value ? "t-canon" : "t-corr"}" title="${esc(a.original.slice(r.start, r.end))}">${esc(r.text)}</mark>`;
    pos = r.end;
  }
  return out + esc(a.original.slice(pos));
}

function renderOverview() {
  const a = S.analysis;
  const preferred = a.candidates.filter((c) => c.preferred);
  const corrRows = a.corrections.map((c) => `<tr><td>${c.start}–${c.end}</td><td>${esc(c.original)}</td><td><b>${esc(c.suggestion)}</b>${c.alternatives.length ? ` <span class="muted">(${c.alternatives.map(esc).join(", ")})</span>` : ""}</td><td>${esc(c.source)} / ${esc(c.method)}</td><td class="num">${c.distance ?? "–"}</td><td class="num">${c.similarity != null ? c.similarity.toFixed(2) : "–"}</td><td>${c.applied ? '<span class="badge ok">appliquée</span>' : '<span class="badge">proposée</span>'}</td>
    <td><button data-corr="${esc(c.id)}" data-v="accept">accepter</button> <button data-corr="${esc(c.id)}" data-v="reject">rejeter</button></td></tr>`).join("");
  const links = a.schema_links.map((l) => `<tr><td>${l.start}–${l.end}</td><td>${esc(l.raw_text)}${l.metadata?.working_text && l.metadata.working_text !== l.raw_text ? ` <span class="muted">→ ${esc(l.metadata.working_text)}</span>` : ""}</td><td>${esc(l.kind)}</td><td><b>${esc(l.target)}</b></td><td>${esc(l.method)}</td><td class="num">${l.similarity != null ? l.similarity.toFixed(2) : "–"}</td><td>${esc(l.status)}${l.preferred ? "" : " (non retenu)"}</td></tr>`).join("");
  $("pane-overview").innerHTML = `
    <div class="section-title">Texte</div>
    <table class="simple">
      <tr><th>original</th><td class="span-text">${esc(a.original)}</td></tr>
      <tr><th>normalisé</th><td class="span-text">${esc(a.normalized)}</td></tr>
      <tr><th>de travail (corrections appliquées)</th><td class="span-text">${esc(a.working)}</td></tr>
      <tr><th>forme canonique (valeurs normalisées)</th><td class="span-text">${canonicalText(a, preferred)}</td></tr>
    </table>
    <p class="muted">« normalisé » ne touche qu'à la typographie (espaces, apostrophes, Unicode) ; « de travail » applique les corrections ; la forme canonique montre en plus les valeurs telles que le programme les utilise. Toutes les positions se rapportent au texte original.</p>
    <p class="muted">Langue : <b>${esc(a.language)}</b>${a.language_detected ? ` (détectée : ${esc(a.language_detected)})` : ""} · date de référence ${esc(a.reference_date)} · fuseau ${esc(a.timezone)}</p>
    <div class="section-title">Valeurs et concepts repérés (interprétations retenues)</div>
    <div class="span-text">${annotate(a.original, preferred.map((c) => ({ start: c.start, end: c.end, cls: `t-${c.type}`, title: `${c.type} → ${valueText(c.normalized_value)} (${c.extractor}, ${c.status})` })))}</div>
    ${valueRows(preferred)}
    <div class="section-title">Corrections orthographiques (${a.corrections.length})</div>
    ${corrRows ? `<table class="simple"><tr><th>pos.</th><th>original</th><th>suggestion</th><th>source / méthode</th><th class="num">dist.</th><th class="num">sim.</th><th>état</th><th></th></tr>${corrRows}</table>` : '<p class="muted">Aucune correction.</p>'}
    <div class="section-title">Entités nommées spaCy (${a.entities.length})</div>
    ${a.entities.length ? a.entities.map((e) => `<span class="pill" title="${e.start}–${e.end}">${esc(e.text)} : ${esc(e.label)}</span>`).join("") : '<p class="muted">Aucune.</p>'}
    <div class="section-title">Liens vers le schéma (${a.schema_links.length})</div>
    ${links ? `<table class="simple"><tr><th>pos.</th><th>fragment</th><th>nature</th><th>cible</th><th>méthode</th><th class="num">sim.</th><th>statut</th></tr>${links}</table>` : '<p class="muted">Aucun.</p>'}
    <div class="section-title">Non reconnus (${a.unrecognized.length})</div>
    ${a.unrecognized.length ? a.unrecognized.map((u) => `<span class="pill hyp" title="${u.start}–${u.end} ${esc(u.pos || "")}">${esc(u.text)}</span>`).join("") : '<p class="muted">Aucun.</p>'}
    ${a.protected.length ? `<div class="section-title">Segments protégés</div>${a.protected.map((p) => `<span class="pill" title="${p.start}–${p.end}">${esc(p.text)} : ${esc(p.kind)}</span>`).join("")}` : ""}`;
}

function valueRows(preferred) {
  const vals = preferred.filter((c) => VALUE_TYPES.has(c.type));
  if (!vals.length) return "";
  return `<table class="simple" style="margin-top:6px"><tr><th>fragment</th><th>type</th><th>valeur normalisée</th></tr>${vals.map((c) =>
    `<tr><td>${esc(c.raw_text)}</td><td>${esc(c.type)}</td><td style="font-family:var(--mono)"><b>${esc(canonicalValue(c))}</b>${c.type === "DATE_RANGE" ? ` <span class="muted">(${esc(valueText(c.normalized_value))})</span>` : ""}</td></tr>`).join("")}</table>`;
}

function renderTokens() {
  const a = S.analysis;
  $("pane-tokens").innerHTML = `<table class="simple"><tr><th class="num">i</th><th>jeton</th><th>positions</th><th>lemme</th><th>POS</th><th>tag</th><th>morphologie</th><th>dépendance</th><th>tête</th><th>stop</th><th>protégé</th></tr>` +
    a.tokens.map((t) => `<tr><td class="num">${t.i}</td><td><b>${esc(t.text)}</b></td><td>${t.start}–${t.end}</td><td>${esc(t.lemma ?? "")}</td><td>${esc(t.pos ?? "")}</td><td>${esc(t.tag ?? "")}</td><td style="font-size:11px">${esc(t.morph ?? "")}</td><td>${esc(t.dep ?? "")}</td><td>${t.head != null ? `${t.head} (${esc(a.tokens[t.head]?.text ?? "")})` : ""}</td><td>${t.is_stop ? "oui" : ""}</td><td>${esc(t.protected ?? "")}</td></tr>`).join("") + `</table>`;
}

function renderValues() {
  const a = S.analysis;
  const rows = a.candidates.map((c) => `<tr style="${c.preferred ? "" : "opacity:.6"}"><td>${c.start}–${c.end}</td><td>${esc(c.raw_text)}</td><td><b>${esc(c.type)}</b></td><td style="font-family:var(--mono);font-size:11px">${esc(valueText(c.normalized_value))}</td><td>${esc(c.extractor)}</td><td>${esc(c.source)}</td><td>${esc(c.status)}</td><td>${esc(c.group ?? "")}</td><td>${c.preferred ? "oui" : "non"}</td><td class="num">${c.confidence ?? "–"}</td></tr>`).join("");
  $("pane-values").innerHTML = `<p class="muted">Toutes les interprétations, y compris concurrentes (même groupe) ; seules les retenues alimentent le contexte symbolique. La confiance n'est affichée que si la bibliothèque en fournit une.</p>` +
    `<table class="simple"><tr><th>pos.</th><th>texte</th><th>type</th><th>valeur normalisée</th><th>extracteur</th><th>source</th><th>statut</th><th>groupe</th><th>retenue</th><th class="num">conf.</th></tr>${rows}</table>`;
}

function renderDeps() {
  const toks = S.analysis.tokens;
  const svg = d3.select("#dep-svg");
  svg.selectAll("*").remove();
  if (!toks.length || toks.every((t) => t.head == null)) {
    $("dep-detail").textContent = "Pas d'analyse en dépendances (étape désactivée ou modèle spaCy absent).";
    return;
  }
  const charW = 7.6, gap = 18;
  let x = 10;
  const pos = toks.map((t) => {
    const w = Math.max(t.text.length, (t.pos || "").length) * charW;
    const cx = x + w / 2;
    x += w + gap;
    return cx;
  });
  const arcs = toks.filter((t) => t.head != null && t.head !== t.i).map((t) => ({ from: t.head, to: t.i, label: t.dep }));
  const maxSpan = Math.max(1, ...arcs.map((a) => Math.abs(a.from - a.to)));
  const height = 60 + Math.min(maxSpan, 12) * 22;
  const baseY = height - 30;
  svg.attr("width", x + 10).attr("height", height + 10);
  svg.append("defs").append("marker").attr("id", "dep-arrow").attr("viewBox", "0 -4 8 8").attr("refX", 7).attr("markerWidth", 7).attr("markerHeight", 7).attr("orient", "auto")
    .append("path").attr("d", "M0,-4L8,0L0,4").attr("fill", "var(--edge)");
  const g = svg.append("g");
  const arcSel = g.selectAll("g.a").data(arcs).join("g").attr("class", "a");
  arcSel.append("path").attr("class", "arc").attr("marker-end", "url(#dep-arrow)")
    .attr("d", (a) => {
      const x1 = pos[a.from], x2 = pos[a.to];
      const h = 18 + Math.min(Math.abs(a.from - a.to), 12) * 20;
      return `M${x1},${baseY - 16} C${x1},${baseY - 16 - h} ${x2},${baseY - 16 - h} ${x2},${baseY - 18}`;
    });
  arcSel.append("text").attr("class", "dep-label").attr("text-anchor", "middle")
    .attr("x", (a) => (pos[a.from] + pos[a.to]) / 2)
    .attr("y", (a) => baseY - 16 - (18 + Math.min(Math.abs(a.from - a.to), 12) * 20) * 0.75 - 3)
    .text((a) => a.label);
  const words = g.selectAll("g.word").data(toks).join("g").attr("class", "word").attr("transform", (t) => `translate(${pos[t.i]},${baseY})`);
  words.append("text").attr("text-anchor", "middle").text((t) => t.text).style("font-weight", (t) => (t.dep === "ROOT" ? 700 : 400));
  words.append("text").attr("class", "pos").attr("text-anchor", "middle").attr("y", 14).text((t) => t.pos || "");
  words.on("mouseenter", (e, t) => {
    arcSel.select("path").classed("hl", (a) => a.from === t.i || a.to === t.i);
    const head = t.head != null && t.head !== t.i ? `${toks[t.head].text} —${t.dep}→ ${t.text}` : `${t.text} (racine)`;
    $("dep-detail").textContent = `${head} · lemme ${t.lemma ?? "?"} · ${t.pos ?? ""} ${t.morph ?? ""} · positions ${t.start}–${t.end}`;
  }).on("mouseleave", () => arcSel.select("path").classed("hl", false));
}

function renderStep() {
  const t = (S.analysis?.trace || []).find((x) => x.name === S.selectedStep);
  if (!t) { $("pane-step").innerHTML = '<p class="muted">Cliquer sur une étape à gauche.</p>'; return; }
  $("pane-step").innerHTML = `<h3 style="margin-top:0">${esc(STEP_LABELS[t.name] || t.name)}</h3>
    <p class="muted">${t.enabled ? "activée" : "désactivée (repli)"} · ${fmtMs(t.duration_ms)}</p>
    ${t.warnings.map((w) => `<div class="card" style="border-color:var(--warn)">${esc(w)}</div>`).join("")}
    ${t.error ? `<div class="card" style="border-color:var(--danger)">${esc(t.error)}</div>` : ""}
    ${codeBlock(JSON.stringify(t.output, null, 2), "json", { label: "sortie de l'étape" })}`;
}

function render() {
  renderSteps();
  if (!S.analysis) return;
  renderOverview();
  renderTokens();
  renderValues();
  renderDeps();
  renderStep();
  $("pane-json").innerHTML = codeBlock(JSON.stringify(S.analysis.context, null, 2), "json", { label: "contexte symbolique (consommé par @input.*)" }) +
    codeBlock(JSON.stringify(S.analysis, null, 2), "json", { label: "analyse complète" });
  $("syn-links").innerHTML = tabLinks(S.analysis.original, "syntax");
}

function showPane(name) {
  document.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("active", b.dataset.pane === name));
  document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${name}`));
}

// ------------------------------------------------------------------ événements
document.querySelector(".subtabs").addEventListener("click", (e) => {
  const b = e.target.closest(".subtab");
  if (b) showPane(b.dataset.pane);
});
$("syn-steps").addEventListener("click", (e) => {
  const cb = e.target.closest("input[data-toggle]");
  if (cb) {
    if (cb.checked) S.disabled.delete(cb.dataset.toggle); else S.disabled.add(cb.dataset.toggle);
    analyze();
    return;
  }
  const li = e.target.closest("li[data-step]");
  if (li) { S.selectedStep = li.dataset.step; renderSteps(); renderStep(); showPane("step"); }
});
$("pane-overview").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-corr]");
  if (b) { S.corrections[b.dataset.corr] = b.dataset.v; analyze(); }
});
$("syn-form").addEventListener("submit", (e) => { S.corrections = {}; analyze(e); });
$("syn-examples").addEventListener("change", (e) => {
  if (!e.target.value) return;
  $("syn-input").value = e.target.value;
  e.target.value = "";
  S.corrections = {};
  analyze();
});

async function main() {
  await initShell();
  shell.onSchemaChange(() => analyze());
  try {
    const [steps, questions] = await Promise.all([http.get("/api/nlp/steps"), http.get("/api/nlp/questions")]);
    S.steps = steps;
    $("syn-examples").innerHTML += questions.map((q) => `<option value="${esc(q)}">${esc(q)}</option>`).join("");
  } catch (err) { toast(err.message); }
  renderSteps();
  if (!$("syn-input").value) $("syn-input").value = "Affiche les comand de plus de deux cent cinquante euros depuis janvier";
  analyze();
}

main();
