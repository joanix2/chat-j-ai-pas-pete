// Onglet Sémantique : éditeur UML (D3), schéma -> migrations Alembic -> SQLite, données (Faker, édition, import/export),
// recherche sémantique avec les scores réels de chaque composante.
import {
  $, esc, http, request, toast, initShell, shell, refreshSchemas, DataTable, download, codeBlock, tabLinks,
  setQuestionProvider,
} from "./common.js";

const TYPES = ["INTEGER", "FLOAT", "TEXT", "BOOLEAN", "DATE", "DATETIME"];
const CARDS = ["0..1", "1", "0..N", "1..N"];
const S = { schema: null, original: null, dirty: false, sel: null, hits: new Set(), data: { table: null, offset: 0, sort: null, desc: false, search: "" } };
const W = 210, ROW = 16, HEAD = 24;

setQuestionProvider(() => $("search-input").value);

const csv = (xs) => (xs || []).join(", ");
const uncsv = (s) => String(s || "").split(",").map((x) => x.trim()).filter(Boolean);
function markDirty(v = true) { S.dirty = v; $("sch-dirty").textContent = v ? "● modifications non enregistrées" : ""; }

// ------------------------------------------------------------------ chargement / enregistrement
async function loadSchema() {
  const r = await http.get("/api/schema");
  S.schema = r.schema;
  S.original = r.schema.name;
  S.sel = null;
  markDirty(false);
  renderMeta();
  renderDiags(r.diagnostics);
  renderEditor();
  drawUML(true);
}

function renderMeta() {
  $("sch-name").value = S.schema.name;
  $("sch-version").value = S.schema.version;
  $("sch-desc").value = S.schema.description || "";
}

function renderDiags(diags) {
  $("sch-diags").innerHTML = diags?.length
    ? `<div class="section-title">Diagnostics (${diags.length})</div>` + diags.map((d) => `<div class="${d.severity}">${esc(d.severity)} · ${esc(d.code)} : ${esc(d.message)}</div>`).join("")
    : '<p class="muted" style="font-size:12px">Schéma valide.</p>';
}

async function validate() {
  try { renderDiags((await http.post("/api/schema/validate", S.schema)).diagnostics); } catch (err) { toast(err.message); }
}

async function save() {
  try {
    const r = await http.put(`/api/schema?previous_name=${encodeURIComponent(S.original)}`, S.schema);
    renderDiags(r.diagnostics);
    S.original = r.schema.name;
    markDirty(false);
    await refreshSchemas();
    toast("Schéma enregistré. Pensez à calculer / appliquer la migration de la base.", "info");
  } catch (err) {
    if (err.diagnostics?.length) renderDiags(err.diagnostics);
    toast(err.message);
  }
}

async function createSchema(schema) {
  const r = await http.put("/api/schema?create=true", schema);
  await refreshSchemas();
  await loadSchema();
  return r;
}

// ------------------------------------------------------------------ éditeur (entité / association)
function entity(name) { return S.schema.entities.find((e) => e.name === name); }

function renderEditor() {
  const box = $("editor-box");
  if (!S.sel) { box.innerHTML = '<p class="muted">Cliquer sur une entité ou une association du diagramme pour l\'éditer.</p>'; return; }
  if (S.sel.kind === "entity") {
    const e = entity(S.sel.name);
    if (!e) { S.sel = null; return renderEditor(); }
    box.innerHTML = `<div class="section-title">Entité</div>
      <div class="form-grid">
        <label>Nom (table) <input type="text" data-e="name" value="${esc(e.name)}"></label>
        <label>Libellé <input type="text" data-e="display_name" value="${esc(e.display_name)}"></label>
        <label class="wide">Synonymes (virgules) <input type="text" data-e="aliases" value="${esc(csv(e.aliases))}"></label>
        <label class="wide">Description <input type="text" data-e="description" value="${esc(e.description)}"></label>
      </div>
      <div class="section-title">Attributs</div>
      <table class="attr-table"><tr><th>nom</th><th>type</th><th title="clé primaire">PK</th><th title="nullable">N</th><th title="unique">U</th><th></th></tr>
      ${e.attributes.map((a, i) => `<tr data-i="${i}"><td><input type="text" data-a="name" value="${esc(a.name)}"></td>
        <td><select data-a="type">${TYPES.map((t) => `<option ${t === a.type ? "selected" : ""}>${t}</option>`).join("")}</select></td>
        <td><input type="checkbox" data-a="primary_key" ${a.primary_key ? "checked" : ""}></td>
        <td><input type="checkbox" data-a="nullable" ${a.nullable ? "checked" : ""}></td>
        <td><input type="checkbox" data-a="unique" ${a.unique ? "checked" : ""}></td>
        <td><button data-adel="${i}" title="Supprimer l'attribut">✕</button></td></tr>
        <tr data-i="${i}" class="attr-more"><td colspan="6"><div class="form-grid">
          <label>Libellé <input type="text" data-a="display_name" value="${esc(a.display_name)}"></label>
          <label>Synonymes <input type="text" data-a="aliases" value="${esc(csv(a.aliases))}"></label>
          <label>Type sémantique <input type="text" data-a="semantic_type" value="${esc(a.semantic_type)}" placeholder="MONEY, DATE, CITY…"></label>
          <label>Unité <input type="text" data-a="unit" value="${esc(a.unit)}" placeholder="EUR, kg…"></label>
          <label class="wide">Description <input type="text" data-a="description" value="${esc(a.description)}"></label>
          <label class="wide">Exemples de valeurs <input type="text" data-a="examples" value="${esc(csv(a.examples))}"></label>
        </div></td></tr>`).join("")}</table>
      <div class="row" style="margin-top:6px"><button id="attr-add">+ Attribut</button><button id="ent-del">Supprimer l'entité</button></div>`;
  } else {
    const r = S.schema.relationships[S.sel.index];
    if (!r) { S.sel = null; return renderEditor(); }
    const ents = S.schema.entities.map((e) => e.name);
    const attrs = (n) => (entity(n)?.attributes || []).map((a) => a.name);
    const opt = (xs, v) => xs.map((x) => `<option ${x === v ? "selected" : ""}>${esc(x)}</option>`).join("");
    box.innerHTML = `<div class="section-title">Association (clé étrangère)</div>
      <div class="form-grid">
        <label>Source (porte la FK) <select data-r="source">${opt(ents, r.source)}</select></label>
        <label>Attribut FK <select data-r="source_attribute">${opt(attrs(r.source), r.source_attribute)}</select></label>
        <label>Cible <select data-r="target">${opt(ents, r.target)}</select></label>
        <label>Attribut référencé <select data-r="target_attribute">${opt(attrs(r.target), r.target_attribute)}</select></label>
        <label>Cardinalité source <select data-r="source_cardinality">${opt(CARDS, r.source_cardinality)}</select></label>
        <label>Cardinalité cible <select data-r="target_cardinality">${opt(CARDS, r.target_cardinality)}</select></label>
        <label>Rôle <input type="text" data-r="role" value="${esc(r.role)}" placeholder="acheteur, vendeur…"></label>
        <label>Nom <input type="text" data-r="name" value="${esc(r.name)}"></label>
        <label class="wide">Synonymes du rôle <input type="text" data-r="aliases" value="${esc(csv(r.aliases))}"></label>
        <label>Type <select data-r="kind">${opt(["many_to_one", "one_to_one"], r.kind)}</select></label>
        <label>ON DELETE <select data-r="on_delete">${opt(["NO ACTION", "CASCADE", "SET NULL", "RESTRICT"], r.on_delete)}</select></label>
        <label class="wide">Description <input type="text" data-r="description" value="${esc(r.description)}"></label>
      </div>
      <div class="row" style="margin-top:6px"><button id="rel-del">Supprimer l'association</button></div>`;
  }
}

$("editor-box").addEventListener("change", (ev) => {
  const t = ev.target;
  if (S.sel?.kind === "entity") {
    const e = entity(S.sel.name);
    if (t.dataset.e) {
      const k = t.dataset.e;
      if (k === "name") {
        const old = e.name, nu = t.value.trim();
        if (!nu) return;
        for (const r of S.schema.relationships) { if (r.source === old) r.source = nu; if (r.target === old) r.target = nu; }
        e.name = nu;
        S.sel.name = nu;
      } else e[k] = k === "aliases" ? uncsv(t.value) : t.value;
    } else if (t.dataset.a) {
      const i = Number(t.closest("tr").dataset.i), a = e.attributes[i], k = t.dataset.a;
      if (t.type === "checkbox") a[k] = t.checked;
      else if (k === "aliases" || k === "examples") a[k] = uncsv(t.value);
      else if (k === "name") {
        const old = a.name;
        for (const r of S.schema.relationships) {
          if (r.source === e.name && r.source_attribute === old) r.source_attribute = t.value;
          if (r.target === e.name && r.target_attribute === old) r.target_attribute = t.value;
        }
        a.name = t.value;
      } else a[k] = t.value;
    }
  } else if (S.sel?.kind === "rel" && t.dataset.r) {
    const r = S.schema.relationships[S.sel.index], k = t.dataset.r;
    r[k] = k === "aliases" ? uncsv(t.value) : t.value;
    if (k === "source") r.source_attribute = entity(r.source)?.attributes.find((a) => !a.primary_key)?.name || "";
    if (k === "target") r.target_attribute = entity(r.target)?.attributes.find((a) => a.primary_key)?.name || "";
    if (k === "source" || k === "target") renderEditor();
  }
  markDirty();
  drawUML(false);
});

$("editor-box").addEventListener("click", (ev) => {
  const e = S.sel?.kind === "entity" ? entity(S.sel.name) : null;
  if (ev.target.id === "attr-add" && e) {
    e.attributes.push({ name: `attribut_${e.attributes.length + 1}`, type: "TEXT", nullable: true, primary_key: false, unique: false, description: "", display_name: "", aliases: [], semantic_type: "", unit: "", examples: [] });
  } else if (ev.target.dataset.adel && e) {
    const a = e.attributes[Number(ev.target.dataset.adel)];
    S.schema.relationships = S.schema.relationships.filter((r) => !((r.source === e.name && r.source_attribute === a.name) || (r.target === e.name && r.target_attribute === a.name)));
    e.attributes.splice(Number(ev.target.dataset.adel), 1);
  } else if (ev.target.id === "ent-del" && e) {
    if (!confirm(`Supprimer l'entité ${e.name} et ses associations ?`)) return;
    S.schema.entities = S.schema.entities.filter((x) => x !== e);
    S.schema.relationships = S.schema.relationships.filter((r) => r.source !== e.name && r.target !== e.name);
    S.sel = null;
  } else if (ev.target.id === "rel-del") {
    S.schema.relationships.splice(S.sel.index, 1);
    S.sel = null;
  } else return;
  markDirty();
  renderEditor();
  drawUML(false);
});

// ------------------------------------------------------------------ diagramme UML (D3)
const svg = d3.select("#uml-svg");
const root = svg.append("g");
const zoom = d3.zoom().scaleExtent([0.2, 3]).on("zoom", (e) => root.attr("transform", e.transform));
svg.call(zoom).on("dblclick.zoom", null);
svg.on("click", (e) => { if (e.target === svg.node()) { S.sel = null; renderEditor(); drawUML(false); } });

function boxH(e) { return HEAD + Math.max(1, e.attributes.length) * ROW + 8; }
function center(e) { return { x: e.position.x + W / 2, y: e.position.y + boxH(e) / 2 }; }
function clip(e, from) {
  // point d'intersection du segment centre -> from avec le bord de la boîte
  const c = center(e), h = boxH(e), dx = from.x - c.x, dy = from.y - c.y;
  if (!dx && !dy) return c;
  const s = Math.min(Math.abs((W / 2) / (dx || 1e-9)), Math.abs((h / 2) / (dy || 1e-9)));
  return { x: c.x + dx * s, y: c.y + dy * s };
}

function fkSet() {
  const s = new Set();
  for (const r of S.schema.relationships) s.add(`${r.source}.${r.source_attribute}`);
  return s;
}

function drawUML(fit) {
  if (!S.schema) return;
  const fks = fkSet();
  const rels = root.selectAll("g.uml-rel").data(S.schema.relationships, (r, i) => i);
  const relsEnter = rels.enter().append("g").attr("class", "uml-rel");
  relsEnter.append("line");
  relsEnter.append("text").attr("class", "c1");
  relsEnter.append("text").attr("class", "c2");
  relsEnter.append("text").attr("class", "role").attr("text-anchor", "middle");
  rels.exit().remove();
  const allRels = relsEnter.merge(rels);
  allRels.classed("selected", (r, i) => S.sel?.kind === "rel" && S.sel.index === i)
    .on("click", (ev, r) => { ev.stopPropagation(); S.sel = { kind: "rel", index: S.schema.relationships.indexOf(r) }; renderEditor(); drawUML(false); });

  const ents = root.selectAll("g.uml-entity").data(S.schema.entities, (e) => e.name);
  ents.exit().remove();
  const enter = ents.enter().append("g").attr("class", "uml-entity");
  const all = enter.merge(ents);
  all.raise();
  all.classed("selected", (e) => S.sel?.kind === "entity" && S.sel.name === e.name).classed("hit", (e) => S.hits.has(e.name))
    .attr("transform", (e) => `translate(${e.position.x},${e.position.y})`);
  all.each(function (e) {
    const g = d3.select(this);
    g.selectAll("*").remove();
    g.append("rect").attr("class", "box").attr("width", W).attr("height", boxH(e)).attr("rx", 6);
    g.append("rect").attr("class", "head").attr("width", W).attr("height", HEAD).attr("rx", 6);
    g.append("text").attr("class", "title").attr("x", 8).attr("y", 16).text(e.display_name ? `${e.name} · ${e.display_name}` : e.name);
    e.attributes.forEach((a, i) => {
      const cls = a.primary_key ? "pk" : fks.has(`${e.name}.${a.name}`) ? "fk" : "";
      g.append("text").attr("class", cls).attr("x", 8).attr("y", HEAD + 12 + i * ROW)
        .text(`${a.primary_key ? "🔑 " : fks.has(`${e.name}.${a.name}`) ? "→ " : "   "}${a.name} : ${a.type}${a.nullable ? "" : " !"}${a.unit ? ` [${a.unit}]` : ""}`)
        .append("title").text([a.display_name, a.description, a.aliases?.length ? `synonymes : ${a.aliases.join(", ")}` : ""].filter(Boolean).join("\n"));
    });
  });
  all.on("click", (ev, e) => { ev.stopPropagation(); S.sel = { kind: "entity", name: e.name }; renderEditor(); drawUML(false); });
  all.call(d3.drag()
    .on("drag", (ev, e) => { e.position.x += ev.dx; e.position.y += ev.dy; d3.select(ev.sourceEvent.target.closest("g.uml-entity")).attr("transform", `translate(${e.position.x},${e.position.y})`); placeRels(); })
    .on("end", () => markDirty()));
  placeRels();
  if (fit) fitUML();
}

function placeRels() {
  root.selectAll("g.uml-rel").each(function (r) {
    const s = entity(r.source), t = entity(r.target);
    const g = d3.select(this);
    if (!s || !t) { g.attr("display", "none"); return; }
    g.attr("display", null);
    const p1 = clip(s, center(t)), p2 = clip(t, center(s));
    g.select("line").attr("x1", p1.x).attr("y1", p1.y).attr("x2", p2.x).attr("y2", p2.y);
    const lerp = (a, b, k) => a + (b - a) * k;
    g.select(".c1").attr("x", lerp(p1.x, p2.x, 0.12) + 4).attr("y", lerp(p1.y, p2.y, 0.12) - 4).text(r.source_cardinality);
    g.select(".c2").attr("x", lerp(p1.x, p2.x, 0.88) + 4).attr("y", lerp(p1.y, p2.y, 0.88) - 4).text(r.target_cardinality);
    // libellé court (rôle, sinon attribut FK) ; le détail complet est dans l'infobulle
    const role = g.select(".role").attr("x", (p1.x + p2.x) / 2).attr("y", (p1.y + p2.y) / 2 - 4).text(r.role || r.source_attribute);
    role.selectAll("title").data([0]).join("title").text(`${r.name || ""} ${r.source}.${r.source_attribute} → ${r.target}.${r.target_attribute}${r.aliases?.length ? `\nsynonymes : ${r.aliases.join(", ")}` : ""}`);
  });
}

function fitUML() {
  const b = root.node().getBBox(), el = svg.node();
  if (!b.width) return;
  const w = el.clientWidth || 800, h = el.clientHeight || 600;
  const k = Math.min(1.4, 0.9 / Math.max(b.width / w, b.height / h));
  svg.transition().duration(300).call(zoom.transform, d3.zoomIdentity.translate(w / 2 - k * (b.x + b.width / 2), h / 2 - k * (b.y + b.height / 2)).scale(k));
}

function autoLayout() {
  const nodes = S.schema.entities.map((e) => ({ e, x: e.position.x + W / 2, y: e.position.y + boxH(e) / 2 }));
  const idx = new Map(nodes.map((n) => [n.e.name, n]));
  const links = S.schema.relationships.filter((r) => idx.has(r.source) && idx.has(r.target)).map((r) => ({ source: idx.get(r.source), target: idx.get(r.target) }));
  const sim = d3.forceSimulation(nodes).force("link", d3.forceLink(links).distance(300)).force("charge", d3.forceManyBody().strength(-1500))
    .force("collide", d3.forceCollide(170)).force("center", d3.forceCenter(500, 350)).stop();
  for (let i = 0; i < 300; i++) sim.tick();
  for (const n of nodes) { n.e.position.x = Math.round(n.x - W / 2); n.e.position.y = Math.round(n.y - boxH(n.e) / 2); }
  markDirty();
  drawUML(true);
}

// ------------------------------------------------------------------ données
async function loadTables() {
  try {
    const tables = await http.get("/api/data/tables");
    const cur = S.data.table;
    $("data-table").innerHTML = tables.map((t) => `<option value="${esc(t.name)}">${esc(t.name)} (${t.rows})</option>`).join("");
    S.data.table = tables.some((t) => t.name === cur) ? cur : tables[0]?.name || null;
    if (S.data.table) $("data-table").value = S.data.table;
    await loadRows();
  } catch (err) { $("data-grid").innerHTML = `<p class="muted">${esc(err.message)}</p>`; }
}

async function loadRows() {
  const d = S.data;
  if (!d.table) { $("data-grid").innerHTML = '<p class="muted">Base vide : appliquer la migration.</p>'; return; }
  const q = new URLSearchParams({ offset: d.offset, limit: 50, desc: d.desc });
  if (d.sort) q.set("sort", d.sort);
  if (d.search) q.set("search", d.search);
  const r = await http.get(`/api/data/tables/${encodeURIComponent(d.table)}/rows?${q}`);
  d.pk = r.primary_key;
  d.rows = r.rows;
  d.columns = r.columns;
  const head = r.columns.map((c) => `<th data-sort="${esc(c)}">${esc(c)}${d.sort === c ? (d.desc ? " ▼" : " ▲") : ""}${r.primary_key.includes(c) ? " 🔑" : ""}</th>`).join("");
  const body = r.rows.map((row, i) => `<tr data-i="${i}">${r.columns.map((c) => `<td data-c="${esc(c)}" class="${typeof row[c] === "number" ? "num" : ""}" title="double-clic pour éditer">${row[c] === null ? '<span class="null">NULL</span>' : esc(row[c])}</td>`).join("")}<td><button data-rdel="${i}" title="Supprimer la ligne">✕</button></td></tr>`).join("");
  $("data-grid").innerHTML = `<div class="dt-bar"><span>${r.total} ligne(s) · ${r.offset + 1}–${Math.min(r.offset + r.limit, r.total)}</span><span class="spacer"></span>
    <button data-off="-1" ${r.offset === 0 ? "disabled" : ""}>◀</button><button data-off="1" ${r.offset + r.limit >= r.total ? "disabled" : ""}>▶</button></div>
    <div class="dt-scroll"><table class="dt"><thead><tr>${head}<th></th></tr></thead><tbody>${body}</tbody></table></div>`;
}

$("data-grid").addEventListener("click", async (e) => {
  const th = e.target.closest("th[data-sort]");
  const d = S.data;
  try {
    if (th) { d.desc = d.sort === th.dataset.sort ? !d.desc : false; d.sort = th.dataset.sort; d.offset = 0; return await loadRows(); }
    const off = e.target.closest("button[data-off]");
    if (off) { d.offset = Math.max(0, d.offset + 50 * Number(off.dataset.off)); return await loadRows(); }
    const del = e.target.closest("button[data-rdel]");
    if (del) {
      const row = d.rows[Number(del.dataset.rdel)];
      const pk = Object.fromEntries(d.pk.map((k) => [k, row[k]]));
      if (!confirm(`Supprimer la ligne ${JSON.stringify(pk)} ?`)) return;
      await http.del(`/api/data/tables/${encodeURIComponent(d.table)}/rows`, { pk });
      await loadTables();
    }
  } catch (err) { toast(err.message); }
});

$("data-grid").addEventListener("dblclick", (e) => {
  const td = e.target.closest("td[data-c]");
  if (!td) return;
  const d = S.data, row = d.rows[Number(td.closest("tr").dataset.i)], col = td.dataset.c;
  const input = Object.assign(document.createElement("input"), { value: row[col] ?? "", style: "width:100%" });
  td.innerHTML = "";
  td.append(input);
  input.focus();
  const commit = async () => {
    const raw = input.value;
    const value = raw === "" ? null : typeof row[col] === "number" && !Number.isNaN(Number(raw)) ? Number(raw) : raw;
    try {
      await http.put(`/api/data/tables/${encodeURIComponent(d.table)}/rows`, { pk: Object.fromEntries(d.pk.map((k) => [k, row[k]])), values: { [col]: value } });
    } catch (err) { toast(err.message); }
    await loadRows();
  };
  input.addEventListener("keydown", (ev) => { if (ev.key === "Enter") input.blur(); if (ev.key === "Escape") { input.onblur = null; loadRows(); } });
  input.onblur = commit;
});

$("data-table").addEventListener("change", (e) => { S.data = { ...S.data, table: e.target.value, offset: 0, sort: null }; loadRows().catch((err) => toast(err.message)); });
$("data-search").addEventListener("input", (e) => { S.data.search = e.target.value; S.data.offset = 0; clearTimeout(S.searchT); S.searchT = setTimeout(() => loadRows().catch((err) => toast(err.message)), 250); });
$("data-insert").addEventListener("click", async () => {
  const d = S.data;
  const tmpl = Object.fromEntries((d.columns || []).filter((c) => !d.pk.includes(c)).map((c) => [c, null]));
  const raw = prompt(`Nouvelle ligne de ${d.table} (JSON) :`, JSON.stringify(tmpl));
  if (!raw) return;
  try { await http.post(`/api/data/tables/${encodeURIComponent(d.table)}/rows`, { values: JSON.parse(raw) }); await loadTables(); } catch (err) { toast(err.message); }
});
$("data-seed").addEventListener("click", async () => {
  try {
    const r = await http.post("/api/data/seed", { counts: Number($("seed-count").value) || 20, seed: Math.floor(Math.random() * 1e6), clear: $("seed-clear").checked });
    toast(`Lignes générées (Faker) : ${Object.entries(r).map(([k, v]) => `${k} ${v}`).join(", ")}`, "info");
    await loadTables();
  } catch (err) { toast(err.message); }
});
$("data-reset").addEventListener("click", async () => {
  if (!confirm("Supprimer la base du schéma actif et la recréer (données Faker, graine 0) ?")) return;
  try { await http.post("/api/data/reset"); await loadTables(); } catch (err) { toast(err.message); }
});
async function exportData(format) {
  try {
    const q = format === "csv" ? `&table=${encodeURIComponent(S.data.table)}` : "";
    const res = await request("GET", `/api/data/export?format=${format}${q}`);
    const name = /filename="([^"]+)"/.exec(res.headers.get("Content-Disposition") || "")?.[1] || `data.${format}`;
    download(name, await res.blob());
  } catch (err) { toast(err.message); }
}
$("data-export-json").addEventListener("click", () => exportData("json"));
$("data-export-csv").addEventListener("click", () => exportData("csv"));
$("data-export-sqlite").addEventListener("click", () => exportData("sqlite"));
$("data-import").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  try {
    const payload = JSON.parse(await f.text());
    const replace = confirm("Remplacer les lignes existantes des tables importées ? (Annuler = ajouter)");
    const r = await http.post(`/api/data/import?replace=${replace}`, payload);
    toast(`Importé : ${Object.entries(r).map(([k, v]) => `${k} ${v}`).join(", ")}`, "info");
    await loadTables();
  } catch (err) { toast(err.message); }
  e.target.value = "";
});
const sqlTable = new DataTable($("sql-result"), { name: "requete" });
$("sql-run").addEventListener("click", async () => {
  try {
    const r = await http.post("/api/data/query", { sql: $("sql-input").value, max_rows: 500 });
    sqlTable.set({ columns: r.columns, rows: r.rows, truncated: r.truncated, note: `${r.elapsed_ms} ms` });
  } catch (err) { $("sql-result").innerHTML = `<div class="card" style="border-color:var(--danger)">${esc(err.message)}</div>`; }
});

// ------------------------------------------------------------------ migrations
function renderPlan(p, executed) {
  const ops = p.operations.map((o) => `<li>${esc(typeof o === "string" ? o : o.description || JSON.stringify(o))}</li>`).join("");
  $("mig-out").innerHTML = (executed ? `<div class="card" style="border-color:var(--ok)">Migration appliquée (${executed.length} instruction(s)).</div>` : "") +
    (p.empty ? '<p>La base est à jour : aucune opération.</p>' : `<p>${p.operations.length} opération(s)${p.destructive ? ' — <span class="badge bad">destructive</span>' : ""}</p><ul>${ops}</ul>`) +
    (p.python ? codeBlock(p.python, "", { label: "upgrade() Alembic" }) : "") +
    (p.downgrade_python ? codeBlock(p.downgrade_python, "", { label: "downgrade() Alembic" }) : "") +
    (p.sql?.length ? codeBlock(p.sql.join(";\n") + ";", "sql", { label: "SQL" }) : "");
}
$("mig-plan").addEventListener("click", async () => {
  try { renderPlan(await http.post("/api/schema/migration/plan", S.schema)); } catch (err) { toast(err.message); }
});
$("mig-apply").addEventListener("click", async () => {
  try {
    if (S.dirty) await save();
    let r;
    try { r = await http.post("/api/schema/migration/apply", S.schema); } catch (err) {
      if (err.status !== 409) throw err;
      if (!confirm("Cette migration supprime des colonnes ou des tables (perte de données). Continuer ?")) return;
      r = await http.post("/api/schema/migration/apply?allow_destructive=true", S.schema);
    }
    renderPlan(r.plan, r.executed);
    await loadTables();
  } catch (err) { toast(err.message); }
});
$("mig-reverse").addEventListener("click", async () => {
  try { $("mig-out").innerHTML = codeBlock(JSON.stringify((await http.post("/api/schema/reverse")).schema, null, 2), "json", { label: "schéma obtenu par réflexion de la base" }); } catch (err) { toast(err.message); }
});

// ------------------------------------------------------------------ recherche sémantique
const COMP_LABELS = { lexical: "lexical", synonym: "synonymes", orthographic: "orthographe", embedding: "embedding", structural: "structure UML" };
async function initSearch() {
  const r = await http.get("/api/semantics/encoders");
  $("search-encoder").innerHTML = r.encoders.map((x) => `<option value="${x.name}" ${x.available ? "" : "disabled"} title="${esc(x.description)}">${esc(x.name)}${x.semantic ? "" : " (non sémantique)"}${x.available ? "" : " — " + esc(x.reason || "indisponible")}</option>`).join("");
  $("search-weights").innerHTML = Object.entries(r.weights).map(([k, v]) => `<label class="info" style="display:flex;flex-direction:column">${COMP_LABELS[k]} <input type="range" min="0" max="1" step="0.05" value="${v}" data-w="${k}"><span class="muted" data-wv="${k}">${v}</span></label>`).join("");
}
$("search-weights").addEventListener("input", (e) => { if (e.target.dataset.w) $("search-weights").querySelector(`[data-wv="${e.target.dataset.w}"]`).textContent = e.target.value; });

async function search(e) {
  e?.preventDefault();
  const text = $("search-input").value.trim();
  if (!text) return;
  const weights = Object.fromEntries([...document.querySelectorAll("[data-w]")].map((x) => [x.dataset.w, Number(x.value)]));
  try {
    const r = await http.post("/api/semantics/search", { text, encoder: $("search-encoder").value, weights, mode: $("search-mode").value, min_score: Number($("search-min").value), top_k: 5 });
    S.hits = new Set(r.results.flatMap((x) => x.candidates[0].concept.tables));
    drawUML(false);
    $("search-out").innerHTML = (r.results.length ? r.results.map((f) => `<div class="card"><div class="row"><b>« ${esc(f.fragment)} »</b><span class="muted">positions ${f.start}–${f.end}</span>${f.close_call ? '<span class="badge warn" title="écart < 0,05 entre les deux premiers concepts">ambigu</span>' : ""}${f.margin != null ? `<span class="muted">écart ${f.margin.toFixed(3)}</span>` : ""}</div>
      <table class="simple"><tr><th>concept</th><th>nature</th><th class="num">score</th><th>composantes</th></tr>${f.candidates.map((c, i) => `<tr style="${i ? "opacity:.75" : ""}"><td><b>${esc(c.concept.label)}</b><br><span class="muted" style="font-size:11px">${esc(c.concept.id)}</span></td><td>${esc(c.concept.kind)}</td><td class="num">${c.score.toFixed(3)}<div class="bar ${i ? "" : "ok"}"><span style="width:${100 * c.score}%"></span></div></td>
        <td><div class="score-grid">${Object.entries(c.components).map(([k, v]) => `<span>${COMP_LABELS[k] || k}</span><div class="bar"><span style="width:${v == null ? 0 : 100 * v}%"></span></div><span class="v">${v == null ? "–" : v.toFixed(2)}</span>`).join("")}</div></td></tr>`).join("")}</table></div>`).join("")
      : '<p class="muted">Aucun fragment n\'atteint le score minimal.</p>') +
      `<p class="muted">Tables surlignées dans le diagramme UML : ${[...S.hits].map(esc).join(", ") || "aucune"}. ${tabLinks(text, "semantics")}</p>`;
  } catch (err) { toast(err.message); }
}
$("search-form").addEventListener("submit", search);

// ------------------------------------------------------------------ actions du schéma
$("sch-name").addEventListener("change", (e) => { S.schema.name = e.target.value.trim(); markDirty(); });
$("sch-version").addEventListener("change", (e) => { S.schema.version = Number(e.target.value) || 1; markDirty(); });
$("sch-desc").addEventListener("change", (e) => { S.schema.description = e.target.value; markDirty(); });
$("sch-save").addEventListener("click", save);
$("sch-validate").addEventListener("click", validate);
$("sch-export").addEventListener("click", () => download(`${S.schema.name}.schema.json`, JSON.stringify(S.schema, null, 2), "application/json"));
$("sch-import").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  try {
    const schema = JSON.parse(await f.text());
    if (shell.schemas.some((s) => s.name === schema.name)) {
      if (!confirm(`Le schéma « ${schema.name} » existe : le remplacer ?`)) return;
      await http.post(`/api/schema/activate/${encodeURIComponent(schema.name)}`);
      await http.put(`/api/schema?previous_name=${encodeURIComponent(schema.name)}`, schema);
      await refreshSchemas();
      await loadSchema();
    } else await createSchema(schema);
    toast("Schéma importé.", "info");
  } catch (err) { toast(err.message); }
  e.target.value = "";
});
$("sch-new").addEventListener("click", async () => {
  const name = prompt("Nom du nouveau schéma :");
  if (!name) return;
  try {
    await createSchema({ name, version: 1, description: "", entities: [{ name: "Entite", display_name: "", aliases: [], description: "", position: { x: 60, y: 60 }, attributes: [{ name: "id", type: "INTEGER", primary_key: true, nullable: false }] }], relationships: [], concepts: [] });
    await loadTables();
  } catch (err) { toast(err.message); }
});
$("sch-delete").addEventListener("click", async () => {
  if (!confirm(`Supprimer le schéma « ${S.original} » et sa base de données ?`)) return;
  try { await http.del(`/api/schema/${encodeURIComponent(S.original)}`); await refreshSchemas(); await loadSchema(); await loadTables(); } catch (err) { toast(err.message); }
});
$("ent-add").addEventListener("click", () => {
  let n = 1;
  while (entity(`Entite${n}`)) n++;
  const b = root.node().getBBox();
  S.schema.entities.push({ name: `Entite${n}`, display_name: "", aliases: [], description: "", position: { x: Math.round((b.x || 0) + (b.width || 0) + 40), y: Math.round(b.y || 40) }, attributes: [{ name: "id", type: "INTEGER", primary_key: true, nullable: false, unique: false, description: "", display_name: "", aliases: [], semantic_type: "", unit: "", examples: [] }] });
  S.sel = { kind: "entity", name: `Entite${n}` };
  markDirty();
  renderEditor();
  drawUML(false);
});
$("rel-add").addEventListener("click", () => {
  const es = S.schema.entities;
  if (es.length < 1) return;
  const src = S.sel?.kind === "entity" ? entity(S.sel.name) : es[0];
  const tgt = es.find((e) => e !== src) || src;
  S.schema.relationships.push({ name: "", source: src.name, source_attribute: src.attributes.find((a) => !a.primary_key)?.name || src.attributes[0]?.name || "", target: tgt.name, target_attribute: tgt.attributes.find((a) => a.primary_key)?.name || "", kind: "many_to_one", on_delete: "NO ACTION", description: "", role: "", aliases: [], source_cardinality: "0..N", target_cardinality: "1" });
  S.sel = { kind: "rel", index: S.schema.relationships.length - 1 };
  markDirty();
  renderEditor();
  drawUML(false);
});
$("uml-fit").addEventListener("click", fitUML);
$("uml-layout").addEventListener("click", autoLayout);

document.querySelector(".subtabs").addEventListener("click", (e) => {
  const b = e.target.closest(".subtab");
  if (!b) return;
  document.querySelectorAll(".subtab").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${b.dataset.pane}`));
  if (b.dataset.pane === "data") loadTables();
  if (b.dataset.pane === "uml") fitUML();
});

async function main() {
  await initShell();
  shell.onSchemaChange(async () => {
    if (S.dirty && !confirm("Des modifications du schéma ne sont pas enregistrées : les abandonner ?")) return;
    await loadSchema();
    await loadTables();
  });
  try {
    await Promise.all([loadSchema(), initSearch()]);
    if (shell.question) {
      document.querySelector('.subtab[data-pane="search"]').click();
      await search();
    }
  } catch (err) { toast(err.message); }
}

window.addEventListener("beforeunload", (e) => { if (S.dirty) { e.preventDefault(); e.returnValue = ""; } });
main();
