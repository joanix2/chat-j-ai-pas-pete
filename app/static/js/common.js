// Outils partagés par les quatre onglets : appels API, thème, schéma actif, tableaux, blocs de code, Markdown.
export const $ = (id) => document.getElementById(id);
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ------------------------------------------------------------------ API
export class ApiError extends Error {
  constructor(message, detail = {}, status = 0) {
    super(message);
    this.detail = detail;
    this.diagnostics = detail.diagnostics || [];
    this.status = status;
  }
}

export async function request(method, url, body) {
  const res = await fetch(url, {
    method,
    headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let detail;
    try { detail = (await res.json()).detail; } catch { detail = res.statusText; }
    if (Array.isArray(detail)) detail = detail.map((e) => `${(e.loc || []).slice(1).join(".")} : ${e.msg}`).join("; ");
    if (typeof detail === "string") throw new ApiError(detail, {}, res.status);
    throw new ApiError(detail?.message || "Erreur", detail || {}, res.status);
  }
  return res;
}

export const http = {
  get: async (url) => (await request("GET", url)).json(),
  post: async (url, body = {}) => (await request("POST", url, body)).json(),
  put: async (url, body = {}) => (await request("PUT", url, body)).json(),
  patch: async (url, body = {}) => (await request("PATCH", url, body)).json(),
  del: async (url, body) => (await request("DELETE", url, body)).json(),
};

// ------------------------------------------------------------------ notifications
export function toast(message, kind = "error") {
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = message;
  document.body.append(el);
  setTimeout(() => el.remove(), kind === "error" ? 7000 : 3000);
}

export function download(name, content, type = "text/plain") {
  const blob = content instanceof Blob ? content : new Blob([content], { type });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
    if (btn) { const old = btn.textContent; btn.textContent = "Copié"; setTimeout(() => { btn.textContent = old; }, 1200); }
  } catch { toast("Copie impossible (presse-papiers indisponible)"); }
}

// ------------------------------------------------------------------ coquille commune
export const shell = {
  schemas: [],
  active: null,
  listeners: [],
  onSchemaChange(fn) { this.listeners.push(fn); },
  question: document.body.dataset.question || new URLSearchParams(location.search).get("q") || "",
};

export async function refreshSchemas() {
  const r = await http.get("/api/schema/list");
  shell.schemas = r.schemas;
  shell.active = r.active;
  const sel = $("schema-select");
  if (sel) {
    sel.innerHTML = r.schemas.map((s) => `<option value="${esc(s.name)}" ${s.name === r.active ? "selected" : ""}>${esc(s.name)} (${s.entities})</option>`).join("");
  }
  return r;
}

export async function initShell() {
  $("theme-toggle")?.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("gp-theme", next);
    window.dispatchEvent(new Event("themechange"));
  });
  $("schema-select")?.addEventListener("change", async (e) => {
    try {
      await http.post(`/api/schema/activate/${encodeURIComponent(e.target.value)}`);
      shell.active = e.target.value;
      for (const fn of shell.listeners) await fn(shell.active);
    } catch (err) { toast(err.message); }
  });
  // les liens d'onglet conservent la question en cours (?q=)
  for (const a of document.querySelectorAll(".nav-tab")) {
    a.addEventListener("click", () => {
      const q = currentQuestion();
      if (q) a.href = `/${a.dataset.tab}?q=${encodeURIComponent(q)}`;
    });
  }
  try { await refreshSchemas(); } catch (err) { toast(err.message); }
}

let questionProvider = () => shell.question;
export function setQuestionProvider(fn) { questionProvider = fn; }
export function currentQuestion() { return (questionProvider() || "").trim(); }

export function tabLinks(question, except) {
  const q = encodeURIComponent(question);
  return [["syntax", "Syntaxe"], ["semantics", "Sémantique"], ["decision", "Décision"], ["chat", "Chat"]]
    .filter(([k]) => k !== except)
    .map(([k, l]) => `<a class="tablink" href="/${k}?q=${q}" title="Ouvrir cette question dans l'onglet ${l}">${l} ↗</a>`).join(" ");
}

// ------------------------------------------------------------------ coloration et blocs de code
const SQL_KW = /\b(SELECT|FROM|WHERE|AND|OR|NOT|JOIN|INNER|LEFT|RIGHT|OUTER|ON|AS|GROUP|BY|ORDER|ASC|DESC|LIMIT|OFFSET|DISTINCT|COUNT|SUM|AVG|MIN|MAX|BETWEEN|IN|LIKE|IS|NULL|HAVING|CASE|WHEN|THEN|ELSE|END|UNION|WITH)\b/gi;

export function highlight(code, lang) {
  let s = esc(code);
  if (lang === "sql") {
    s = s.replace(/(&#39;[^&]*?&#39;)/g, '<span class="hl-str">$1</span>')
      .replace(/(:[A-Za-z_][\w]*)/g, '<span class="hl-param">$1</span>')
      .replace(SQL_KW, (m) => `<span class="hl-kw">${m}</span>`)
      .replace(/\b(\d+(?:\.\d+)?)\b/g, '<span class="hl-num">$1</span>');
  } else if (lang === "json") {
    s = s.replace(/(&quot;[^&]*?&quot;)(\s*:)/g, '<span class="hl-key">$1</span>$2')
      .replace(/:\s*(&quot;[^&]*?&quot;)/g, (m, v) => m.replace(v, `<span class="hl-str">${v}</span>`))
      .replace(/\b(true|false|null)\b/g, '<span class="hl-kw">$1</span>')
      .replace(/([:\[,]\s*)(-?\d+(?:\.\d+)?)/g, '$1<span class="hl-num">$2</span>');
  } else if (lang === "dsl") {
    s = s.replace(/(&quot;[^&]*?&quot;)/g, '<span class="hl-str">$1</span>')
      .replace(/\b([A-Z][A-Za-z]+)(?=\()/g, '<span class="hl-fn">$1</span>')
      .replace(/\b(\d+(?:\.\d+)?)\b/g, '<span class="hl-num">$1</span>');
  }
  return s;
}

export function codeBlock(code, lang = "", { label } = {}) {
  return `<div class="code-block"><div class="code-head"><span>${esc(label || lang || "code")}</span>` +
    `<button class="copy-btn" type="button">Copier</button></div><pre><code class="lang-${esc(lang)}">${highlight(code, lang)}</code></pre></div>`;
}

// délégation : tout bouton .copy-btn copie le texte de son bloc
document.addEventListener("click", (e) => {
  const btn = e.target.closest(".copy-btn");
  if (!btn) return;
  const code = btn.closest(".code-block")?.querySelector("code");
  if (code) copyText(code.textContent, btn);
});

// ------------------------------------------------------------------ Markdown minimal et sûr (échappé d'abord)
export function markdown(src) {
  const blocks = [];
  let text = String(src ?? "").replace(/```(\w*)\n([\s\S]*?)```/g, (m, lang, code) => {
    blocks.push(codeBlock(code.replace(/\n$/, ""), lang));
    return `\u0000${blocks.length - 1}\u0000`;
  });
  text = esc(text)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  const out = [];
  let list = null;
  for (const line of text.split("\n")) {
    const m = /^\s*[-*]\s+(.*)$/.exec(line);
    if (m) { (list ||= []).push(`<li>${m[1]}</li>`); continue; }
    if (list) { out.push(`<ul>${list.join("")}</ul>`); list = null; }
    if (/^\u0000\d+\u0000$/.test(line.trim())) out.push(line.trim());
    else if (/^#{1,4}\s/.test(line)) out.push(`<h4>${line.replace(/^#+\s/, "")}</h4>`);
    else if (line.trim()) out.push(`<p>${line}</p>`);
  }
  if (list) out.push(`<ul>${list.join("")}</ul>`);
  return out.join("").replace(/\u0000(\d+)\u0000/g, (m, i) => blocks[Number(i)]);
}

// ------------------------------------------------------------------ tableau de résultats
function csvCell(v) {
  if (v === null || v === undefined) return "";
  const s = typeof v === "object" ? JSON.stringify(v) : String(v);
  return /[",\n;]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function toCSV(columns, rows) {
  return [columns.map(csvCell).join(","), ...rows.map((r) => r.map(csvCell).join(","))].join("\n");
}

function cmp(a, b) {
  if (a === null || a === undefined) return b === null || b === undefined ? 0 : 1;
  if (b === null || b === undefined) return -1;
  if (typeof a === "number" && typeof b === "number") return a - b;
  return String(a).localeCompare(String(b), "fr", { numeric: true });
}

/** Tableau paginé, triable (tri client), avec nombre de lignes et export CSV. */
export class DataTable {
  constructor(el, { pageSize = 25, name = "resultats" } = {}) {
    this.el = el;
    this.pageSize = pageSize;
    this.name = name;
    this.page = 0;
    this.sort = null;
    el.addEventListener("click", (e) => {
      const th = e.target.closest("th[data-col]");
      if (th) {
        const c = Number(th.dataset.col);
        this.sort = this.sort?.col === c ? { col: c, desc: !this.sort.desc } : { col: c, desc: false };
        this.page = 0;
        this.render();
      }
      const nav = e.target.closest("button[data-page]");
      if (nav) { this.page += Number(nav.dataset.page); this.render(); }
      if (e.target.closest("button.csv-btn")) download(`${this.name}.csv`, toCSV(this.columns, this.sorted()), "text/csv");
    });
  }

  set({ columns, rows, truncated = false, note = "" }) {
    this.columns = columns.map((c) => (typeof c === "string" ? c : c.name));
    this.rows = rows || [];
    this.truncated = truncated;
    this.note = note;
    this.page = 0;
    this.sort = null;
    this.render();
    return this;
  }

  sorted() {
    if (!this.sort) return this.rows;
    const { col, desc } = this.sort;
    return [...this.rows].sort((a, b) => (desc ? -1 : 1) * cmp(a[col], b[col]));
  }

  render() {
    const rows = this.sorted();
    const pages = Math.max(1, Math.ceil(rows.length / this.pageSize));
    this.page = Math.max(0, Math.min(this.page, pages - 1));
    const slice = rows.slice(this.page * this.pageSize, (this.page + 1) * this.pageSize);
    const head = this.columns.map((c, i) => {
      const arrow = this.sort?.col === i ? (this.sort.desc ? " ▼" : " ▲") : "";
      return `<th data-col="${i}" title="Trier">${esc(c)}${arrow}</th>`;
    }).join("");
    const body = slice.map((r) => `<tr>${r.map((v) => `<td class="${typeof v === "number" ? "num" : ""}">${v === null ? '<span class="null">NULL</span>' : esc(typeof v === "object" ? JSON.stringify(v) : v)}</td>`).join("")}</tr>`).join("");
    this.el.innerHTML =
      `<div class="dt-bar"><span>${rows.length} ligne${rows.length > 1 ? "s" : ""}${this.truncated ? " (tronqué)" : ""}${this.note ? " · " + esc(this.note) : ""}</span>` +
      `<span class="spacer"></span>` +
      (pages > 1 ? `<button data-page="-1" ${this.page === 0 ? "disabled" : ""}>◀</button><span>page ${this.page + 1}/${pages}</span><button data-page="1" ${this.page >= pages - 1 ? "disabled" : ""}>▶</button>` : "") +
      `<button class="csv-btn" type="button" title="Exporter toutes les lignes en CSV">CSV</button></div>` +
      `<div class="dt-scroll"><table class="dt"><thead><tr>${head}</tr></thead><tbody>${body || `<tr><td colspan="${this.columns.length || 1}" class="muted">aucune ligne</td></tr>`}</tbody></table></div>`;
  }
}

// ------------------------------------------------------------------ divers
export function fmtMs(ms) { return ms == null ? "–" : ms < 1 ? `${ms.toFixed(2)} ms` : ms < 1000 ? `${ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(2)} s`; }
export function pct(x) { return x == null ? "–" : `${(100 * x).toFixed(1)} %`; }

export const STATUS_LABELS = {
  answered: ["Réponse", "ok"], partial: ["Réponse partielle", "warn"],
  unreliable: ["Génération non conditionnée", "warn"], failed: ["Pas de réponse fiable", "bad"],
};

export function statusBadge(status) {
  const [label, cls] = STATUS_LABELS[status] || [status, ""];
  return `<span class="badge ${cls}">${esc(label)}</span>`;
}

export function pollJob(id, onUpdate, interval = 800) {
  return new Promise((resolve, reject) => {
    const tick = async () => {
      try {
        const j = await http.get(`/api/jobs/${id}`);
        onUpdate?.(j);
        if (j.status === "done") return resolve(j);
        if (j.status === "error" || j.status === "cancelled") return reject(new Error(j.error || j.status));
        setTimeout(tick, interval);
      } catch (e) { reject(e); }
    };
    tick();
  });
}
