// Arbre hiérarchique (d3.tree) pour l'arbre de dérivation et l'AST normalisé.
// Prend en charge le zoom/déplacement, le repliement, la sélection et le rejeu par étapes.

const DY = 20; // espacement vertical des feuilles

const isAst = (kind) => kind === "ast";

function labelOf(kind, d) {
  if (isAst(kind)) {
    if (d.type === "token") return JSON.stringify(d.value);
    return d.value != null ? `${d.type} = ${d.value}` : d.type;
  }
  return d.type === "terminal" ? JSON.stringify(d.name) : d.name;
}

function filterStep(n, step) {
  if (n.created > step) return null;
  const children = n.children.map((c) => filterStep(c, step)).filter(Boolean);
  const pending = n.type === "nonterminal" && (n.expanded == null || n.expanded > step);
  return { ...n, children, _pending: pending, _fresh: n.expanded === step };
}

function countDescendants(n) {
  return (n.children || []).reduce((s, c) => s + 1 + countDescendants(c), 0);
}

export class AstTree {
  constructor(svgEl, { onSelect = () => {} } = {}) {
    this.svgEl = svgEl;
    this.svg = d3.select(svgEl);
    this.onSelect = onSelect;
    this.kind = "derivation";
    this.data = null;
    this.step = null;
    this.focusId = null;
    this.selectedId = null;
    this.collapsed = new Set();
    this.layer = this.svg.append("g");
    this.linkLayer = this.layer.append("g");
    this.nodeLayer = this.layer.append("g");
    this.zoom = d3.zoom().scaleExtent([0.1, 4]).on("zoom", (e) => {
      this.transform = e.transform;
      this.layer.attr("transform", e.transform);
    });
    this.transform = d3.zoomIdentity;
    this.svg.call(this.zoom).on("dblclick.zoom", null);
    this.svg.on("click", (e) => { if (e.target === this.svgEl) this.select(null); });
  }

  /** @param kind "derivation" | "ast" */
  setTree(data, kind, { keepCollapsed = false, fit = true, step = null, focusId = null } = {}) {
    const same = this.data && data && this.kind === kind;
    this.data = data;
    this.kind = kind;
    this.step = step;
    this.focusId = focusId;
    if (!keepCollapsed || !same) this.collapsed = new Set();
    if (!data) this.selectedId = null;
    this._build(fit, !fit);
  }

  setStep(step, focusId = null) {
    this.step = step;
    this.focusId = focusId;
    this._build(false, true);
  }

  select(id) {
    this.selectedId = id;
    this.nodeLayer.selectAll("g.t-node").classed("selected", (d) => d.data.id === id);
    this.onSelect(id == null ? null : this._find(this.data, id));
  }

  _find(n, id) {
    if (!n) return null;
    if (n.id === id) return n;
    for (const c of n.children || []) { const r = this._find(c, id); if (r) return r; }
    return null;
  }

  expandAll() { this.collapsed.clear(); this._build(false); }

  collapseAll() {
    this.collapsed.clear();
    if (this.data) {
      const walk = (n, depth) => { if (depth >= 1 && n.children?.length) this.collapsed.add(n.id); n.children?.forEach((c) => walk(c, depth + 1)); };
      walk(this.data, 0);
    }
    this._build(false);
  }

  _view() {
    if (!this.data) return null;
    if (!isAst(this.kind) && this.step != null) return filterStep(this.data, this.step);
    const mark = (n) => ({ ...n, children: n.children.map(mark), _pending: !isAst(this.kind) && n.type === "nonterminal" && n.production == null, _fresh: false });
    return mark(this.data);
  }

  _build(fit, ensureVisible = false) {
    const view = this._view();
    const dur = 220;
    if (!view) {
      this.linkLayer.selectAll("*").remove();
      this.nodeLayer.selectAll("*").remove();
      return;
    }
    const root = d3.hierarchy(view, (d) => (this.collapsed.has(d.id) ? null : d.children));
    d3.tree().nodeSize([DY, 1]).separation(() => 1)(root);

    const colW = [];
    root.each((n) => {
      const w = labelOf(this.kind, n.data).length * 6.6 + 44;
      colW[n.depth] = Math.max(colW[n.depth] || 0, w);
    });
    const xs = [0];
    for (let i = 1; i < colW.length; i++) xs[i] = xs[i - 1] + colW[i - 1];
    root.each((n) => { n.y = xs[n.depth]; });
    this.nodes = root.descendants();

    const link = d3.linkHorizontal().x((d) => d.y).y((d) => d.x);
    this.linkLayer.selectAll("path.t-link").data(root.links(), (d) => d.target.data.id)
      .join((enter) => enter.append("path").attr("class", "t-link").attr("opacity", 0))
      .attr("d", link).attr("opacity", 0.7);

    const self = this;
    const sel = this.nodeLayer.selectAll("g.t-node").data(this.nodes, (d) => d.data.id)
      .join((enter) => {
        const g = enter.append("g").attr("opacity", 0).on("click", (e, d) => {
          e.stopPropagation();
          if (e.target.tagName === "circle" && (d.data.children.length || self.collapsed.has(d.data.id))) {
            if (self.collapsed.has(d.data.id)) self.collapsed.delete(d.data.id); else self.collapsed.add(d.data.id);
            self.selectedId = d.data.id;
            self._build(false);
            self.onSelect(self._find(self.data, d.data.id));
          } else self.select(d.data.id);
        });
        g.append("circle").attr("r", 5.5);
        g.append("text").attr("class", "lbl").attr("x", 10).attr("dy", "0.32em");
        g.append("text").attr("class", "badge").attr("x", 10).attr("dy", "0.32em");
        g.append("title");
        return g;
      });

    sel.attr("class", (d) => {
      const c = ["t-node"];
      if (isAst(this.kind)) c.push(d.data.type === "token" ? "token" : "ast");
      else c.push(d.data.type);
      if (d.data._pending) c.push("pending");
      if (d.data._fresh) c.push("fresh");
      if (this.collapsed.has(d.data.id)) c.push("collapsed");
      if (d.data.id === this.focusId) c.push("focus");
      if (d.data.id === this.selectedId) c.push("selected");
      return c.join(" ");
    });
    sel.select("text.lbl").text((d) => labelOf(this.kind, d.data));
    sel.select("text.badge").attr("dx", (d) => labelOf(this.kind, d.data).length * 6.6 + 4)
      .text((d) => (this.collapsed.has(d.data.id) ? `+${countDescendants(d.data)}` : ""));
    sel.select("title").text((d) => (isAst(this.kind) ? d.data.production || "" : d.data.production ? `${d.data.name} → ${d.data.production}` : d.data.name));
    sel.transition().duration(dur).attr("transform", (d) => `translate(${d.y},${d.x})`).attr("opacity", 1);

    if (fit) this.fit(false);
    else if (ensureVisible) this._ensureVisible();
  }

  _bounds() {
    if (!this.nodes?.length) return null;
    const x0 = d3.min(this.nodes, (n) => n.y), x1 = d3.max(this.nodes, (n) => n.y + labelOf(this.kind, n.data).length * 6.6 + 24);
    const y0 = d3.min(this.nodes, (n) => n.x) - 12, y1 = d3.max(this.nodes, (n) => n.x) + 12;
    return { x0, x1, y0, y1 };
  }

  _ensureVisible() {
    const b = this._bounds();
    if (!b) return;
    const { width, height } = this.svgEl.getBoundingClientRect();
    const t = this.transform;
    const out = t.applyX(b.x0) < 0 || t.applyX(b.x1) > width || t.applyY(b.y0) < 0 || t.applyY(b.y1) > height;
    if (out) this.fit(true);
  }

  fit(animate = true) {
    const b = this._bounds();
    if (!b) return;
    const { width, height } = this.svgEl.getBoundingClientRect();
    if (!width || !height) return;
    const k = Math.min(1.3, 0.92 / Math.max((b.x1 - b.x0) / width, (b.y1 - b.y0) / height, 1e-6));
    const t = d3.zoomIdentity.translate(16 - k * b.x0, height / 2 - (k * (b.y0 + b.y1)) / 2).scale(k);
    (animate ? this.svg.transition().duration(300) : this.svg).call(this.zoom.transform, t);
  }
}
