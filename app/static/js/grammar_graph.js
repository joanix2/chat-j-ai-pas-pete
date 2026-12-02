// Graphe statique des dépendances grammaticales (non-terminaux, productions, terminaux)
// et surcouche dynamique des actions de dérivation. D3 est chargé globalement (d3.min.js).

const MAX_LABEL = 26;

const clip = (s) => (s.length > MAX_LABEL ? s.slice(0, MAX_LABEL - 1) + "…" : s);

function boundary(n, tx, ty) {
  const dx = tx - n.x, dy = ty - n.y;
  const len = Math.hypot(dx, dy) || 1;
  if (n.kind === "production") return [n.x + (dx / len) * n.r, n.y + (dy / len) * n.r];
  const sx = dx === 0 ? Infinity : n.w / 2 / Math.abs(dx);
  const sy = dy === 0 ? Infinity : n.h / 2 / Math.abs(dy);
  const s = Math.min(sx, sy);
  return [n.x + dx * s, n.y + dy * s];
}

export class GrammarGraph {
  constructor(svgEl, { onSelect = () => {} } = {}) {
    this.svgEl = svgEl;
    this.svg = d3.select(svgEl);
    this.onSelect = onSelect;
    this.nodes = [];
    this.links = [];
    this.positions = new Map(); // id -> {x, y, pinned}
    this.view = "static";
    this.reach = "out";
    this.selected = null;
    this.overlay = null;

    const defs = this.svg.append("defs");
    for (const [id, cls] of [["arrow", ""], ["arrow-rec", "rec"]]) {
      defs.append("marker").attr("id", id).attr("class", cls).attr("viewBox", "0 -5 10 10").attr("refX", 10)
        .attr("markerWidth", 7).attr("markerHeight", 7).attr("orient", "auto")
        .append("path").attr("d", "M0,-4L10,0L0,4Z");
    }
    this.layer = this.svg.append("g");
    this.linkLayer = this.layer.append("g");
    this.labelLayer = this.layer.append("g");
    this.nodeLayer = this.layer.append("g");

    this.zoom = d3.zoom().scaleExtent([0.08, 4]).on("zoom", (e) => this.layer.attr("transform", e.transform));
    this.svg.call(this.zoom).on("dblclick.zoom", null);
    this.svg.on("click", (e) => { if (e.target === this.svgEl) this.select(null); });

    this.sim = d3.forceSimulation()
      .force("link", d3.forceLink().id((d) => d.id).distance((l) => (l.kind === "alternative" ? 55 : 75)).strength(0.8))
      .force("charge", d3.forceManyBody().strength(-420).distanceMax(500))
      .force("collide", d3.forceCollide().radius((d) => Math.max(d.w, d.h) / 2 + 8))
      .force("x", d3.forceX(0).strength(0.035))
      .force("y", d3.forceY(0).strength(0.035))
      .stop()
      .on("tick", () => this._ticked());
  }

  // -- données ------------------------------------------------------------
  setData(graph) {
    const first = this.nodes.length === 0;
    for (const n of this.nodes) this.positions.set(n.id, { x: n.x, y: n.y, pinned: n.fx != null });

    const byId = new Map();
    this.nodes = graph.nodes.map((src) => {
      const n = { ...src };
      if (n.kind === "production") { n.r = 11; n.w = n.h = 22; }
      else if (n.kind === "nonterminal") { n.label = (n.start ? "▸ " : "") + n.label; n.w = Math.max(54, n.label.length * 7.4 + 20); n.h = 26; }
      else { n.w = Math.min(n.label.length, MAX_LABEL) * 6.6 + 14; n.h = 20; }
      const p = this.positions.get(n.id);
      if (p) { n.x = p.x; n.y = p.y; if (p.pinned) { n.fx = p.x; n.fy = p.y; } }
      byId.set(n.id, n);
      return n;
    });
    // un nouveau nœud apparaît près d'un voisin déjà placé
    for (const e of graph.edges) {
      const a = byId.get(e.source), b = byId.get(e.target);
      if (a.x == null && b.x != null) { a.x = b.x + 20; a.y = b.y + 20; }
      if (b.x == null && a.x != null) { b.x = a.x + 20; b.y = a.y + 20; }
    }

    const groups = new Map();
    this.links = graph.edges.map((src) => {
      const l = { ...src, sid: src.source, tid: src.target };
      l.targetKind = byId.get(src.target).kind;
      const key = [src.source, src.target].sort().join("|");
      (groups.get(key) || groups.set(key, []).get(key)).push(l);
      return l;
    });
    for (const g of groups.values()) g.forEach((l, i) => { l.curve = (i - (g.length - 1) / 2) * 34; });

    this.out = new Map(); this.in = new Map();
    for (const l of this.links) {
      (this.out.get(l.sid) || this.out.set(l.sid, []).get(l.sid)).push(l);
      (this.in.get(l.tid) || this.in.set(l.tid, []).get(l.tid)).push(l);
    }
    if (this.selected && !byId.has(this.selected)) this.selected = null;

    this.sim.nodes(this.nodes);
    this.sim.force("link").links(this.links);
    this._render();
    this._settle(first ? 220 : 70, first ? 1 : 0.4);
    if (first) this.fit(false);
    this._applyHighlight();
    this._applyOverlay();
  }

  _settle(ticks, alpha) {
    this.sim.alpha(alpha).stop();
    for (let i = 0; i < ticks; i++) this.sim.tick();
    this.sim.alpha(0).stop();
    this._ticked();
  }

  // -- rendu --------------------------------------------------------------
  _render() {
    this.linkSel = this.linkLayer.selectAll("path.g-link").data(this.links, (d) => d.id)
      .join((enter) => enter.append("path"))
      .attr("class", (d) => `g-link ${d.kind === "alternative" ? "alt" : "seq"}${d.recursive ? " recursive" : ""}` +
        `${d.kind === "sequence" && d.targetKind === "terminal" ? " seq-term" : ""}`)
      .attr("marker-end", (d) => (d.recursive ? "url(#arrow-rec)" : "url(#arrow)"));

    const seq = this.links.filter((l) => l.kind === "sequence");
    this.orderSel = this.labelLayer.selectAll("text.g-order").data(seq, (d) => d.id)
      .join((enter) => enter.append("text"))
      .attr("class", (d) => `g-order${d.targetKind === "terminal" ? " seq-term" : ""}`)
      .text((d) => d.order);

    const self = this;
    this.nodeSel = this.nodeLayer.selectAll("g.g-node").data(this.nodes, (d) => d.id)
      .join((enter) => {
        const g = enter.append("g").on("click", (e, d) => { e.stopPropagation(); self.select(d.id); })
          .on("dblclick", (e, d) => { e.stopPropagation(); d.fx = d.fy = null; d3.select(e.currentTarget).classed("pinned", false); });
        g.each(function (d) {
          const el = d3.select(this);
          if (d.kind === "production") {
            el.append("circle").attr("r", d.r);
            el.append("text").attr("class", "idx");
            el.append("text").attr("class", "g-count").attr("y", -d.r - 4);
          } else {
            el.append("rect").attr("rx", d.kind === "terminal" ? 9 : 5);
          }
          if (d.kind !== "production") el.append("text").attr("class", "lbl");
          el.append("title");
        });
        g.call(d3.drag()
          .on("start", (e, d) => { if (!e.active) self.sim.alphaTarget(0.2).restart(); d.fx = d.x; d.fy = d.y; })
          .on("drag", (e, d) => { d.fx = e.x; d.fy = e.y; })
          .on("end", (e) => { if (!e.active) self.sim.alphaTarget(0); }));
        return g;
      });

    this.nodeSel
      .attr("class", (d) => {
        const c = ["g-node", d.kind === "nonterminal" ? "nt" : d.kind === "production" ? "prod" : "term"];
        if (d.start) c.push("start");
        if (d.undefined) c.push("undefined");
        if (d.kind === "nonterminal" && d.productive === false) c.push("unproductive");
        if (d.recursive) c.push("recursive");
        return c.join(" ");
      })
      .each(function (d) {
        const el = d3.select(this);
        el.select("rect").attr("x", -d.w / 2).attr("y", -d.h / 2).attr("width", d.w).attr("height", d.h);
        el.select("text.lbl").text(clip(d.label));
        el.select("text.idx").text(d.label);
        el.select("title").text(d.kind === "production" ? `${d.rule} ::= ${d.text}` :
          d.kind === "nonterminal" ? `${d.rule}${d.undefined ? " (non définie)" : ""}` : d.text);
      });
  }

  _ticked() {
    if (!this.linkSel) return;
    this.linkSel.attr("d", (d) => this._path(d));
    this.orderSel.attr("transform", (d) => {
      const [x, y] = this._quadPoint(d, 0.6);
      return `translate(${x},${y - 4})`;
    });
    this.nodeSel.attr("transform", (d) => `translate(${d.x},${d.y})`).classed("pinned", (d) => d.fx != null);
  }

  _control(d) {
    const a = d.source, b = d.target;
    const [p, q] = a.id < b.id ? [a, b] : [b, a];
    const len = Math.hypot(q.x - p.x, q.y - p.y) || 1;
    const nx = -(q.y - p.y) / len, ny = (q.x - p.x) / len;
    return [(a.x + b.x) / 2 + nx * d.curve, (a.y + b.y) / 2 + ny * d.curve];
  }

  _path(d) {
    const [cx, cy] = this._control(d);
    const [sx, sy] = boundary(d.source, cx, cy);
    const [ex, ey] = boundary(d.target, cx, cy);
    d._pts = [sx, sy, cx, cy, ex, ey];
    return `M${sx},${sy}Q${cx},${cy} ${ex},${ey}`;
  }

  _quadPoint(d, t) {
    if (!d._pts) return [0, 0];
    const [sx, sy, cx, cy, ex, ey] = d._pts, u = 1 - t;
    return [u * u * sx + 2 * u * t * cx + t * t * ex, u * u * sy + 2 * u * t * cy + t * t * ey];
  }

  // -- interactions ---------------------------------------------------------
  select(id) {
    this.selected = id;
    this._applyHighlight();
    this.onSelect(id ? this.nodes.find((n) => n.id === id) : null);
  }

  setReachMode(mode) { this.reach = mode; this._applyHighlight(); }

  setView(view) {
    this.view = view;
    this.svg.classed("view-dynamic", view === "dynamic");
  }

  _applyHighlight() {
    if (!this.nodeSel) return;
    const sel = this.selected;
    this.nodeSel.classed("selected", (d) => d.id === sel);
    if (!sel || this.reach === "none") {
      this.nodeSel.classed("dim", false);
      this.linkSel.classed("dim", false).classed("hl", false);
      this.orderSel.classed("dim", false);
      return;
    }
    const adj = this.reach === "out" ? this.out : this.in;
    const nodes = new Set([sel]), edges = new Set(), stack = [sel];
    while (stack.length) {
      const id = stack.pop();
      for (const l of adj.get(id) || []) {
        edges.add(l.id);
        const next = this.reach === "out" ? l.tid : l.sid;
        if (!nodes.has(next)) { nodes.add(next); stack.push(next); }
      }
    }
    this.nodeSel.classed("dim", (d) => !nodes.has(d.id));
    this.linkSel.classed("dim", (d) => !edges.has(d.id)).classed("hl", (d) => edges.has(d.id));
    this.orderSel.classed("dim", (d) => !edges.has(d.id));
  }

  // overlay : { focusRule, available: [prodId], chosen: prodId, counts: {prodId: n} } ou null
  setOverlay(overlay) {
    this.overlay = overlay;
    this._applyOverlay();
  }

  _applyOverlay() {
    if (!this.nodeSel) return;
    const o = this.overlay || {};
    const avail = new Set(o.available || []);
    const pid = (d) => d.production_id;
    this.nodeSel
      .classed("focus", (d) => d.kind === "nonterminal" && !!o.focusRule && d.rule === o.focusRule)
      .classed("available", (d) => d.kind === "production" && avail.has(pid(d)))
      .classed("chosen", (d) => d.kind === "production" && !!o.chosen && pid(d) === o.chosen);
    this.nodeSel.select("text.g-count").text((d) => (o.counts && o.counts[pid(d)] ? `×${o.counts[pid(d)]}` : ""));
    this.linkSel
      .classed("available", (d) => d.kind === "alternative" && avail.has(d.tid.slice(5)))
      .classed("chosen", (d) => d.kind === "alternative" && !!o.chosen && d.tid === `prod:${o.chosen}`);
  }

  relayout() {
    for (const n of this.nodes) { n.fx = n.fy = null; n.x = n.y = undefined; }
    this.positions.clear();
    this.sim.nodes(this.nodes);
    this._settle(220, 1);
    this.fit();
  }

  fit(animate = true) {
    if (!this.nodes.length) return;
    const { width, height } = this.svgEl.getBoundingClientRect();
    if (!width || !height) return;
    const x0 = d3.min(this.nodes, (n) => n.x - n.w / 2), x1 = d3.max(this.nodes, (n) => n.x + n.w / 2);
    const y0 = d3.min(this.nodes, (n) => n.y - n.h / 2), y1 = d3.max(this.nodes, (n) => n.y + n.h / 2);
    const k = Math.min(1.4, 0.9 / Math.max((x1 - x0) / width, (y1 - y0) / height, 1e-6));
    const t = d3.zoomIdentity.translate(width / 2 - (k * (x0 + x1)) / 2, height / 2 - (k * (y0 + y1)) / 2).scale(k);
    (animate ? this.svg.transition().duration(350) : this.svg).call(this.zoom.transform, t);
  }
}
