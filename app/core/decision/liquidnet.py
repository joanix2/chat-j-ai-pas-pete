"""Réseau liquide conditionné par le schéma : modèle de décision `liquidnet`.

Le schéma UML (tables, colonnes, types, clés, associations, profil du contenu) est encodé une fois par base ; il règle
la dynamique d'une cellule CfC (Hasani et al., « closed-form continuous-time ») par modulation FiLM. Seule la question
entre dans la cellule : embeddings de mots statiques et liens symboliques déjà calculés par l'analyse (« ce mot
désigne `teacher.Age` »). À chaque transition du graphe, une tête compare les états de la question aux options
autorisées (nœuds du schéma ou productions de la grammaire). La grammaire garantit la validité ; le réseau tranche.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from ..transition import Action, State
from .models import DecisionModel

# -- clés stables des options et liens de la question (partagées entre collecte et inférence) ----------------------
def option_key(state: State, action: Action) -> dict[str, Any]:
    """Identité d'une option : production (libellé de la grammaire, identique d'une base à l'autre) ou candidat
    (nœud du schéma `Table.col` / `Table`, sinon genre de valeur)."""
    node = state.nodes[action.node_id]
    rule = node.symbol
    if action.kind == "production":
        prod = state.grammar.grammar.production(action.production_id or "")
        return {"kind": "production", "rule": rule, "label": prod.label or action.label or ""}
    c = action.candidate
    if c is None:
        return {"kind": "other", "rule": rule, "label": action.label or ""}
    md = c.metadata or {}
    target = md.get("qualified") or (c.name if c.kind == "table" else None) or md.get("table")
    return {"kind": c.kind or "candidate", "rule": rule, "target": target, "type": c.type,
            "input_type": md.get("input_type"), "label": c.name}


def question_links(context: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Candidats de l'analyse (positions dans le texte de travail, type, cible du schéma, préférence)."""
    out = []
    for c in context.get("candidates", []):
        md = c.get("metadata") or {}
        nv = c.get("normalized_value")
        target = md.get("qualified") or md.get("attribute") or md.get("table")
        if target is None and isinstance(nv, dict):
            for k in ("qualified", "table", "target"):
                if isinstance(nv.get(k), str):
                    target = nv[k]
                    break
        out.append({"start": c["start"], "end": c["end"], "type": c["type"], "target": target,
                    "preferred": bool(c.get("preferred"))})
    return out


_WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def words(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in _WORD.finditer(text)]


# -- vocabulaires fixes (sauvegardés avec le modèle) -------------------------------------------------------------
LINK_TYPES = ("TABLE", "ATTRIBUTE", "ENTITY", "TEXT", "INTEGER", "DECIMAL", "MONEY", "QUANTITY", "PERCENT", "DATE",
              "DATE_RANGE", "TIME", "DURATION", "BOOLEAN", "AGGREGATION", "ORDER", "COMPARISON", "OPERATOR",
              "RELATIONSHIP", "NEGATION")
OPTION_KINDS = ("production", "attribute", "table", "join_condition", "value", "entity", "comparator", "operator",
                "aggregate", "order", "limit", "other")
DATA_TYPES = ("INTEGER", "FLOAT", "TEXT", "BOOLEAN", "DATE", "DATETIME")
NODE_FLAGS = 8
_CAMEL = re.compile(r"[_\s]+|(?<=[a-z])(?=[A-Z])")


def name_words(name: str) -> str:
    return " ".join(w for w in _CAMEL.split(name or "") if w).lower()


# -- embeddings de mots statiques ----------------------------------------------------------------------------------
class StaticEmbeddings:
    """Table d'entrée d'un encodeur préentraîné, lue sans passe transformer : vecteur d'un mot = moyenne de ses
    sous-mots. Coût : une recherche dans une table."""

    MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self, model: str = MODEL):
        import numpy as np
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        m = AutoModel.from_pretrained(model, local_files_only=True)
        self.table = m.get_input_embeddings().weight.detach().numpy().astype(np.float32)
        del m
        self.dim = self.table.shape[1]
        self._cache: dict[str, Any] = {}

    def __call__(self, text: str) -> Any:
        import numpy as np

        key = text.lower()
        v = self._cache.get(key)
        if v is None:
            ids = self.tok(key, add_special_tokens=False)["input_ids"]
            v = self.table[ids].mean(0) if ids else np.zeros(self.dim, np.float32)
            self._cache[key] = v
        return v


_STATIC: dict[str, StaticEmbeddings] = {}


def static_embeddings() -> StaticEmbeddings:
    if "default" not in _STATIC:
        _STATIC["default"] = StaticEmbeddings()
    return _STATIC["default"]


# -- entrées du réseau (numpy ; indépendantes des poids) ------------------------------------------------------------
def node_encoder(kind: str) -> Any:
    """Lecture des nœuds du schéma par le méta-réseau : `static` (mots statiques) ou `liquid` (encodeur gelé
    LFM2.5-Encoder-230M, contextuel ; exécuté une fois par base, la latence par question n'en dépend pas)."""
    if kind == "liquid":
        from .reader import shared_reader

        return shared_reader(max_length=64)
    return None


def schema_inputs(schema: Any, profiles: Mapping[str, Any] | None, emb: StaticEmbeddings,
                  encoder: Any = None) -> dict[str, Any]:
    """Graphe UML : nœuds (tables puis colonnes), traits, arêtes, index `Table` / `Table.col` -> nœud. Avec
    `encoder`, chaque nœud est lu dans son contexte (« colonne section description (text) de la table sections »)."""
    import numpy as np

    profiles = profiles or {}
    names, texts, flags, index = [], [], [], {}
    fks = {(r.source, r.source_attribute) for r in schema.relationships}
    for e in schema.entities:
        index[e.name] = len(names)
        names.append(" ".join([name_words(e.name), *e.aliases, e.display_name or ""]).strip())
        texts.append(f"table {names[-1]} : " + ", ".join(name_words(a.name) for a in e.attributes[:24]))
        flags.append([1, 0, 0, 0, 0, 0, 0, 0])
    edges = []
    for e in schema.entities:
        t = index[e.name]
        for a in e.attributes:
            q = f"{e.name}.{a.name}"
            i = len(names)
            index[q] = i
            names.append(" ".join([name_words(a.name), *a.aliases, a.display_name or ""]).strip())
            texts.append(f"colonne {names[-1]} ({a.type.lower()}) de la table {name_words(e.name)}")
            p = profiles.get(q)
            ty = [1.0 if a.type == d else 0.0 for d in DATA_TYPES]
            flags.append([0, float(a.primary_key), float((e.name, a.name) in fks), float(a.unique),
                          float(bool(p and p.get("numeric_text"))), float(p is not None),
                          float(np.log1p(p["distinct"]) / 10 if p else 0.0), 0.0] + ty)
            edges += [(i, t, 0), (t, i, 1)]
    for r in schema.relationships:
        a, b = index.get(r.source), index.get(r.target)
        ca, cb = index.get(f"{r.source}.{r.source_attribute}"), index.get(f"{r.target}.{r.target_attribute}")
        rel = 2 if r.kind == "one_to_one" else 3
        if a is not None and b is not None:
            edges += [(a, b, rel), (b, a, rel)]
        if ca is not None and cb is not None:
            edges += [(ca, cb, 4), (cb, ca, 4)]
    flags = [f + [0.0] * (NODE_FLAGS + len(DATA_TYPES) - len(f)) for f in flags]
    vecs = encoder.pooled(texts) if encoder is not None else np.stack([emb(n) for n in names])
    return {"names": np.asarray(vecs, np.float32),
            "flags": np.asarray(flags, np.float32), "edges": np.asarray(edges or [(0, 0, 0)], np.int64),
            "index": index}


def question_inputs(question: str, links: Sequence[Mapping[str, Any]], index: Mapping[str, int],
                    emb: StaticEmbeddings) -> dict[str, Any]:
    """Par mot : vecteur statique, types des candidats qui le couvrent, nœud du schéma lié (préféré d'abord)."""
    import numpy as np

    ws = words(question) or [("?", 0, 1)]
    vec = np.stack([emb(w) for w, _, _ in ws]).astype(np.float32)
    types = np.zeros((len(ws), len(LINK_TYPES) + 1), np.float32)
    node = np.full(len(ws), -1, np.int64)
    for i, (_, s, e) in enumerate(ws):
        best = None
        for l in links:
            if l["start"] < e and s < l["end"]:
                k = LINK_TYPES.index(l["type"]) if l["type"] in LINK_TYPES else len(LINK_TYPES)
                types[i, k] = max(types[i, k], 1.0 if l["preferred"] else 0.5)
                tgt = l.get("target")
                if tgt in index and (best is None or (l["preferred"] and not best[1])):
                    best = (index[tgt], l["preferred"])
        if best is not None:
            node[i] = best[0]
    return {"vec": vec, "types": types, "node": node}


def option_inputs(keys: Sequence[Mapping[str, Any]], index: Mapping[str, int], productions: Mapping[str, int],
                  emb: StaticEmbeddings) -> dict[str, Any]:
    import numpy as np

    n = len(keys)
    kind = np.zeros(n, np.int64)
    prod = np.zeros(n, np.int64)  # 0 = inconnue / pas une production
    node = np.full(n, -1, np.int64)
    vec = np.zeros((n, emb.dim), np.float32)
    for i, k in enumerate(keys):
        kd = k.get("kind", "other")
        kind[i] = OPTION_KINDS.index(kd) if kd in OPTION_KINDS else len(OPTION_KINDS) - 1
        if kd == "production":
            prod[i] = productions.get(f"{k.get('rule')}|{k.get('label')}", 0)
        tgt = k.get("target")
        if tgt in index:
            node[i] = index[tgt]
        vec[i] = emb(str(k.get("label") or ""))
    return {"kind": kind, "prod": prod, "node": node, "vec": vec}


# -- réseau ---------------------------------------------------------------------------------------------------------
try:
    import torch
    from torch import nn
    from torch.nn import functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


if HAS_TORCH:

    class SchemaGraphEncoder(nn.Module):
        """Passage de messages sur le graphe UML (5 types d'arêtes) -> vecteur par nœud et résumé du schéma."""

        def __init__(self, emb_dim: int, d: int, rounds: int = 2, n_rel: int = 5):
            super().__init__()
            self.inp = nn.Linear(emb_dim + NODE_FLAGS + len(DATA_TYPES), d)
            self.rel = nn.ModuleList([nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_rel)])
                                      for _ in range(rounds)])
            self.self_ = nn.ModuleList([nn.Linear(d, d) for _ in range(rounds)])
            self.summary = nn.Sequential(nn.Linear(2 * d, d), nn.Tanh())

        def forward(self, names: "torch.Tensor", flags: "torch.Tensor", edges: "torch.Tensor",
                    graph: bool = True) -> tuple["torch.Tensor", "torch.Tensor"]:
            h = torch.tanh(self.inp(torch.cat([names, flags], -1)))
            if graph:
                src, dst, rel = edges[:, 0], edges[:, 1], edges[:, 2]
                for layers, self_l in zip(self.rel, self.self_):
                    msg = torch.zeros_like(h)
                    for r, lin in enumerate(layers):
                        m = rel == r
                        if m.any():
                            msg.index_add_(0, dst[m], lin(h[src[m]]))
                    deg = torch.zeros(h.shape[0], 1).index_add_(0, dst, torch.ones(len(dst), 1)).clamp(min=1)
                    h = torch.tanh(self_l(h) + msg / deg) + h
            is_table = flags[:, 0:1]
            tables = (h * is_table).sum(0) / is_table.sum().clamp(min=1)
            cols = (h * (1 - is_table)).sum(0) / (1 - is_table).sum().clamp(min=1)
            return h, self.summary(torch.cat([tables, cols]))

    class CfCCell(nn.Module):
        """Cellule CfC (« closed-form continuous-time », Hasani et al. 2022) : mélange de deux cibles par une porte
        dépendant d'une constante de temps ; ici la projection d'entrée et la constante de temps sont modulées par le
        schéma (FiLM)."""

        def __init__(self, inp: int, d: int):
            super().__init__()
            self.x = nn.Linear(inp, d)
            self.backbone = nn.Sequential(nn.Linear(2 * d, d), nn.Tanh())
            self.f, self.g, self.k = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
            self.tau = nn.Parameter(torch.zeros(d))

        def forward(self, xs: "torch.Tensor", gamma: "torch.Tensor", beta: "torch.Tensor",
                    dtau: "torch.Tensor") -> "torch.Tensor":
            h = torch.zeros(self.tau.shape[0])
            t = F.softplus(self.tau + dtau)
            out = []
            for x in xs:
                z = self.backbone(torch.cat([gamma * self.x(x) + beta, h]))
                gate = torch.sigmoid(-self.f(z) * t)
                h = gate * torch.tanh(self.g(z)) + (1 - gate) * torch.tanh(self.k(z))
                out.append(h)
            return torch.stack(out)

    class LiquidDecisionNet(nn.Module):
        def __init__(self, emb_dim: int, sym_dim: int, n_prod: int, d: int = 64, condition: bool = True,
                     schema_dim: int | None = None):
            super().__init__()
            self.d, self.condition = d, condition
            self.schema = SchemaGraphEncoder(schema_dim or emb_dim, d)
            self.film = nn.Linear(d, 3 * d)  # gamma, beta, delta tau (pour chaque sens de lecture : partagés)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
            tok_in = emb_dim + len(LINK_TYPES) + 1 + d + 1
            self.fwd, self.bwd = CfCCell(tok_in, d), CfCCell(tok_in, d)
            self.q = nn.Linear(2 * d, d)
            self.kind = nn.Embedding(len(OPTION_KINDS), 16)
            self.prod = nn.Embedding(max(n_prod, 1) + 1, 32)
            self.opt = nn.Linear(d + 1 + 16 + 32 + emb_dim, d)
            self.sym = nn.Sequential(nn.Linear(sym_dim, d), nn.GELU())
            self.mix = nn.Sequential(nn.Linear(6 * d + 1, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 1))

        def encode_schema(self, s: Mapping[str, Any]) -> tuple["torch.Tensor", "torch.Tensor"]:
            return self.schema(torch.as_tensor(s["names"]), torch.as_tensor(s["flags"]), torch.as_tensor(s["edges"]),
                               graph=self.condition)

        def encode_question(self, q: Mapping[str, Any], nodes: "torch.Tensor", g: "torch.Tensor") -> "torch.Tensor":
            node = torch.as_tensor(q["node"])
            linked = torch.where((node >= 0)[:, None], nodes[node.clamp(min=0)], torch.zeros(len(node), self.d))
            x = torch.cat([torch.as_tensor(q["vec"]), torch.as_tensor(q["types"]), linked,
                           (node >= 0).float()[:, None]], -1)
            if self.condition:
                gamma, beta, dtau = (1 + self.film(g)).chunk(3)
                beta, dtau = beta - 1, dtau - 1
            else:
                gamma, beta, dtau = torch.ones(self.d), torch.zeros(self.d), torch.zeros(self.d)
            states = torch.cat([self.fwd(x, gamma, beta, dtau), self.bwd(x.flip(0), gamma, beta, dtau).flip(0)], -1)
            return self.q(states)

        def score(self, qs: "torch.Tensor", nodes: "torch.Tensor", o: Mapping[str, Any],
                  sym: "torch.Tensor") -> "torch.Tensor":
            node = torch.as_tensor(o["node"])
            hv = torch.where((node >= 0)[:, None], nodes[node.clamp(min=0)], torch.zeros(len(node), self.d))
            opt = torch.tanh(self.opt(torch.cat([hv, (node >= 0).float()[:, None], self.kind(torch.as_tensor(o["kind"])),
                                                 self.prod(torch.as_tensor(o["prod"])), torch.as_tensor(o["vec"])], -1)))
            qn, on = F.normalize(qs, dim=-1), F.normalize(opt, dim=-1)
            sim = on @ qn.T  # (N, L)
            ctx = torch.softmax(sim * 8, -1) @ qs
            final = qs.mean(0).expand_as(opt)
            s = self.sym(sym)
            x = torch.cat([opt, ctx, opt * ctx, final * opt, s, s * opt, sim.max(-1).values[:, None]], -1)
            return self.mix(x).squeeze(-1)


# -- paquet sauvegardé et modèle de décision ------------------------------------------------------------------------
class LiquidBundle:
    def __init__(self, net: Any, productions: dict[str, int], calibration: Any, meta: dict[str, Any]):
        self.net, self.productions, self.calibration, self.meta = net, productions, calibration, meta

    def save(self, path: Any) -> None:
        from pathlib import Path

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.net.state_dict(), "productions": self.productions,
                    "calibration": self.calibration.__dict__, "meta": self.meta}, path)

    @classmethod
    def load(cls, path: Any) -> "LiquidBundle":
        from .reader import Calibration

        blob = torch.load(path, map_location="cpu", weights_only=True)
        m = blob["meta"]
        net = LiquidDecisionNet(m["emb_dim"], m["sym_dim"], len(blob["productions"]), m["d"], m.get("condition", True),
                                m.get("schema_dim"))
        net.load_state_dict(blob["state"])
        net.eval()
        return cls(net, blob["productions"], Calibration(**blob["calibration"]), m)


class LiquidNetDecisionModel(DecisionModel):
    """Choix parmi les actions autorisées par le réseau liquide conditionné par le schéma de l'état."""

    name = "liquidnet"
    conditioned = True

    def __init__(self, bundle: LiquidBundle, context: Mapping[str, Any], seed: int | None = None,
                 greedy: bool = False):
        import random

        from .reader import StepFeatures

        self.bundle, self.context, self.greedy = bundle, dict(context), greedy
        self.features = StepFeatures(context)
        self.emb = static_embeddings()
        self._rng = random.Random(seed)
        self._schema_id: int | None = None
        self._nodes = self._qs = None
        self._index: dict[str, int] = {}

    @property
    def calibration(self) -> Any:
        return self.bundle.calibration

    def _prepare(self, state: State) -> None:
        schema = state.context.sources.get("schema")
        if schema is None:
            raise ValueError("le réseau liquide a besoin du schéma de l'état")
        if self._schema_id == id(schema):
            return
        s = _schema_cache(schema, self.context.get("column_profiles"), self.emb,
                          self.bundle.meta.get("schema_encoder", "static"))
        from .reader import question_text

        with torch.no_grad():
            nodes, g = self.bundle.net.encode_schema(s)
            q = question_inputs(question_text(self.context), question_links(self.context), s["index"], self.emb)
            self._qs = self.bundle.net.encode_question(q, nodes, g)
        self._nodes, self._index, self._schema_id = nodes, s["index"], id(schema)

    def probabilities(self, state: State, available_actions: Sequence[Action]) -> Any:
        import numpy as np

        actions = list(available_actions)
        if not actions:
            raise ValueError("aucune action disponible")
        if len(actions) == 1:
            return np.ones(1)
        self._prepare(state)
        o = option_inputs([option_key(state, a) for a in actions], self._index, self.bundle.productions, self.emb)
        with torch.no_grad():
            z = self.bundle.net.score(self._qs, self._nodes, o, torch.from_numpy(self.features(state, actions)))
        z = z.numpy().astype(np.float64) / self.calibration.temperature
        z = np.exp(z - z.max())
        return z / z.sum()

    def distribution(self, state: State, available_actions: Sequence[Action]) -> list[float]:
        return [float(x) for x in self.probabilities(state, available_actions)]

    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        import numpy as np

        actions = list(available_actions)
        if len(actions) == 1:
            return actions[0]
        p = self.probabilities(state, actions)
        if self.greedy:
            return actions[int(np.argmax(p))]
        return self._rng.choices(actions, weights=p.tolist(), k=1)[0]

    def abstentions(self, steps: Sequence[Any]) -> list[dict[str, Any]]:
        from .reader import ReaderDecisionModel

        return ReaderDecisionModel.abstentions(self, steps)  # même règle (ensemble conforme non singleton)


_SCHEMAS: dict[tuple[int, str], tuple[Any, dict[str, Any]]] = {}


def _schema_cache(schema: Any, profiles: Any, emb: StaticEmbeddings, kind: str = "static") -> dict[str, Any]:
    """Entrées du graphe d'un schéma, calculées une fois par objet schéma (conservé pour que l'id reste unique)."""
    key = (id(schema), kind)
    hit = _SCHEMAS.get(key)
    if hit is None or hit[0] is not schema:
        if len(_SCHEMAS) > 32:
            _SCHEMAS.pop(next(iter(_SCHEMAS)))
        hit = (schema, schema_inputs(schema, profiles, emb, node_encoder(kind)))
        _SCHEMAS[key] = hit
    return hit[1]


_BUNDLES: dict[str, tuple[float, LiquidBundle]] = {}


def factory(input_context: Mapping[str, Any] | None, greedy: bool = False, checkpoint: str | None = None):
    from pathlib import Path

    from ...config import settings

    if input_context is None:
        raise ValueError("le réseau liquide a besoin du contexte symbolique de la question")
    path = Path(checkpoint) if checkpoint and Path(checkpoint).is_absolute() else \
        settings.models_dir / (checkpoint or "liquidnet_spider.pt")
    if not path.is_file():
        raise ValueError(f"modèle liquidnet introuvable : {path}")
    stamp = path.stat().st_mtime
    hit = _BUNDLES.get(str(path))
    if hit is None or hit[0] != stamp:
        hit = (stamp, LiquidBundle.load(path))
        _BUNDLES[str(path)] = hit
    bundle = hit[1]
    return lambda seed: LiquidNetDecisionModel(bundle, input_context, seed=seed, greedy=greedy)
