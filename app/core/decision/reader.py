"""Modèle de décision « lecteur Liquid » : encodeur LFM2.5 gelé + petite tête de choix calibrée (style Laya / Jev).

    lecteur gelé   : LiquidAI/LFM2.5-Encoder-230M (bidirectionnel, 229 M paramètres, jamais réentraîné)
    entrées        : états cachés des jetons de la question ; un texte par option autorisée (« Cmp → GT (plus de) ») ;
                     caractéristiques symboliques de l'étape et de l'option (`features.Featurizer`)
    tête           : projection partagée 1024 -> d, similarité option/jetons (max et moyenne), MLP -> un score par
                     option ; softmax **sur les seules actions autorisées par le moteur** (une passe par décision)
    calibration    : température ajustée sur un jeu de calibration distinct de l'entraînement
    conformal      : seuil q̂ (alpha = 0.01 par décision) ; ensemble de prédiction = options de probabilité >= 1 - q̂ ;
                     plus d'une option dans l'ensemble -> **abstention** (le pipeline passe en « partiel » et demande)
    hors domaine   : similarité de la question aux questions d'entraînement ; sous le seuil -> « non lié » (signalé)

Les étiquettes d'entraînement sont des trajectoires de l'heuristique **vérifiées par le résultat** (le SQL exécuté
redonne les lignes attendues du corpus) : c'est de l'imitation filtrée, pas une supervision humaine décision par décision.
Le modèle s'entraîne avec `python -m app.core.decision.reader_train` ; le fichier produit est
`<GP_DATA_DIR>/models/liquid_reader.pt` (hors git). Sans ce fichier ou sans `transformers`, le modèle est indisponible
et le dit (aucun repli silencieux).
"""
from __future__ import annotations

import importlib.util
import math
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..transition import Action, State
from .features import D_DIM, S_DIM, Featurizer, symbolic_summary
from .heuristic import ENTITY_SEMANTICS, HeuristicDecisionModel, _effective_label
from .models import DecisionModel, _require

DEFAULT_MODEL = "LiquidAI/LFM2.5-Encoder-230M"
DEFAULT_REVISION = "0b649ad0c684378b03d4d8304f7577a662ab89bc"  # révision dont le code distant a été relu
REL_DIM = 16
SYM_DIM = D_DIM + S_DIM + D_DIM + REL_DIM + 16  # option ; étape courante ; action précédente ; faits ; résumé
ALPHA = 0.01  # par décision ; une question compte ~8 décisions : ~8 % au plus par question (borne de l'union)


def available() -> tuple[bool, str | None]:
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
        return False, "paquets torch/transformers absents (pip install -r requirements-ml.txt)"
    if not checkpoint_path().is_file():
        return False, "modèle non entraîné (python -m app.core.decision.reader_train)"
    return True, None


def checkpoint_path() -> Path:
    from ...config import settings

    return settings.models_dir / "liquid_reader.pt"


# -- lecteur gelé ----------------------------------------------------------------------------------------------
def load_lfm2(name: str = DEFAULT_MODEL, revision: str | None = DEFAULT_REVISION, allow_download: bool = False,
              device: str = "cpu") -> tuple[Any, Any]:
    """(tokenizer, corps bidirectionnel). Le dépôt publie un modèle MLM dont les poids sont préfixés `lfm2.` :
    `AutoModel` les ignorerait (poids aléatoires) ; on charge donc le MLM et on garde son corps `.lfm2`."""
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    kw = {"revision": revision, "trust_remote_code": True, "local_files_only": not allow_download}
    tok = AutoTokenizer.from_pretrained(name, **kw)
    mlm = AutoModelForMaskedLM.from_pretrained(name, **kw)
    body = getattr(mlm, "lfm2", None) or getattr(mlm, "base_model", mlm)
    return tok, body.to(device).eval()


class LiquidReader:
    """Encodeur gelé avec cache par texte : états des jetons (questions) et moyenne masquée (options)."""

    def __init__(self, name: str = DEFAULT_MODEL, revision: str | None = DEFAULT_REVISION,
                 allow_download: bool = False, device: str = "cpu", max_length: int = 64):
        import torch

        self._torch = torch
        self.tokenizer, self.model = load_lfm2(name, revision, allow_download, device)
        self.name, self.revision, self.device, self.max_length = name, revision, device, max_length
        self.dim = int(self.model.config.hidden_size)
        self._pooled: dict[str, np.ndarray] = {}
        self._tokens: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def _run(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        torch = self._torch
        with torch.no_grad():
            b = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                               max_length=self.max_length).to(self.device)
            h = self.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
        return h.float().cpu().numpy(), b["attention_mask"].cpu().numpy().astype(bool)

    def pooled(self, texts: Sequence[str], batch: int = 32) -> np.ndarray:
        with self._lock:
            todo = list(dict.fromkeys(t for t in texts if t not in self._pooled))
            for i in range(0, len(todo), batch):
                chunk = todo[i:i + batch]
                h, m = self._run(chunk)
                for j, t in enumerate(chunk):
                    self._pooled[t] = h[j][m[j]].mean(0).astype(np.float32)
            return np.stack([self._pooled[t] for t in texts])

    def tokens(self, text: str) -> np.ndarray:
        with self._lock:
            if text not in self._tokens:
                h, m = self._run([text])
                self._tokens[text] = h[0][m[0]].astype(np.float32)
                self._pooled.setdefault(text, self._tokens[text].mean(0))
            return self._tokens[text]


_READERS: dict[tuple[str, str | None], LiquidReader] = {}
_READERS_LOCK = threading.Lock()


def shared_reader(name: str = DEFAULT_MODEL, revision: str | None = DEFAULT_REVISION) -> LiquidReader:
    """Un seul lecteur chargé par processus (≈ 1 Go en mémoire)."""
    with _READERS_LOCK:
        if (name, revision) not in _READERS:
            _READERS[(name, revision)] = LiquidReader(name, revision)
        return _READERS[(name, revision)]


# -- textes lus par l'encodeur ------------------------------------------------------------------------------------
def question_text(context: Mapping[str, Any]) -> str:
    """Texte corrigé (« comand » -> « commandes ») : c'est celui que les extracteurs ont lu."""
    return str(context.get("working") or context.get("question") or "")


def option_text(state: State, action: Action) -> str:
    """Description d'une option, sans identifiant interne : « règle → libellé (fragment de la question) »."""
    node = state.nodes[action.node_id]
    rule = node.symbol.removeprefix("input.").removeprefix("relational.")
    if action.kind == "production":
        prod = state.grammar.grammar.production(action.production_id or "")
        return f"{rule} → {prod.label or action.label}"[:200]
    c = action.candidate
    if c is None:
        return f"{rule} → {action.label}"
    raw = c.metadata.get("raw_text")
    desc = c.description or c.name
    return f"{rule} → {desc}" + (f" « {raw} »" if raw and raw not in desc else "")


# -- tête de décision ---------------------------------------------------------------------------------------------
try:
    import torch
    from torch import nn
    from torch.nn import functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - dépend de l'environnement
    HAS_TORCH = False


if HAS_TORCH:

    class ReaderHead(nn.Module):
        """Score d'une option : lecture conjointe (question, option) + caractéristiques symboliques."""

        def __init__(self, hidden: int, d: int = 96, sym_dim: int = SYM_DIM, dropout: float = 0.1):
            super().__init__()
            self.register_buffer("mu", torch.zeros(hidden))  # centrage : les plongements bruts sont anisotropes
            self.proj = nn.Linear(hidden, d)
            self.sym = nn.Sequential(nn.Linear(sym_dim, d), nn.GELU())
            self.mix = nn.Sequential(nn.Linear(4 * d + 3, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

        def forward(self, qtok: "torch.Tensor", qmask: "torch.Tensor", opt: "torch.Tensor", sym: "torch.Tensor",
                    omask: "torch.Tensor") -> "torch.Tensor":
            q = F.normalize(self.proj(qtok - self.mu), dim=-1)  # (B, L, d)
            o = F.normalize(self.proj(opt - self.mu), dim=-1)  # (B, N, d)
            m = qmask.unsqueeze(-1).float()
            qp = F.normalize((q * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)  # (B, d)
            sim = torch.einsum("bnd,bld->bnl", o, q)
            smax = sim.masked_fill(~qmask[:, None, :], -2.0).max(-1).values
            smean = (sim * qmask[:, None, :].float()).sum(-1) / qmask.float().sum(-1, keepdim=True).clamp(min=1)
            qq = qp[:, None, :].expand_as(o)
            s = self.sym(sym)
            x = torch.cat([o, qq * o, s, s * o, smax[..., None], smean[..., None], (qq * o).sum(-1, keepdim=True)], -1)
            return self.mix(x).squeeze(-1).masked_fill(~omask, float("-inf"))


@dataclass
class Calibration:
    temperature: float = 1.0
    qhat: float = 1.0  # seuil conforme sur 1 - p(vraie option) ; 1.0 = non calibré (ensemble = tout)
    alpha: float = ALPHA
    n: int = 0
    ood_threshold: float = -1.0  # similarité minimale à une question d'entraînement
    metrics: dict[str, Any] = field(default_factory=dict)

    def prediction_set(self, probs: Sequence[float]) -> list[int]:
        """Options gardées par l'ensemble conforme {a : 1 - p(a) <= q̂}, par probabilité décroissante. Un ensemble
        vide (aucune option assez sûre) ou de plusieurs options est une abstention."""
        p = np.asarray(probs, dtype=np.float64)
        return [int(i) for i in np.argsort(-p) if p[i] >= 1.0 - self.qhat]


def conformal_qhat(true_probs: Sequence[float], alpha: float = ALPHA) -> float:
    """Quantile conforme (split conformal) des scores de non-conformité 1 - p(vraie option)."""
    s = np.sort(1.0 - np.asarray(true_probs, dtype=np.float64))
    n = len(s)
    if n == 0:
        return 1.0
    k = min(n, math.ceil((n + 1) * (1 - alpha)))
    return float(s[k - 1])


def fit_temperature(logits: Sequence[np.ndarray], ys: Sequence[int]) -> float:
    """Température minimisant la log-vraisemblance négative (recherche sur grille, robuste et sans gradient)."""
    best, best_t = float("inf"), 1.0
    for t in np.exp(np.linspace(math.log(0.2), math.log(5.0), 61)):
        nll = 0.0
        for z, y in zip(logits, ys):
            z = z / t
            z = z - z.max()
            nll -= z[y] - math.log(np.exp(z).sum())
        if nll < best:
            best, best_t = nll, float(t)
    return best_t


@dataclass
class ReaderBundle:
    head: Any
    calibration: Calibration
    reader_name: str
    reader_revision: str | None
    train_questions: np.ndarray  # (n, H) plongements centrés-normalisés (détection hors domaine)
    meta: dict[str, Any]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.head.state_dict(), "hidden": self.head.proj.in_features,
                    "d": self.head.proj.out_features, "calibration": self.calibration.__dict__,
                    "reader": self.reader_name, "revision": self.reader_revision,
                    "train_questions": torch.from_numpy(self.train_questions), "meta": self.meta}, path)

    @classmethod
    def load(cls, path: Path) -> "ReaderBundle":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        head = ReaderHead(blob["hidden"], blob["d"])
        head.load_state_dict(blob["state"])
        head.eval()
        return cls(head, Calibration(**blob["calibration"]), blob["reader"], blob["revision"],
                   blob["train_questions"].numpy(), blob["meta"])

    def question_similarity(self, pooled: np.ndarray) -> float:
        mu = self.head.mu.numpy()
        v = pooled - mu
        v = v / max(float(np.linalg.norm(v)), 1e-9)
        return float((self.train_questions @ v).max()) if len(self.train_questions) else 1.0


_BUNDLE: dict[str, Any] = {}
_BUNDLE_LOCK = threading.Lock()


def load_bundle(path: Path | None = None) -> tuple[ReaderBundle, LiquidReader]:
    path = path or checkpoint_path()
    with _BUNDLE_LOCK:
        key = str(path)
        stamp = path.stat().st_mtime if path.is_file() else None
        cached = _BUNDLE.get(key)
        if cached is None or cached[0] != stamp:
            if stamp is None:
                raise ValueError(available()[1] or "modèle lecteur Liquid introuvable")
            bundle = ReaderBundle.load(path)
            _BUNDLE[key] = (stamp, bundle)
        bundle = _BUNDLE[key][1]
    return bundle, shared_reader(bundle.reader_name, bundle.reader_revision)


# -- modèle de décision -----------------------------------------------------------------------------------------
class StepFeatures:
    """Caractéristiques symboliques d'une décision, sans nom de table ni de colonne : celles de `Featurizer`
    (option, étape, action précédente), des faits relationnels dépendant de l'état (jointures encore nécessaires,
    rôle d'association nommé...) et le résumé symbolique de la question. Les faits sont ceux que lit l'heuristique ;
    ici leurs poids sont appris au lieu d'être fixés à la main."""

    def __init__(self, context: Mapping[str, Any]):
        self.context = dict(context)
        self.feat = Featurizer(self.context)
        self.summary = symbolic_summary(self.context)
        self._facts: dict[str, Any] | None = None

    def facts(self, state: State) -> dict[str, Any]:
        if self._facts is None:  # `needed_joins` lit le schéma de l'état ; le reste ne dépend que de la question
            self._facts = HeuristicDecisionModel(self.context)._facts(state)
        return self._facts

    def relational(self, state: State, a: Action, f: dict[str, Any]) -> np.ndarray:
        v = np.zeros(REL_DIM, dtype=np.float32)
        if a.kind == "production":
            g = state.grammar.grammar
            prod = g.production(a.production_id or "")
            label = _effective_label(state, prod)
            low = label.lower()
            if low == "join":
                done = sum(1 for h in state.history if h.kind == "production"
                           and (g.production(h.production_id or "").label or "") == "Join")
                v[0 if done < f["needed_joins"] else 1] = 1.0
            v[7] = 1.0 if label.upper() in f["ops"] or label.upper() in f["aggs"] else 0.0
            v[9] = 1.0 if low == "or" and f["disjunction"] and f["n_filters"] >= 2 else 0.0
            v[10] = 1.0 if low == "and" and f["n_filters"] >= 2 else 0.0
            v[11] = 1.0 if low == "project" and f["n_projected"] - len(f["aggs"]) > 0 else 0.0
            v[12] = 1.0 if low == "distinct" and f["distinct"] else 0.0
            v[13] = 1.0 if low == "group" and f["grouping"] else 0.0
            v[14] = 1.0 if low == "countall" and f["aggs"] == {"COUNT"} else 0.0
            v[15] = 1.0 if low == "and" and f["disjunction"] else 0.0
            return v
        c = a.candidate
        if c is None:
            return v
        md = c.metadata
        if c.kind == "join_condition" and f["relationships"]:
            v[2 if md.get("relationship") in f["relationships"] else 3] = 1.0
        v[4] = 1.0 if md.get("implied") else 0.0
        if c.kind == "attribute":
            v[5] = 1.0 if md.get("table") in f["tables"] else 0.0
            v[6] = 1.0 if any(md.get("semantic_type") in ENTITY_SEMANTICS.get(l, ()) for l in f["entity_labels"]) else 0.0
        if c.kind == "table":
            v[8] = 1.0 if c.name in f["tables"] else 0.0
        return v

    def __call__(self, state: State, actions: Sequence[Action]) -> np.ndarray:
        x, A = self.feat.current(state, actions)
        f = self.facts(state)
        R = np.stack([self.relational(state, a, f) for a in actions])
        n = len(actions)
        return np.concatenate([A, np.repeat(x[None], n, 0), R, np.repeat(self.summary[None], n, 0)],
                              axis=1).astype(np.float32)


class LiquidReaderDecisionModel(DecisionModel):
    """Choix typé parmi les actions autorisées, lu par l'encodeur Liquid ; probabilités calibrées, ensemble conforme."""

    name = "liquid"
    conditioned = True

    def __init__(self, bundle: ReaderBundle, reader: LiquidReader, context: Mapping[str, Any],
                 seed: int | None = None, greedy: bool = False):
        self.bundle, self.reader = bundle, reader
        self.features = StepFeatures(context)
        self.greedy = greedy
        self._rng = random.Random(seed)
        text = question_text(context)
        self.qtok = reader.tokens(text)
        self.similarity = bundle.question_similarity(reader.pooled([text])[0])
        self.unbound = self.similarity < bundle.calibration.ood_threshold

    @property
    def calibration(self) -> Calibration:
        return self.bundle.calibration

    @torch.no_grad() if HAS_TORCH else (lambda f: f)
    def probabilities(self, state: State, available_actions: Sequence[Action]) -> np.ndarray:
        actions = _require(available_actions)
        if len(actions) == 1:
            return np.ones(1)
        opt = self.reader.pooled([option_text(state, a) for a in actions])
        sym = self.features(state, actions)
        qtok = self.qtok
        if self.bundle.meta.get("ablate_reader"):  # modèle d'ablation (mesure) : l'encodeur n'est pas lu
            qtok, opt = np.zeros_like(qtok), np.zeros_like(opt)
        logits = self.bundle.head(torch.from_numpy(qtok)[None], torch.ones(1, len(qtok), dtype=torch.bool),
                                  torch.from_numpy(opt)[None], torch.from_numpy(sym)[None],
                                  torch.ones(1, len(actions), dtype=torch.bool))[0].numpy().astype(np.float64)
        z = logits / self.calibration.temperature
        z = np.exp(z - z.max())
        return z / z.sum()

    def distribution(self, state: State, available_actions: Sequence[Action]) -> list[float] | None:
        return [float(x) for x in self.probabilities(state, available_actions)]

    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        actions = _require(available_actions)
        if len(actions) == 1:
            return actions[0]
        p = self.probabilities(state, actions)
        if self.greedy:
            return actions[int(np.argmax(p))]
        return self._rng.choices(actions, weights=p.tolist(), k=1)[0]

    def abstentions(self, steps: Sequence[Any]) -> list[dict[str, Any]]:
        """Décisions de la trajectoire retenue dont l'ensemble conforme contient plusieurs options."""
        out = []
        for s in steps:
            probs = getattr(s, "probabilities", None)
            if not probs or len(s.available) < 2:
                continue
            keep = self.calibration.prediction_set(probs)
            if len(keep) != 1:
                empty = not keep
                keep = keep or [int(i) for i in np.argsort(-np.asarray(probs))[:2]]
                out.append({"kind": "abstain", "step": s.step, "rule": s.rule, "empty_set": empty,
                            "options": [{"label": s.available[i].label or s.available[i].id,
                                         "probability": round(float(probs[i]), 3)} for i in keep]})
        return out


def factory(input_context: Mapping[str, Any] | None, greedy: bool = False):
    if input_context is None:
        raise ValueError("le modèle lecteur Liquid a besoin du contexte symbolique de la question")
    ok, why = available()
    if not ok:
        raise ValueError(f"modèle lecteur Liquid indisponible : {why}")
    bundle, reader = load_bundle()
    return lambda seed: LiquidReaderDecisionModel(bundle, reader, input_context, seed=seed, greedy=greedy)
