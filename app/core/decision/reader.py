"""Lecteur gelé interchangeable (Liquid AI / CamemBERT) + tête de décision apprise.

La tête score les actions autorisées à partir de la question, des descriptions des options et de l'état
symbolique. L'oracle de dérivation fournit les ensembles d'actions correctes depuis les programmes attendus.
Aucun score heuristique ne sert d'entrée ou d'étiquette au lecteur.

Température et quantile sont ajustés sur des groupes distincts. Un ensemble vide ou multiple déclenche
une abstention. La couverture observée sur les états de l'oracle n'est pas une garantie de justesse SQL
sur une nouvelle trajectoire ou un nouveau domaine.

Entraînement : `python -m app.core.decision.reader_train --reader liquid|camembert`.
Poids locaux par défaut ; absence de checkpoint ou d'encodeur signalée sans repli heuristique.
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
from .facts import ENTITY_SEMANTICS, effective_label, question_facts
from .models import DecisionModel, _require
from .backbones import READERS, reader_spec

DEFAULT_MODEL = READERS["liquid"].model
DEFAULT_REVISION = READERS["liquid"].revision
REL_DIM = 16
SYM_DIM = D_DIM + S_DIM + D_DIM + REL_DIM + 16  # option ; étape courante ; action précédente ; faits ; résumé
ALPHA = 0.01  # cible par décision ; ne constitue pas une garantie de justesse SQL


def available(profile: str = "liquid") -> tuple[bool, str | None]:
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
        return False, "paquets torch/transformers absents (pip install -r requirements-ml.txt)"
    if not checkpoint_path(profile).is_file():
        return False, f"modèle non entraîné (python -m app.core.decision.reader_train --reader {profile})"
    return True, None


def checkpoint_path(profile: str = "liquid") -> Path:
    from ...config import settings

    if profile not in READERS:
        raise ValueError(f"profil de lecteur inconnu : {profile}")
    return settings.models_dir / f"{profile}_reader.pt"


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


def load_encoder(name: str, revision: str | None = None, allow_download: bool = False,
                 device: str = "cpu", backend: str | None = None) -> tuple[Any, Any]:
    spec = reader_spec(name, revision, backend)
    if spec.backend == "lfm2":
        return load_lfm2(spec.model, spec.revision, allow_download, device)
    from transformers import AutoModel, AutoTokenizer

    kw = {"revision": spec.revision, "trust_remote_code": False, "local_files_only": not allow_download}
    return (AutoTokenizer.from_pretrained(spec.model, **kw),
            AutoModel.from_pretrained(spec.model, **kw).to(device).eval())


class FrozenReader:
    """Encodeur gelé avec cache par texte : états des jetons (questions) et moyenne masquée (options)."""

    def __init__(self, name: str = DEFAULT_MODEL, revision: str | None = None,
                 allow_download: bool = False, device: str = "cpu", max_length: int = 64,
                 backend: str | None = None):
        import torch

        self._torch = torch
        if max_length < 2:
            raise ValueError("max_length doit être >= 2")
        spec = reader_spec(name, revision, backend)
        self.tokenizer, self.model = load_encoder(spec.model, spec.revision, allow_download, device, spec.backend)
        self.model.requires_grad_(False)
        self.name = spec.model
        self.revision = getattr(self.model.config, "_commit_hash", None) or spec.revision
        if self.revision is None and not Path(spec.model).is_dir():
            # Certaines versions de Transformers n'exposent plus _commit_hash dans la configuration.
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(spec.model, "config.json")
            if isinstance(cached, str) and Path(cached).parent.parent.name == "snapshots":
                self.revision = Path(cached).parent.name
        self.backend, self.device, self.max_length = spec.backend, device, max_length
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


LiquidReader = FrozenReader  # compatibilité avec les clients du premier lecteur

_READERS: dict[tuple[Any, ...], FrozenReader] = {}
_READERS_LOCK = threading.Lock()


def shared_reader(name: str = DEFAULT_MODEL, revision: str | None = None,
                  backend: str | None = None, max_length: int = 64) -> FrozenReader:
    """Un lecteur par configuration ; entraînement et inférence partagent la même troncature."""
    spec = reader_spec(name, revision, backend)
    key = (spec.model, spec.revision, spec.backend, max_length)
    with _READERS_LOCK:
        if key not in _READERS:
            _READERS[key] = FrozenReader(spec.model, spec.revision, backend=spec.backend, max_length=max_length)
        return _READERS[key]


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
    if not 0 < alpha < 1:
        raise ValueError("alpha doit être dans ]0, 1[")
    s = np.sort(1.0 - np.asarray(true_probs, dtype=np.float64))
    n = len(s)
    if n == 0:
        return 1.0
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:  # trop peu de données : conserver toutes les options, pas le maximum empirique
        return 1.0
    return float(s[k - 1])


def fit_temperature(logits: Sequence[np.ndarray], ys: Sequence[int | Sequence[int]]) -> float:
    """Température minimisant la log-vraisemblance négative (recherche sur grille, robuste et sans gradient)."""
    best, best_t = float("inf"), 1.0
    for t in np.exp(np.linspace(math.log(0.2), math.log(5.0), 61)):
        nll = 0.0
        for z, y in zip(logits, ys):
            z = z / t
            z = z - z.max()
            good = [y] if isinstance(y, (int, np.integer)) else list(y)
            good_z = z[good]
            peak = good_z.max()
            nll -= peak + math.log(np.exp(good_z - peak).sum()) - math.log(np.exp(z).sum())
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
    reader_backend: str | None = None
    reader_max_length: int = 64

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.head.state_dict(), "hidden": self.head.proj.in_features,
                    "d": self.head.proj.out_features, "calibration": self.calibration.__dict__,
                    "reader": self.reader_name, "revision": self.reader_revision,
                    "train_questions": torch.from_numpy(self.train_questions), "meta": self.meta,
                    "reader_backend": self.reader_backend, "reader_max_length": self.reader_max_length}, path)

    @classmethod
    def load(cls, path: Path) -> "ReaderBundle":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        head = ReaderHead(blob["hidden"], blob["d"])
        head.load_state_dict(blob["state"])
        head.eval()
        return cls(head, Calibration(**blob["calibration"]), blob["reader"], blob["revision"],
                   blob["train_questions"].numpy(), blob["meta"], blob.get("reader_backend"),
                   blob.get("reader_max_length", 64))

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
    return bundle, shared_reader(bundle.reader_name, bundle.reader_revision,
                                 bundle.reader_backend, bundle.reader_max_length)


# -- modèle de décision -----------------------------------------------------------------------------------------
class StepFeatures:
    """Caractéristiques symboliques d'une décision, sans nom de table ni de colonne : celles de `Featurizer`
    (option, étape, action précédente), des faits relationnels dépendant de l'état (jointures encore nécessaires,
    rôle d'association nommé...) et le résumé symbolique de la question. Ce sont des faits (`facts.py`), pas des
    préférences : leur poids dans le choix est appris."""

    def __init__(self, context: Mapping[str, Any]):
        self.context = dict(context)
        self.feat = Featurizer(self.context)
        self.summary = symbolic_summary(self.context)
        self._facts: dict[str, Any] | None = None

    def facts(self, state: State) -> dict[str, Any]:
        if self._facts is None:  # `needed_joins` lit le schéma de l'état ; le reste ne dépend que de la question
            self._facts = question_facts(self.context, state)
        return self._facts

    def relational(self, state: State, a: Action, f: dict[str, Any]) -> np.ndarray:
        v = np.zeros(REL_DIM, dtype=np.float32)
        if a.kind == "production":
            g = state.grammar.grammar
            prod = g.production(a.production_id or "")
            label = effective_label(state, prod)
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


class ReaderDecisionModel(DecisionModel):
    """Choix appris parmi les actions autorisées, indépendant de l'architecture du lecteur."""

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


LiquidReaderDecisionModel = ReaderDecisionModel  # ancien nom public


def factory(input_context: Mapping[str, Any] | None, greedy: bool = False, profile: str = "liquid",
            checkpoint: str | None = None):
    """`checkpoint` : fichier de tête (nom dans `data/models/` ou chemin) ; celui du profil par défaut."""
    from ...config import settings

    if input_context is None:
        raise ValueError("le modèle lecteur a besoin du contexte symbolique de la question")
    path = checkpoint_path(profile)
    if checkpoint:
        path = Path(checkpoint) if Path(checkpoint).is_absolute() else settings.models_dir / checkpoint
        if not path.is_file():
            raise ValueError(f"checkpoint de lecteur introuvable : {path}")
    else:
        ok, why = available(profile)
        if not ok:
            raise ValueError(f"modèle lecteur {profile} indisponible : {why}")
    try:
        bundle, reader = load_bundle(path)
    except (OSError, ImportError, RuntimeError) as exc:
        raise ValueError(f"modèle lecteur {profile} indisponible : {exc}") from exc

    def build(seed: int) -> ReaderDecisionModel:
        model = ReaderDecisionModel(bundle, reader, input_context, seed=seed, greedy=greedy)
        model.name = profile
        return model

    return build
