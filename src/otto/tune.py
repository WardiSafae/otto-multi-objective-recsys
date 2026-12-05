"""Réglage des poids du mélange linéaire, sans réentraîner de modèle.

Pourquoi : l'ablation a montré que les poids de `scoring.WEIGHTS` (choix de conception) sont perfectibles,
par exemple l'historique est sous-pondéré pour les commandes. Comme le score est un mélange linéaire de
4 features normalisées, une recherche par coordonnées est suffisante, rapide (quelques secondes par
évaluation) et lisible.

Protocole honnête : les poids sont réglés sur la moitié A des sessions de validation (rang pair dans l'ordre
des identifiants) et évalués sur la moitié B (rang impair), jamais utilisée pour le réglage ; l'écart avec les poids par
défaut est accompagné d'un intervalle de confiance bootstrap apparié.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import TOP_N, TYPES, Config
from .metrics import bootstrap_from_arrays
from .scoring import WEIGHTS

def feature_columns(cands: pd.DataFrame) -> list[str]:
    """Colonnes de scores utilisables comme features : hist + une colonne par source."""
    return [c for c in cands.columns if c not in ("session", "aid", "in_hist")]


GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


class FastEval:
    """Évalue vite un vecteur de poids sur une table de candidats triée par session.

    Ignore la complétion par les populaires (très peu de hits) : le résultat est donc une très légère
    sous-estimation du Recall@20 final, identique pour tous les jeux de poids comparés.
    """

    def __init__(self, cands: pd.DataFrame, gt: pd.DataFrame, features: list[str] | None = None):
        c = cands.reset_index(drop=True)
        self.features = list(features) if features else feature_columns(c)
        self.X = c[self.features].to_numpy(np.float32)
        self.sess_row = c["session"].to_numpy()
        self.sessions, self.starts = np.unique(self.sess_row, return_index=True)
        sizes = np.diff(np.append(self.starts, len(c)))
        self.rank_base = np.repeat(self.starts, sizes)
        gt = gt[gt["session"].isin(self.sessions)].drop_duplicates(["session", "aid"])
        lab = c[["session", "aid"]].merge(gt.assign(y=1), on=["session", "aid"], how="left")["y"]
        self.label = lab.fillna(0).to_numpy(np.int8)
        cap = gt.groupby("session").size().clip(upper=TOP_N)
        self.cap = cap.reindex(self.sessions, fill_value=0).to_numpy(np.float64)

    def hits_per_session(self, w) -> np.ndarray:
        s = self.X @ np.asarray(w, dtype=np.float32)
        order = np.lexsort((-s, self.sess_row))          # session, puis score décroissant
        rank = np.arange(len(s)) - self.rank_base         # les blocs de sessions gardent leurs positions
        lab = np.where(rank < TOP_N, self.label[order], 0)
        return np.add.reduceat(lab, self.starts, dtype=np.int64).astype(np.float64)

    def recall(self, w) -> float:
        return float(self.hits_per_session(w).sum() / max(self.cap.sum(), 1.0))


def coordinate_ascent(ev: FastEval, init: dict[str, float], passes: int = 3,
                      grid: tuple[float, ...] = GRID) -> tuple[dict[str, float], float]:
    features = ev.features
    w = np.array([init.get(f, 0.0) for f in features], dtype=np.float64)
    best = ev.recall(w)
    for _ in range(passes):
        improved = False
        for j in range(len(features)):
            for v in grid:
                if v == w[j]:
                    continue
                w2 = w.copy()
                w2[j] = v
                if not w2.any():
                    continue
                r = ev.recall(w2)
                if r > best + 1e-9:
                    best, w, improved = r, w2, True
        if not improved:
            break
    w = w / w.max()
    return {f: round(float(x), 4) for f, x in zip(features, w)}, best


def split_halves(cands: pd.DataFrame) -> np.ndarray:
    """Masque booléen de la moitié A (rang de session pair).

    On découpe sur le RANG de la session et non sur la parité de son identifiant : avec
    `--train-every 4`, tous les identifiants conservés sont multiples de 4 (donc pairs) et la moitié
    de contrôle serait vide.
    """
    _, rank = np.unique(cands["session"].to_numpy(), return_inverse=True)
    return (rank % 2) == 0


def run_tune(cache_dir: str | Path, out_path: str | Path, cfg: Config) -> dict:
    cache = Path(cache_dir)
    cands = pd.read_parquet(cache / "cands.parquet")
    gt = {t: pd.read_parquet(cache / f"gt_{t}.parquet") for t in TYPES}
    features = feature_columns(cands)
    print(f"Features : {features}")
    even = split_halves(cands)
    A, B = cands[even], cands[~even]
    if len(A) == 0 or len(B) == 0:
        raise SystemExit("Il faut au moins deux sessions pour séparer réglage et contrôle.")
    print(f"Réglage sur {A['session'].nunique():,} sessions, contrôle sur {B['session'].nunique():,}.")

    tuned, report = {}, {}
    arrays = {"default": {}, "tuned": {}}
    for t in TYPES:
        w, rA = coordinate_ascent(FastEval(A, gt[t], features), WEIGHTS[t])
        evB = FastEval(B, gt[t], features)
        w_def = [WEIGHTS[t].get(f, 0.0) for f in features]
        h_def, h_tun = evB.hits_per_session(w_def), evB.hits_per_session([w[f] for f in features])
        arrays["default"][t] = (h_def, evB.cap)
        arrays["tuned"][t] = (h_tun, evB.cap)
        tuned[t] = {f: v for f, v in w.items() if v != 0.0}
        report[t] = {"weights": tuned[t], "recall_A_tuned": rA,
                     "recall_B_default": float(h_def.sum() / max(evB.cap.sum(), 1)),
                     "recall_B_tuned": float(h_tun.sum() / max(evB.cap.sum(), 1))}
        print(f"  {t:<7} poids={tuned[t]}  B: défaut {report[t]['recall_B_default']:.4f} -> "
              f"réglé {report[t]['recall_B_tuned']:.4f}")
    boot = bootstrap_from_arrays(arrays, ref="default")
    out = {"weights": tuned, "holdout": report, "bootstrap_holdout": boot,
           "note": "poids réglés sur les sessions de rang pair, contrôlés sur celles de rang impair"}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    b = boot["tuned"]
    print(f"Score pondéré (contrôle) : écart réglé - défaut = {b['diff_vs_ref_mean']:+.4f} "
          f"IC95 % [{b['diff_vs_ref_ci95'][0]:+.4f}, {b['diff_vs_ref_ci95'][1]:+.4f}]")
    print(f"Poids écrits dans {out_path}")
    return out
