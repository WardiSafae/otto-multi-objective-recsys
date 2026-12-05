"""Score final : mélange linéaire, explicite et spécifique à chaque objectif.

Idée centrale : les trois objectifs n'ont pas la même sémantique, donc pas le même graphe.
  clics   -> prochain clic : on revient souvent sur un item déjà vu (historique fort) ou on
             explore un item voisin dans le graphe de navigation ("browse").
  paniers -> intention d'achat : graphe "cart" (items qui finissent au panier après avoir été vus
             avec les mêmes produits), plus un peu de navigation et d'historique.
  commandes -> graphe "buy" (co-achats) et "cart", plus l'historique (on commande ce qu'on a mis au panier).
Les poids ci-dessous sont des choix de conception, volontairement NON optimisés.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import TOP_N

WEIGHTS = {
    "clicks": {"hist": 1.0, "browse": 0.5},
    "carts": {"hist": 0.5, "browse": 0.5, "cart": 1.0},
    "orders": {"hist": 0.5, "cart": 0.5, "buy": 1.0},
}

# Variantes pour l'ablation (chacune répond à une question de conception).
VARIANTS = {
    # Que vaut l'historique seul ? (en ne gardant que les items déjà vus)
    "history_only": ({t: {"hist": 1.0} for t in WEIGHTS}, True),
    # Que valent les graphes sans l'historique ?
    "graphs_only": ({t: {k: v for k, v in w.items() if k != "hist"} for t, w in WEIGHTS.items()}, False),
    # Un seul graphe (navigation) pour les trois objectifs, au lieu d'un graphe par objectif ?
    "single_graph": ({t: {"hist": w["hist"], "browse": 1.0} for t, w in WEIGHTS.items()}, False),
    # Modèle final : un graphe par objectif + historique
    "final": (WEIGHTS, False),
}


def load_weights(path: str | Path) -> dict[str, dict[str, float]]:
    """Charge des poids par objectif (fichier produit par `otto.cli tune`, ou dict simple)."""
    d = json.load(open(path, encoding="utf-8"))
    d = d.get("weights", d)
    return {t: {k: float(v) for k, v in d[t].items() if float(v) != 0.0} for t in WEIGHTS}


def score(c: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    s = np.zeros(len(c), dtype=np.float32)
    for col, w in weights.items():
        s += w * c[col].to_numpy()
    return s


def top_n_per_session(c: pd.DataFrame, scores: np.ndarray, n: int = TOP_N) -> pd.DataFrame:
    """Garde les n meilleurs aid de chaque session -> DataFrame(session, aid, rank)."""
    d = pd.DataFrame({"session": c["session"].to_numpy(), "aid": c["aid"].to_numpy(), "score": scores})
    d = d.sort_values(["session", "score"], ascending=[True, False], kind="stable")
    d["rank"] = d.groupby("session").cumcount()
    return d[d["rank"] < n][["session", "aid", "rank"]].reset_index(drop=True)


def pad_with_popular(pred: pd.DataFrame, sessions: np.ndarray, popular: np.ndarray,
                     n: int = TOP_N) -> pd.DataFrame:
    """Complète à n prédictions par session avec les items populaires (sans doublon)."""
    cnt = pred.groupby("session").size().reindex(sessions, fill_value=0)
    need = cnt[cnt < n].index.to_numpy()
    if len(need) == 0:
        return pred
    fill = pd.DataFrame({"session": np.repeat(need, len(popular)), "aid": np.tile(popular, len(need))})
    fill = fill.merge(pred[["session", "aid"]], on=["session", "aid"], how="left", indicator=True)
    fill = fill[fill["_merge"] == "left_only"].drop(columns="_merge")
    fill["rank"] = fill.groupby("session").cumcount().to_numpy() + cnt.loc[fill["session"]].to_numpy()
    fill = fill[fill["rank"] < n]
    out = pd.concat([pred, fill.astype(pred.dtypes.to_dict())], ignore_index=True)
    return out.sort_values(["session", "rank"], kind="stable").reset_index(drop=True)
