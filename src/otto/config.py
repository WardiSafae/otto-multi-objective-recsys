"""Constantes et hyper-paramètres centralisés."""
from __future__ import annotations

from dataclasses import dataclass

TYPES = ("clicks", "carts", "orders")
TYPE2ID = {"clicks": 0, "carts": 1, "orders": 2}
ID2TYPE = {v: k for k, v in TYPE2ID.items()}

# Pondération de la métrique officielle (Recall@20 pondéré par type d'événement).
METRIC_WEIGHTS = {"clicks": 0.10, "carts": 0.30, "orders": 0.60}
TOP_N = 20


@dataclass
class Config:
    # --- Données ---
    train_every: int = 1            # garde 1 session de train sur k (1 = toutes) pour aller plus vite

    # --- Graphes de co-visitation ---
    covis_chunk_sessions: int = 50_000   # sessions traitées par bloc (mémoire)
    covis_max_events: int = 30           # derniers événements gardés par session
    covis_top_k: int = 40                # voisins conservés par item
    covis_max_rows: int = 150_000_000    # au-delà : élagage intermédiaire

    # --- Sources de candidats supplémentaires (v0.4) ---
    # "next"     : graphe DIRIGÉ (A puis B), pondéré par 1/écart de position
    # "browse_n" : graphe `browse` normalisé par la popularité des deux extrémités
    # "i2v"      : voisins par similarité d'embeddings item2vec (nécessite gensim)
    extra_sources: tuple = ("next", "browse_n", "i2v")
    pop_norm_alpha: float = 0.5          # w / (deg_sortant(x)^a * deg_entrant(y)^a) ; a=0.5 : normalisation cosinus
    i2v_dim: int = 64
    i2v_window: int = 5
    i2v_epochs: int = 3
    i2v_min_count: int = 5
    i2v_max_items: int = 200_000         # seuls les items les plus fréquents ont des voisins (coût de la recherche)
    i2v_max_events: int = 100            # derniers événements gardés par session pour l'entraînement
    i2v_workers: int = 0                 # 0 = tous les cœurs

    # --- Profil de session et candidats ---
    hist_len: int = 20                   # derniers événements de session utilisés
    hist_decay: float = 0.85             # poids d'un événement = 0.85 ** (âge en nombre d'événements)
    cand_top_n: int = 20                 # voisins gardés par graphe
    n_popular_fill: int = 10             # items populaires ajoutés (filet de sécurité)
    n_popular_list: int = 100            # liste de secours pour compléter à 20
    chunk_sessions: int = 50_000

    # --- Validation locale ---
    val_days: int = 7                    # dernière semaine du train = validation
    val_sessions: int = 100_000
    seed: int = 42
