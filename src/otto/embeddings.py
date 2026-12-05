"""Embeddings d'items (item2vec) et voisins par similarité cosinus.

item2vec (Barkan & Koenigstein, 2016) applique Word2Vec (skip-gram avec échantillonnage négatif) en
traitant chaque session comme une phrase et chaque produit comme un mot. Deux produits qui apparaissent
dans des contextes proches reçoivent des vecteurs proches, y compris s'ils ne sont JAMAIS dans la même
session : c'est ce que les graphes de co-visitation ne capturent pas (ils exigent une co-occurrence directe).

Le modèle est entraîné avec gensim (`pip install gensim`). Les voisins sont les top-k par cosinus, restreints
aux `i2v_max_items` items les plus fréquents (la recherche exacte coûte O(n²) ; les items rares ont de
toute façon des vecteurs peu fiables).
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .data import iter_session_chunks


def _write_corpus(events: pd.DataFrame, path: Path, max_events: int) -> int:
    """Une session par ligne : les aid séparés par des espaces, dans l'ordre chronologique."""
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for chunk in iter_session_chunks(events, 200_000):
            chunk = chunk.groupby("session", sort=False).tail(max_events)
            size = chunk.groupby("session", sort=False)["aid"].transform("size")
            chunk = chunk[size >= 2]                    # une session d'un seul item n'a pas de contexte
            if chunk.empty:
                continue
            lines = chunk["aid"].astype(str).groupby(chunk["session"], sort=False).agg(" ".join)
            f.write("\n".join(lines.tolist()) + "\n")
            n += len(lines)
    return n


def train_item2vec(events: pd.DataFrame, cfg: Config, workdir: str | Path | None = None, verbose: bool = True):
    """Entraîne Word2Vec (skip-gram) sur les sessions. Retourne les vecteurs (KeyedVectors)."""
    from gensim.models import Word2Vec          # import différé : dépendance optionnelle

    tmp = tempfile.mkdtemp(dir=workdir)
    path = Path(tmp) / "sessions.txt"
    n = _write_corpus(events, path, cfg.i2v_max_events)
    if verbose:
        print(f"  [i2v] corpus : {n:,} sessions", flush=True)
    model = Word2Vec(corpus_file=str(path), vector_size=cfg.i2v_dim, window=cfg.i2v_window,
                     min_count=cfg.i2v_min_count, sg=1, negative=5, epochs=cfg.i2v_epochs,
                     workers=cfg.i2v_workers or os.cpu_count() or 1, seed=cfg.seed)
    path.unlink(missing_ok=True)
    os.rmdir(tmp)
    return model.wv


def knn_graph(kv, cfg: Config, chunk: int = 500) -> pd.DataFrame:
    """Top-k voisins par similarité cosinus -> graphe (aid_x, aid_y, wgt = cosinus, rank)."""
    keys = np.array([int(k) for k in kv.index_to_key[: cfg.i2v_max_items]], dtype=np.int32)  # triés par fréquence
    if len(keys) < 2:
        return pd.DataFrame({"aid_x": np.array([], dtype=np.int32), "aid_y": np.array([], dtype=np.int32),
                             "wgt": np.array([], dtype=np.float32), "rank": np.array([], dtype=np.int16)})
    M = np.asarray(kv.vectors[: len(keys)], dtype=np.float32)
    M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    k = min(cfg.covis_top_k, len(keys) - 1)
    xs, ys, ws = [], [], []
    for lo in range(0, len(keys), chunk):
        hi = min(lo + chunk, len(keys))
        sims = M[lo:hi] @ M.T
        sims[np.arange(hi - lo), np.arange(lo, hi)] = -np.inf          # pas d'auto-voisin
        idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        val = np.take_along_axis(sims, idx, axis=1)
        order = np.argsort(-val, axis=1)
        idx, val = np.take_along_axis(idx, order, axis=1), np.take_along_axis(val, order, axis=1)
        xs.append(np.repeat(keys[lo:hi], k)); ys.append(keys[idx].ravel()); ws.append(val.ravel())
    g = pd.DataFrame({"aid_x": np.concatenate(xs), "aid_y": np.concatenate(ys),
                      "wgt": np.clip(np.concatenate(ws), 0.0, None).astype(np.float32)})
    g["rank"] = np.tile(np.arange(k), len(keys)).astype(np.int16)
    return g[g["wgt"] > 0].reset_index(drop=True)


def build_item2vec_graph(events: pd.DataFrame, cfg: Config, workdir: str | Path | None = None,
                         verbose: bool = True) -> pd.DataFrame:
    kv = train_item2vec(events, cfg, workdir, verbose)
    if verbose:
        print(f"  [i2v] {len(kv.index_to_key):,} items dans le vocabulaire ; recherche des voisins...", flush=True)
    return knn_graph(kv, cfg)
