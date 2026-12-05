"""Construction des graphes item-item (génération de candidats).

Chaque graphe est stocké sous forme (aid_x, aid_y, wgt, rank) avec les top-k voisins de chaque item :
  - browse : tous les événements, fenêtre 24 h -> "ce que l'on regarde ensemble" (clics)
  - cart   : tous les événements, fenêtre 24 h, voisin pondéré par son type (panier > commande > clic)
             -> "ce que l'on regarde puis met au panier" (paniers)
  - buy    : paniers + commandes uniquement, fenêtre 14 jours -> "ce que l'on achète ensemble" (commandes)
  - next   : graphe DIRIGÉ (A puis B), fenêtre 24 h, poids 1/écart de position -> "ce qui vient après"
  - browse_n : `browse` normalisé par la popularité (voir `normalize_pairs`)

Approche classique des solutions publiques de la compétition (co-visitation).
Implémentation pandas par blocs de sessions ; peut être accélérée avec RAPIDS cuDF.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .data import iter_session_chunks


@dataclass(frozen=True)
class CovisSpec:
    name: str
    types: tuple[int, ...]   # types d'événements conservés
    window_sec: int          # fenêtre temporelle max entre deux événements
    weighting: str           # "time" | "type" | "one" | "gap"
    directed: bool = False   # True : seules les paires (x avant y) sont gardées


SPECS = {
    "browse": CovisSpec("browse", (0, 1, 2), 24 * 3600, "time"),
    "cart": CovisSpec("cart", (0, 1, 2), 24 * 3600, "type"),
    "buy": CovisSpec("buy", (1, 2), 14 * 24 * 3600, "one"),
    "next": CovisSpec("next", (0, 1, 2), 24 * 3600, "gap", directed=True),
}
TYPE_WEIGHT_Y = np.array([1.0, 6.0, 3.0], dtype=np.float32)  # clic, panier, commande
_EMPTY = {"aid_x": [], "aid_y": [], "wgt": []}


def _chunk_pairs(ev: pd.DataFrame, spec: CovisSpec, max_events: int,
                 t0: int, t1: int) -> pd.DataFrame:
    ev = ev[ev["type"].isin(spec.types)]
    if ev.empty:
        return pd.DataFrame(_EMPTY)
    # On garde les `max_events` derniers événements de chaque session.
    pos_from_end = ev.groupby("session").cumcount(ascending=False).to_numpy()  # 0 = dernier
    keep = pos_from_end < max_events
    ev = ev[keep][["session", "aid", "ts", "type"]]
    if spec.directed or spec.weighting == "gap":
        ev = ev.assign(pos=pos_from_end[keep])

    m = ev.merge(ev, on="session", suffixes=("_x", "_y"))
    cond = (m["aid_x"] != m["aid_y"]) & ((m["ts_x"] - m["ts_y"]).abs() <= spec.window_sec)
    if spec.directed:
        cond &= m["pos_x"] > m["pos_y"]          # x est antérieur à y (position depuis la fin plus grande)
    m = m[cond]
    if m.empty:
        return pd.DataFrame(_EMPTY)
    m = m.drop_duplicates(["session", "aid_x", "aid_y"])   # première occurrence du couple dans la session

    if spec.weighting == "time":
        wgt = 1.0 + 3.0 * (m["ts_x"].to_numpy() - t0) / max(t1 - t0, 1)
    elif spec.weighting == "type":
        wgt = TYPE_WEIGHT_Y[m["type_y"].to_numpy()]
    elif spec.weighting == "gap":
        wgt = 1.0 / (m["pos_x"].to_numpy() - m["pos_y"].to_numpy())   # successeur immédiat = poids 1
    else:
        wgt = np.ones(len(m), dtype=np.float32)
    out = pd.DataFrame({"aid_x": m["aid_x"].to_numpy(), "aid_y": m["aid_y"].to_numpy(),
                        "wgt": wgt.astype(np.float32)})
    return out.groupby(["aid_x", "aid_y"], sort=False)["wgt"].sum().reset_index()


def _reduce(parts: list[pd.DataFrame | None]) -> pd.DataFrame | None:
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True).groupby(
        ["aid_x", "aid_y"], sort=False)["wgt"].sum().reset_index()


def _topk(df: pd.DataFrame, k: int) -> pd.DataFrame:
    df = df.sort_values(["aid_x", "wgt"], ascending=[True, False], kind="stable")
    df["rank"] = df.groupby("aid_x").cumcount().astype(np.int16)
    df = df[df["rank"] < k].reset_index(drop=True)
    df["aid_x"] = df["aid_x"].astype(np.int32)
    df["aid_y"] = df["aid_y"].astype(np.int32)
    df["wgt"] = df["wgt"].astype(np.float32)
    return df


def _empty_graph() -> pd.DataFrame:
    return pd.DataFrame({"aid_x": np.array([], dtype=np.int32), "aid_y": np.array([], dtype=np.int32),
                         "wgt": np.array([], dtype=np.float32), "rank": np.array([], dtype=np.int16)})


def accumulate_pairs(events: pd.DataFrame, spec: CovisSpec, cfg: Config,
                     merge_every: int = 8, verbose: bool = True) -> pd.DataFrame | None:
    """Agrège les poids de toutes les paires (aid_x, aid_y) sur tout le jeu d'événements."""
    t0, t1 = int(events["ts"].min()), int(events["ts"].max())
    acc: pd.DataFrame | None = None
    parts: list[pd.DataFrame] = []
    for i, chunk in enumerate(iter_session_chunks(events, cfg.covis_chunk_sessions)):
        parts.append(_chunk_pairs(chunk, spec, cfg.covis_max_events, t0, t1))
        if len(parts) >= merge_every:
            acc = _reduce([acc] + parts)
            parts = []
            if acc is not None and len(acc) > cfg.covis_max_rows:
                acc = _topk(acc, 4 * cfg.covis_top_k)[["aid_x", "aid_y", "wgt"]]
        if verbose and (i + 1) % 10 == 0:
            print(f"  [{spec.name}] {i + 1} blocs traités", flush=True)
    return _reduce([acc] + parts)


def normalize_pairs(acc: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Normalisation par la popularité : w'(x,y) = w(x,y) / (deg_sortant(x)^a * deg_entrant(y)^a).

    Sans normalisation, les voisins les mieux classés sont les best-sellers, voisins de presque tout.
    Avec a = 0,5 on obtient une similarité de type cosinus : on remonte les voisins *spécifiques* de x.
    """
    ax, ay, w = acc["aid_x"].to_numpy(), acc["aid_y"].to_numpy(), acc["wgt"].to_numpy(np.float64)
    size = int(max(ax.max(), ay.max())) + 1
    out_deg = np.bincount(ax, weights=w, minlength=size)
    in_deg = np.bincount(ay, weights=w, minlength=size)
    wn = w / (out_deg[ax] ** alpha * in_deg[ay] ** alpha)
    return pd.DataFrame({"aid_x": ax, "aid_y": ay, "wgt": wn.astype(np.float32)})


def build_covisitation(events: pd.DataFrame, spec: CovisSpec, cfg: Config,
                       merge_every: int = 8, verbose: bool = True) -> pd.DataFrame:
    """Construit un graphe top-k à partir d'événements triés par session."""
    acc = accumulate_pairs(events, spec, cfg, merge_every, verbose)
    return _empty_graph() if acc is None else _topk(acc, cfg.covis_top_k)


def build_covisitation_pair(events: pd.DataFrame, spec: CovisSpec, cfg: Config,
                            verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(graphe brut, graphe normalisé par la popularité) à partir d'UNE seule passe sur les données."""
    acc = accumulate_pairs(events, spec, cfg, verbose=verbose)
    if acc is None:
        return _empty_graph(), _empty_graph()
    raw = _topk(acc, cfg.covis_top_k)
    normalized = _topk(normalize_pairs(acc, cfg.pop_norm_alpha), cfg.covis_top_k)
    return raw, normalized
