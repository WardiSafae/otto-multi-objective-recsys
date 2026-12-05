"""Profil de session + génération de candidats.

Pour chaque session on calcule des scores normalisés (max = 1 par session) pour chaque item candidat :
  hist   : poids de l'item dans l'historique de la session (récence x type d'événement)
  <source> : score agrégé des voisins dans chaque source de voisinage
Sources de base : browse, cart, buy (co-visitation). Sources supplémentaires (v0.4, `cfg.extra_sources`) :
next (graphe dirigé), browse_n (browse normalisé par la popularité), i2v (voisins par embeddings item2vec).
Les candidats = historique + top-N de chaque source + quelques items populaires.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .covisitation import SPECS, build_covisitation, build_covisitation_pair

BASE_GRAPHS = ("browse", "cart", "buy")
EXTRA_GRAPHS = ("browse_n", "next", "i2v")
# Un panier ou une commande est un signal d'intention plus fort qu'un clic.
HIST_TYPE_W = np.array([1.0, 3.0, 3.0], dtype=np.float32)  # clic, panier, commande


@dataclass
class Context:
    graphs: dict[str, pd.DataFrame]       # nom de source -> graphe (aid_x, aid_y, wgt, rank)
    popular: np.ndarray


def top_popular(events: pd.DataFrame, n: int = 100, days: int = 7) -> np.ndarray:
    """Items les plus populaires sur les `days` derniers jours (clic=1, panier=3, commande=6)."""
    recent = events[events["ts"] >= int(events["ts"].max()) - days * 86400]
    if recent.empty:
        recent = events
    w = np.array([1.0, 3.0, 6.0])[recent["type"].to_numpy()]
    score = np.bincount(recent["aid"].to_numpy(), weights=w)
    return np.argsort(-score, kind="stable")[:n].astype(np.int32)


# ---------------------------------------------------------------- cache des graphes
def _graph_meta(events: pd.DataFrame, cfg: Config, name: str) -> dict:
    """Empreinte qui doit être identique pour réutiliser un graphe en cache."""
    meta = {"format": 2, "n_events": int(len(events)),
            "t0": int(events["ts"].min()), "t1": int(events["ts"].max()),
            "covis_max_events": cfg.covis_max_events, "covis_top_k": cfg.covis_top_k,
            "train_every": cfg.train_every}
    if name in SPECS:
        meta["spec"] = repr(SPECS[name])
    if name == "browse_n":
        meta.update(spec=repr(SPECS["browse"]), alpha=cfg.pop_norm_alpha)
    if name == "i2v":
        meta.update({k: getattr(cfg, k) for k in ("i2v_dim", "i2v_window", "i2v_epochs", "i2v_min_count",
                                                  "i2v_max_items", "i2v_max_events", "seed")})
    return meta


def _load(cache: Path | None, name: str, meta: dict, verbose: bool) -> pd.DataFrame | None:
    if cache is None or not (cache / f"{name}.json").exists() or not (cache / f"{name}.parquet").exists():
        return None
    if json.load(open(cache / f"{name}.json", encoding="utf-8")) != meta:
        return None
    g = pd.read_parquet(cache / f"{name}.parquet")
    if verbose:
        print(f"Graphe '{name}' rechargé depuis le cache ({len(g):,} arêtes).", flush=True)
    return g


def _save(cache: Path | None, name: str, g: pd.DataFrame, meta: dict) -> None:
    if cache is None:
        return
    cache.mkdir(parents=True, exist_ok=True)
    g.to_parquet(cache / f"{name}.parquet", index=False)
    json.dump(meta, open(cache / f"{name}.json", "w", encoding="utf-8"))


def build_context(events: pd.DataFrame, cfg: Config, verbose: bool = True,
                  cache_dir: str | Path | None = None) -> Context:
    """Construit (ou recharge depuis `cache_dir`) les graphes demandés + la liste de populaires."""
    cache = Path(cache_dir) if cache_dir else None
    extra = tuple(cfg.extra_sources)
    unknown = set(extra) - set(EXTRA_GRAPHS)
    if unknown:
        raise ValueError(f"sources inconnues : {sorted(unknown)} (valides : {EXTRA_GRAPHS})")
    names = BASE_GRAPHS + tuple(n for n in EXTRA_GRAPHS if n in extra)
    metas = {n: _graph_meta(events, cfg, n) for n in names}
    got = {n: _load(cache, n, metas[n], verbose) for n in names}

    # `browse` et `browse_n` partagent la même passe sur les données.
    want_n = "browse_n" in extra
    if got["browse"] is None or (want_n and got["browse_n"] is None):
        if verbose:
            print("Graphe de co-visitation 'browse'" + (" (+ version normalisée)" if want_n else "") + "...", flush=True)
        if want_n:
            got["browse"], got["browse_n"] = build_covisitation_pair(events, SPECS["browse"], cfg, verbose)
            _save(cache, "browse_n", got["browse_n"], metas["browse_n"])
        else:
            got["browse"] = build_covisitation(events, SPECS["browse"], cfg, verbose=verbose)
        _save(cache, "browse", got["browse"], metas["browse"])

    for name in ("cart", "buy", "next"):
        if name in names and got[name] is None:
            if verbose:
                print(f"Graphe de co-visitation '{name}'...", flush=True)
            got[name] = build_covisitation(events, SPECS[name], cfg, verbose=verbose)
            _save(cache, name, got[name], metas[name])

    if "i2v" in names and got["i2v"] is None:
        try:
            from .embeddings import build_item2vec_graph
            if verbose:
                print("Embeddings item2vec...", flush=True)
            if cache is not None:
                cache.mkdir(parents=True, exist_ok=True)
            got["i2v"] = build_item2vec_graph(events, cfg, workdir=cache, verbose=verbose)
            _save(cache, "i2v", got["i2v"], metas["i2v"])
        except ImportError:
            print("ATTENTION : gensim est introuvable, la source 'i2v' est ignorée "
                  "(pip install gensim, ou --extra-sources next,browse_n).", flush=True)
            names = tuple(n for n in names if n != "i2v")

    return Context({n: got[n] for n in names}, top_popular(events, cfg.n_popular_list))


# ---------------------------------------------------------------- profil de session et candidats
def _hist_table(ev: pd.DataFrame, hist_len: int, decay: float) -> pd.DataFrame:
    """Historique agrégé par (session, aid) : poids = somme de decay**âge x poids du type."""
    pos = ev.groupby("session").cumcount(ascending=False).to_numpy()  # 0 = dernier événement
    keep = pos < hist_len
    h = ev[keep]
    w = (decay ** pos[keep]) * HIST_TYPE_W[h["type"].to_numpy()]
    hu = pd.DataFrame({"session": h["session"].to_numpy(), "aid": h["aid"].to_numpy(), "w": w})
    hu = hu.groupby(["session", "aid"], sort=False)["w"].sum().reset_index()
    hu["hist"] = hu["w"] / hu.groupby("session")["w"].transform("max")
    return hu[["session", "aid", "hist"]]


def _graph_scores(hu: pd.DataFrame, graph: pd.DataFrame, name: str, top_n: int) -> pd.DataFrame:
    """Score d'un item = somme sur l'historique de (poids de l'historique x poids de l'arête)."""
    m = hu.merge(graph[["aid_x", "aid_y", "wgt"]], left_on="aid", right_on="aid_x", how="inner")
    if m.empty:
        return pd.DataFrame({"session": np.array([], dtype=np.int32),
                             "aid": np.array([], dtype=np.int32),
                             name: np.array([], dtype=np.float32)})
    m["s"] = (m["hist"] * m["wgt"]).astype(np.float32)
    g = m.groupby(["session", "aid_y"], sort=False)["s"].sum().reset_index()
    g = g.rename(columns={"aid_y": "aid", "s": name})
    g["rank"] = g.groupby("session")[name].rank(ascending=False, method="first")
    g = g[g["rank"] <= top_n].copy()
    g[name] = g[name] / g.groupby("session")[name].transform("max")
    g["session"] = g["session"].astype(np.int32)
    g["aid"] = g["aid"].astype(np.int32)
    return g[["session", "aid", name]]


def build_candidates(ev: pd.DataFrame, ctx: Context, cfg: Config) -> pd.DataFrame:
    """DataFrame(session, aid, in_hist, hist, <une colonne par source>) pour un bloc de sessions."""
    hu = _hist_table(ev, cfg.hist_len, cfg.hist_decay)
    sessions = hu["session"].unique().astype(np.int32)
    names = list(ctx.graphs)
    scored = {n: _graph_scores(hu, ctx.graphs[n], n, cfg.cand_top_n) for n in names}

    pop = ctx.popular[: cfg.n_popular_fill]
    popular = pd.DataFrame({"session": np.repeat(sessions, len(pop)).astype(np.int32),
                            "aid": np.tile(pop, len(sessions)).astype(np.int32)})
    # Ordre des sources : historique, sources de base, POPULAIRES, puis sources supplémentaires.
    # À score égal le tri est stable : les populaires passent avant les voisins des sources
    # supplémentaires, ce qui laisse inchangé le classement des poids de la version 0.3.
    base = [n for n in names if n in BASE_GRAPHS]
    extra = [n for n in names if n not in BASE_GRAPHS]
    parts = [hu[["session", "aid"]]] + [scored[n][["session", "aid"]] for n in base] \
        + [popular] + [scored[n][["session", "aid"]] for n in extra]

    c = pd.concat([p.astype({"session": np.int32, "aid": np.int32}) for p in parts],
                  ignore_index=True).drop_duplicates()
    c = c.merge(hu, on=["session", "aid"], how="left")
    c["in_hist"] = c["hist"].notna().astype(np.int8)
    c["hist"] = c["hist"].fillna(0)
    for name in names:
        c = c.merge(scored[name], on=["session", "aid"], how="left")
        c[name] = c[name].fillna(0)
    for col in ["hist"] + names:
        c[col] = c[col].astype(np.float32)
    return c.sort_values("session", kind="stable").reset_index(drop=True)
