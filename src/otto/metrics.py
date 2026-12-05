"""Métrique officielle : Recall@20 par type, moyenne pondérée 0.10 / 0.30 / 0.60."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import METRIC_WEIGHTS, TOP_N, TYPES


def recall_at_20(pred: pd.DataFrame, gt: pd.DataFrame) -> float:
    """Recall@20 micro-moyenné : sum(hits) / sum(min(20, |gt|)).

    pred : DataFrame(session, aid), au plus 20 aid uniques par session.
    gt   : DataFrame(session, aid), vérité terrain (clics : un seul aid par session).
    """
    gt = gt.drop_duplicates(["session", "aid"])
    cap = gt.groupby("session").size().clip(upper=TOP_N)
    pred = pred.drop_duplicates(["session", "aid"])
    hits = pred.merge(gt, on=["session", "aid"], how="inner").groupby("session").size()
    return float(hits.sum() / cap.sum()) if cap.sum() > 0 else 0.0


def weighted_score(per_type: dict[str, float]) -> float:
    return float(sum(METRIC_WEIGHTS[t] * per_type[t] for t in TYPES))


def evaluate(pred_by_type: dict[str, pd.DataFrame],
             gt_by_type: dict[str, pd.DataFrame]) -> dict[str, float]:
    res = {t: recall_at_20(pred_by_type[t], gt_by_type[t]) for t in TYPES}
    res["weighted"] = weighted_score(res)
    return res


def candidate_coverage(cands: pd.DataFrame, gt: pd.DataFrame) -> float:
    """Borne supérieure du ranker : part de la vérité terrain présente dans les candidats."""
    gt = gt.drop_duplicates(["session", "aid"])
    cap = gt.groupby("session").size().clip(upper=TOP_N)
    hits = cands[["session", "aid"]].merge(gt, on=["session", "aid"], how="inner") \
        .groupby("session").size()
    hits = hits.reindex(cap.index, fill_value=0).clip(upper=cap)
    return float(hits.sum() / cap.sum()) if cap.sum() > 0 else 0.0


def hits_and_cap(pred: pd.DataFrame, gt: pd.DataFrame, sessions: pd.Index) -> tuple[np.ndarray, np.ndarray]:
    """Hits et plafond min(20, |GT|) par session, alignés sur `sessions` (0 si pas de GT)."""
    gt = gt.drop_duplicates(["session", "aid"])
    cap = gt.groupby("session").size().clip(upper=TOP_N).reindex(sessions, fill_value=0)
    hits = (pred.drop_duplicates(["session", "aid"]).merge(gt, on=["session", "aid"], how="inner")
            .groupby("session").size().reindex(sessions, fill_value=0))
    return hits.to_numpy(np.float64), cap.to_numpy(np.float64)


def bootstrap_from_arrays(arrays: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]], ref: str,
                          n_boot: int = 300, seed: int = 0, alpha: float = 0.05) -> dict:
    """Bootstrap sur les sessions (rééchantillonnage identique pour toutes les variantes).

    arrays[variante][type] = (hits, cap) par session. Retourne, pour chaque variante, l'IC du score
    pondéré et l'IC de l'écart *apparié* avec la variante de référence `ref`.
    """
    names = list(arrays)
    n = len(arrays[ref][TYPES[0]][0])
    rng = np.random.default_rng(seed)
    vals = {nm: [] for nm in names}
    diffs = {nm: [] for nm in names}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
        sc = {}
        for nm in names:
            sc[nm] = sum(METRIC_WEIGHTS[t] * (w @ arrays[nm][t][0]) / max(w @ arrays[nm][t][1], 1.0)
                         for t in TYPES)
            vals[nm].append(sc[nm])
        for nm in names:
            diffs[nm].append(sc[nm] - sc[ref])

    def q(v):
        return [float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))]

    return {nm: {"weighted_mean": float(np.mean(vals[nm])), "weighted_ci95": q(vals[nm]),
                 "diff_vs_ref_mean": float(np.mean(diffs[nm])), "diff_vs_ref_ci95": q(diffs[nm])}
            for nm in names}


def coverage_by_source(cands: pd.DataFrame, gt: dict[str, pd.DataFrame], base: tuple[str, ...],
                       extra: tuple[str, ...]) -> dict:
    """Couverture des candidats selon l'ensemble de sources, et coût (candidats par session).

    base = historique + graphes de base + populaires (lignes dont tous les scores sont nuls et hors
    historique) ; chaque source supplémentaire est ajoutée seule, puis toutes ensemble.
    Approximation : un item populaire qui est aussi voisin d'une source supplémentaire n'est pas
    compté dans la base.
    """
    score_cols = [c for c in cands.columns if c not in ("session", "aid", "in_hist")]
    in_hist = cands["in_hist"].to_numpy() == 1
    popular_only = (~in_hist) & ~(cands[score_cols].to_numpy() > 0).any(axis=1)
    base_cols = [c for c in base if c in cands.columns]
    m_base = in_hist | popular_only | (cands[base_cols].to_numpy() > 0).any(axis=1)
    masks = {"base": m_base}
    present = [e for e in extra if e in cands.columns]
    for e in present:
        masks[f"base+{e}"] = m_base | (cands[e].to_numpy() > 0)
    if len(present) > 1:
        masks["base+toutes"] = m_base | (cands[present].to_numpy() > 0).any(axis=1)
    n_sessions = cands["session"].nunique()
    out = {}
    for name, m in masks.items():
        sub = cands[m]
        out[name] = {t: candidate_coverage(sub, gt[t]) for t in TYPES}
        out[name]["candidats_par_session"] = float(m.sum() / n_sessions)
    return out
