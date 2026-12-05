"""Orchestration : validation locale (ablation + intervalles de confiance) et prédiction finale."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .candidates import BASE_GRAPHS, EXTRA_GRAPHS, build_candidates, build_context
from .config import TOP_N, TYPES, Config
from .data import (ensure_sorted, iter_session_chunks, load_events, make_validation_split,
                   sample_sessions)
from .metrics import bootstrap_from_arrays, candidate_coverage, coverage_by_source, evaluate, hits_and_cap
from .scoring import VARIANTS, WEIGHTS, load_weights, pad_with_popular, score, top_n_per_session
from .submission import check_submission, write_submission


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _subsample(ev: pd.DataFrame, every: int) -> pd.DataFrame:
    """Garde 1 session sur `every` (session % every == 0) : version rapide pour tester."""
    if every <= 1:
        return ev
    return ev[(ev["session"].to_numpy() % every) == 0].reset_index(drop=True)


def _popular_pred(sessions: np.ndarray, popular: np.ndarray) -> pd.DataFrame:
    top = popular[:TOP_N]
    return pd.DataFrame({
        "session": np.repeat(sessions, len(top)).astype(np.int32),
        "aid": np.tile(top, len(sessions)).astype(np.int32),
        "rank": np.tile(np.arange(len(top)), len(sessions)).astype(np.int64)})


def _predict(c: pd.DataFrame, weights: dict, only_hist: bool, sessions: np.ndarray,
             popular: np.ndarray) -> dict[str, pd.DataFrame]:
    out = {}
    for t in TYPES:
        cc = c[c["in_hist"] == 1] if only_hist else c
        out[t] = pad_with_popular(top_n_per_session(cc, score(cc, weights[t])), sessions, popular)
    return out


def run_validation(parquet_dir: str | Path, reports_dir: str | Path, cfg: Config,
                   cache_dir: str | Path | None = None, weights_path: str | Path | None = None) -> dict:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_dir) if cache_dir else None

    _log("Chargement du train...")
    train = _subsample(load_events(Path(parquet_dir) / "train"), cfg.train_every)
    _log(f"  {len(train):,} événements, {train['session'].nunique():,} sessions")
    split = make_validation_split(train, cfg.val_days, cfg.seed)
    del train
    _log(f"Split : train_part={len(split.train_part):,} événements ; "
         f"sessions de validation={split.val_input['session'].nunique():,}")

    ctx = build_context(split.train_part, cfg, cache_dir=cache / "graphs_val" if cache else None)
    val_in = sample_sessions(split.val_input, cfg.val_sessions, cfg.seed)
    sessions = np.sort(val_in["session"].unique())
    _log(f"Candidats pour {len(sessions):,} sessions de validation...")
    cands = pd.concat([build_candidates(ch, ctx, cfg)
                       for ch in iter_session_chunks(val_in, cfg.chunk_sessions)], ignore_index=True)
    gt = {t: split.val_labels[t][split.val_labels[t]["session"].isin(sessions)] for t in TYPES}

    if cache is not None:   # permet `otto.cli tune` sans recalculer les graphes ni les candidats
        cache.mkdir(parents=True, exist_ok=True)
        cands.to_parquet(cache / "cands.parquet", index=False)
        for t in TYPES:
            gt[t].to_parquet(cache / f"gt_{t}.parquet", index=False)

    variants = dict(VARIANTS)
    if weights_path:
        variants["final"] = (load_weights(weights_path), False)
        _log(f"Variante 'final' évaluée avec les poids de {weights_path} "
             "(attention : réglés sur la moitié de rang pair de ces mêmes sessions ; le contrôle honnête "
             "est le bloc 'holdout' de `tune`)")

    preds = {"popular": {t: _popular_pred(sessions, ctx.popular) for t in TYPES}}
    for name, (weights, only_hist) in variants.items():
        _log(f"Prédiction '{name}'...")
        preds[name] = _predict(cands, weights, only_hist, sessions, ctx.popular)

    results: dict = {name: evaluate(p, gt) for name, p in preds.items()}
    results["candidate_coverage"] = {t: candidate_coverage(cands, gt[t]) for t in TYPES}
    results["coverage_by_source"] = coverage_by_source(cands, gt, BASE_GRAPHS, EXTRA_GRAPHS)
    _log("Bootstrap sur les sessions...")
    idx = pd.Index(sessions)
    arrays = {nm: {t: hits_and_cap(p[t], gt[t], idx) for t in TYPES} for nm, p in preds.items()}
    results["bootstrap"] = bootstrap_from_arrays(arrays, ref="final")
    results["config"] = {"train_every": cfg.train_every, "val_sessions": len(sessions),
                         "sources": list(ctx.graphs),
                         "weights_file": str(weights_path) if weights_path else None}

    with open(reports_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    _print_table(results)
    return results


def _print_table(results: dict) -> None:
    print("\n=== Ablation en validation locale (Recall@20) ===")
    print(f"{'méthode':<22}{'clicks':>9}{'carts':>9}{'orders':>9}{'pondéré':>10}")
    for name in ("popular", "history_only", "graphs_only", "single_graph", "final"):
        r = results[name]
        print(f"{name:<22}{r['clicks']:>9.4f}{r['carts']:>9.4f}{r['orders']:>9.4f}{r['weighted']:>10.4f}")
    cc = results["candidate_coverage"]
    print(f"{'couverture candidats':<22}{cc['clicks']:>9.4f}{cc['carts']:>9.4f}{cc['orders']:>9.4f}")
    print("\n=== Couverture des candidats selon les sources (borne supérieure du Recall@20) ===")
    print(f"{'sources':<22}{'clicks':>9}{'carts':>9}{'orders':>9}{'cand./session':>15}")
    for name, c in results["coverage_by_source"].items():
        print(f"{name:<22}{c['clicks']:>9.4f}{c['carts']:>9.4f}{c['orders']:>9.4f}{c['candidats_par_session']:>15.1f}")
    print("\n=== Bootstrap sur les sessions (IC à 95 %) : score pondéré et écart apparié vs 'final' ===")
    for name, b in results["bootstrap"].items():
        lo, hi = b["weighted_ci95"]
        dlo, dhi = b["diff_vs_ref_ci95"]
        sig = "" if name == "final" else ("  *" if dlo > 0 or dhi < 0 else "  (écart non significatif)")
        print(f"{name:<22}{b['weighted_mean']:.4f} [{lo:.4f}, {hi:.4f}]   "
              f"écart {b['diff_vs_ref_mean']:+.4f} [{dlo:+.4f}, {dhi:+.4f}]{sig}")


def run_prediction(parquet_dir: str | Path, out_path: str | Path, cfg: Config,
                   sample_submission: str | Path | None = None,
                   cache_dir: str | Path | None = None, weights_path: str | Path | None = None) -> pd.DataFrame:
    parquet_dir = Path(parquet_dir)
    weights = load_weights(weights_path) if weights_path else WEIGHTS
    if weights_path:
        _log(f"Poids chargés depuis {weights_path}")
    _log("Chargement train + test...")
    train = _subsample(load_events(parquet_dir / "train"), cfg.train_every)
    test = load_events(parquet_dir / "test")
    allev = ensure_sorted(pd.concat([train, test], ignore_index=True))
    del train
    cache = Path(cache_dir) / "graphs_full" if cache_dir else None
    ctx = build_context(allev, cfg, cache_dir=cache)   # les événements observés du test enrichissent les graphes
    del allev

    test_sessions = test["session"].unique()
    pieces: dict[str, list[pd.DataFrame]] = {t: [] for t in TYPES}
    for i, chunk in enumerate(iter_session_chunks(test, cfg.chunk_sessions)):
        c = build_candidates(chunk, ctx, cfg)
        for t in TYPES:
            pieces[t].append(top_n_per_session(c, score(c, weights[t])))
        if (i + 1) % 5 == 0:
            _log(f"  {i + 1} blocs de test traités")
    pred = {t: pad_with_popular(pd.concat(pieces[t], ignore_index=True), test_sessions, ctx.popular)
            for t in TYPES}

    sub = write_submission(pred, out_path)
    check_submission(sub, sample_submission, None if sample_submission else list(test_sessions))
    _log(f"Soumission écrite : {out_path} ({len(sub):,} lignes)")
    return sub
