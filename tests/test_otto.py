import numpy as np
import pandas as pd

from otto.config import Config
from otto.covisitation import SPECS, build_covisitation
from otto.data import make_validation_split
from otto.metrics import recall_at_20, weighted_score
from otto.scoring import WEIGHTS, pad_with_popular, score, top_n_per_session


def _events():
    # deux sessions qui voient (1, 2) ensemble, une session qui voit (1, 3)
    rows = [(0, 1, 100, 0), (0, 2, 110, 0), (1, 1, 200, 0), (1, 2, 210, 1), (2, 1, 300, 0), (2, 3, 310, 0)]
    return pd.DataFrame(rows, columns=["session", "aid", "ts", "type"]).astype(
        {"session": "int32", "aid": "int32", "ts": "int32", "type": "int8"})


def test_recall_micro_average():
    gt = pd.DataFrame({"session": [1, 1, 2], "aid": [10, 11, 20]})
    pred = pd.DataFrame({"session": [1, 2], "aid": [10, 99]})
    # hits = 1 ; dénominateur = min(20, 2) + min(20, 1) = 3
    assert abs(recall_at_20(pred, gt) - 1 / 3) < 1e-9


def test_weighted_score_weights():
    assert abs(weighted_score({"clicks": 1, "carts": 1, "orders": 1}) - 1.0) < 1e-9
    assert abs(weighted_score({"clicks": 0, "carts": 0, "orders": 1}) - 0.6) < 1e-9


def test_covisitation_counts_pairs():
    cfg = Config(covis_chunk_sessions=2, covis_top_k=5)
    m = build_covisitation(_events(), SPECS["cart"], cfg, verbose=False)
    row = m[(m.aid_x == 1) & (m.aid_y == 2)].iloc[0]
    # session 0 : poids clic = 1 ; session 1 : poids panier = 6
    assert abs(row["wgt"] - 7.0) < 1e-6
    assert (m["aid_x"] != m["aid_y"]).all()


def test_buy2buy_ignores_clicks():
    cfg = Config(covis_top_k=5)
    m = build_covisitation(_events(), SPECS["buy"], cfg, verbose=False)
    assert len(m) == 0


def test_validation_split_no_leak():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(200):
        t0 = 1_000_000 + int(rng.integers(0, 14 * 86400))
        for k in range(int(rng.integers(2, 8))):
            rows.append((s, int(rng.integers(0, 50)), t0 + 10 * k, int(rng.integers(0, 3))))
    df = pd.DataFrame(rows, columns=["session", "aid", "ts", "type"])
    sp = make_validation_split(df, days=7, seed=1)
    cutoff = df.ts.max() - 7 * 86400
    assert (sp.train_part.ts < cutoff).all()
    assert set(sp.train_part.session).isdisjoint(set(sp.val_input.session))
    assert sp.val_labels["clicks"].session.is_unique


def test_pad_with_popular_fills_to_20_without_duplicates():
    pred = pd.DataFrame({"session": [1, 1], "aid": [5, 6], "rank": [0, 1]})
    out = pad_with_popular(pred, np.array([1, 2]), np.arange(100, 0, -1), n=20)
    for s in (1, 2):
        a = out[out.session == s].sort_values("rank")["aid"].tolist()
        assert len(a) == 20 and len(set(a)) == 20
    assert out[out.session == 1].sort_values("rank")["aid"].tolist()[:2] == [5, 6]


def test_top_n_per_session_orders_by_score():
    c = pd.DataFrame({"session": [1, 1, 1], "aid": [7, 8, 9]})
    out = top_n_per_session(c, np.array([0.1, 0.9, 0.5]), n=2)
    assert out["aid"].tolist() == [8, 9]


def test_score_uses_objective_specific_weights():
    c = pd.DataFrame({"hist": [1.0, 0.0], "browse": [0.0, 1.0], "cart": [0.0, 0.0], "buy": [0.0, 0.0]})
    assert list(score(c, WEIGHTS["clicks"])) == [1.0, 0.5]
    # pour les commandes, le graphe "browse" n'est pas utilisé
    assert list(score(c, WEIGHTS["orders"])) == [0.5, 0.0]


# ---------- v0.3 : tune, bootstrap, cache, poids ----------
def _toy_cands(n_sessions=40, seed=0):
    rng = np.random.default_rng(seed)
    rows, gt = [], []
    for s in range(n_sessions):
        for a in range(12):
            rows.append((s, a, rng.random(), rng.random(), rng.random(), rng.random()))
        for a in rng.choice(12, size=3, replace=False):
            gt.append((s, int(a)))
    c = pd.DataFrame(rows, columns=["session", "aid", "hist", "browse", "cart", "buy"])
    return c, pd.DataFrame(gt, columns=["session", "aid"])


def test_fasteval_matches_official_recall():
    from otto.metrics import recall_at_20
    from otto.tune import FastEval
    c, gt = _toy_cands()
    FEATURES = ["hist", "browse", "cart", "buy"]
    w = [0.5, 1.0, 0.0, 2.0]
    fast = FastEval(c, gt).recall(w)
    s = sum(wi * c[f].to_numpy() for wi, f in zip(w, FEATURES))
    pred = top_n_per_session(c, s.astype(np.float32))
    assert abs(fast - recall_at_20(pred, gt)) < 1e-9


def test_coordinate_ascent_never_worse_than_init():
    from otto.tune import FastEval, coordinate_ascent
    c, gt = _toy_cands(seed=1)
    ev = FastEval(c, gt)
    w, best = coordinate_ascent(ev, {"hist": 1.0})
    assert best >= ev.recall([1.0, 0, 0, 0]) - 1e-12


def test_bootstrap_identical_variants_have_zero_diff():
    from otto.metrics import bootstrap_from_arrays
    rng = np.random.default_rng(0)
    arr = {t: (rng.integers(0, 3, 200).astype(float), np.full(200, 3.0)) for t in ("clicks", "carts", "orders")}
    out = bootstrap_from_arrays({"a": arr, "b": arr}, ref="a", n_boot=50)
    assert out["b"]["diff_vs_ref_ci95"] == [0.0, 0.0]
    lo, hi = out["a"]["weighted_ci95"]
    assert lo <= out["a"]["weighted_mean"] <= hi


def test_load_weights_roundtrip(tmp_path):
    import json
    from otto.scoring import load_weights
    p = tmp_path / "w.json"
    json.dump({"weights": {"clicks": {"hist": 1, "browse": 0.5, "cart": 0, "buy": 0},
                           "carts": {"hist": 1, "cart": 1}, "orders": {"buy": 1, "hist": 2}}}, open(p, "w"))
    w = load_weights(p)
    assert w["clicks"] == {"hist": 1.0, "browse": 0.5} and w["orders"]["hist"] == 2.0


def test_graph_cache_reused_and_invalidated(tmp_path):
    from otto.candidates import build_context
    cfg = Config(covis_top_k=5, extra_sources=())
    ev = _events()
    c1 = build_context(ev, cfg, verbose=False, cache_dir=tmp_path)
    assert (tmp_path / "browse.parquet").exists()
    c2 = build_context(ev, cfg, verbose=False, cache_dir=tmp_path)
    pd.testing.assert_frame_equal(c1.graphs["cart"], c2.graphs["cart"])
    # un autre paramètre invalide le cache (l'empreinte ne correspond plus)
    cfg2 = Config(covis_top_k=1, extra_sources=())
    c3 = build_context(ev, cfg2, verbose=False, cache_dir=tmp_path)
    assert c3.graphs["browse"].groupby("aid_x").size().max() <= 1


# ---------- v0.4 : graphes dirigés, normalisation, item2vec, sources ----------
def _seq_events(seqs):
    """seqs : liste de listes d'aid (clics espacés de 10 s) -> DataFrame d'événements."""
    rows = [(s, a, 1_000_000 + 10 * k, 0) for s, seq in enumerate(seqs) for k, a in enumerate(seq)]
    return pd.DataFrame(rows, columns=["session", "aid", "ts", "type"]).astype(
        {"session": "int32", "aid": "int32", "ts": "int32", "type": "int8"})


def test_directed_graph_keeps_only_forward_pairs_with_gap_weight():
    cfg = Config(covis_top_k=10)
    g = build_covisitation(_seq_events([[1, 2, 3]]), SPECS["next"], cfg, verbose=False)
    w = {(int(r.aid_x), int(r.aid_y)): float(r.wgt) for r in g.itertuples()}
    assert (1, 2) in w and (2, 1) not in w and (3, 1) not in w
    assert abs(w[(1, 2)] - 1.0) < 1e-6 and abs(w[(1, 3)] - 0.5) < 1e-6   # successeur immédiat = 1 ; écart 2 = 1/2


def test_popularity_normalization_demotes_bestsellers():
    from otto.covisitation import build_covisitation_pair
    # 1 est lié à 99 (best-seller, vu avec tout le monde) et à 2 (spécifique) ; 1->99 et 1->2 ont le même poids brut
    seqs = [[1, 99], [1, 99], [1, 2], [1, 2]] + [[99, k] for k in range(10, 40)]
    raw, norm = build_covisitation_pair(_seq_events(seqs), SPECS["browse"], Config(covis_top_k=3), verbose=False)
    r1 = raw[raw.aid_x == 1].set_index("aid_y")["wgt"]
    n1 = norm[norm.aid_x == 1].set_index("aid_y")["wgt"]
    assert abs(r1[99] - r1[2]) < 1e-6          # poids bruts égaux
    assert n1[2] > n1[99]                       # après normalisation, le voisin spécifique passe devant


def test_item2vec_graph_links_items_of_same_context():
    import pytest
    pytest.importorskip("gensim")
    from otto.embeddings import build_item2vec_graph
    rng = np.random.default_rng(0)
    groups = [list(range(0, 8)), list(range(100, 108))]
    seqs = [list(rng.permutation(groups[i % 2])[:6]) for i in range(400)]
    cfg = Config(i2v_dim=16, i2v_epochs=20, i2v_min_count=1, i2v_workers=1, covis_top_k=3)
    g = build_item2vec_graph(_seq_events(seqs), cfg, verbose=False)
    nb = set(g[g.aid_x == 0]["aid_y"])
    assert nb and nb <= set(groups[0])          # les voisins de 0 viennent de son propre groupe


def test_context_with_extra_sources_and_candidates_columns():
    cfg = Config(covis_top_k=5, extra_sources=("next", "browse_n"), n_popular_fill=3, cand_top_n=5)
    from otto.candidates import build_candidates, build_context
    ev = _seq_events([[1, 2, 3, 4]] * 6 + [[2, 3, 5]] * 3)
    ctx = build_context(ev, cfg, verbose=False)
    assert list(ctx.graphs) == ["browse", "cart", "buy", "browse_n", "next"]
    c = build_candidates(ev[ev.session == 0], ctx, cfg)
    assert {"hist", "browse", "cart", "buy", "browse_n", "next"} <= set(c.columns)


def test_coverage_by_source_adds_only_new_hits():
    from otto.metrics import coverage_by_source
    c = pd.DataFrame({"session": [0, 0, 0], "aid": [1, 2, 3], "in_hist": [1, 0, 0],
                      "hist": [1.0, 0, 0], "browse": [0, 1.0, 0], "cart": [0, 0, 0], "buy": [0, 0, 0],
                      "next": [0, 0, 1.0]})
    gt = {"clicks": pd.DataFrame({"session": [0], "aid": [3]}),
          "carts": pd.DataFrame({"session": [0], "aid": [2]}),
          "orders": pd.DataFrame({"session": [0], "aid": [1]})}
    cov = coverage_by_source(c, gt, ("browse", "cart", "buy"), ("next",))
    assert cov["base"]["clicks"] == 0.0 and cov["base+next"]["clicks"] == 1.0
    assert cov["base"]["carts"] == 1.0 and cov["base"]["orders"] == 1.0


def test_missing_gensim_skips_i2v_without_crashing(monkeypatch):
    import sys
    from otto.candidates import build_context
    for mod in ("gensim", "gensim.models"):                 # simule l'absence de gensim
        monkeypatch.setitem(sys.modules, mod, None)
    cfg = Config(covis_top_k=3, extra_sources=("i2v",))
    ctx = build_context(_seq_events([[1, 2, 3]] * 4), cfg, verbose=False)
    assert "i2v" not in ctx.graphs and "browse" in ctx.graphs


def test_tune_split_is_balanced_even_when_all_session_ids_are_even():
    from otto.tune import split_halves
    c = pd.DataFrame({"session": np.repeat(np.arange(0, 400, 4), 3), "aid": np.tile([1, 2, 3], 100)})
    a = split_halves(c)           # --train-every 4 : tous les identifiants sont multiples de 4
    assert a.sum() == 150 and (~a).sum() == 150
    assert set(c[a]["session"]).isdisjoint(set(c[~a]["session"]))
