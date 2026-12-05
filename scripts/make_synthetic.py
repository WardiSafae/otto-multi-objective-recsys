"""Génère un mini jeu de données synthétique au format OTTO (pour tester le pipeline).

Les items sont répartis en catégories ; une session explore une catégorie, ce qui crée
une structure de co-visitation exploitable. Ce n'est PAS le vrai jeu de données.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

T0 = 1_659_312_000  # 1er août 2022 (secondes)
DAY = 86_400


def gen_sessions(rng, n_sessions, first_id, t_start, t_end, n_items, n_cat, truncate):
    cat_of = np.arange(n_items) % n_cat
    items_by_cat = [np.where(cat_of == c)[0] for c in range(n_cat)]
    pop = 1.0 / (np.arange(1, n_items // n_cat + 1) ** 0.8)
    for i in range(n_sessions):
        cat = rng.integers(n_cat)
        pool = items_by_cat[cat]
        p = pop[: len(pool)] / pop[: len(pool)].sum()
        n_ev = int(min(60, 2 + rng.geometric(0.12)))
        ts = int(rng.integers(t_start, t_end)) * 1000
        events, seen = [], []
        for _ in range(n_ev):
            aid = int(rng.choice(pool, p=p))
            ts += int(rng.integers(5, 120)) * 1000
            events.append({"aid": aid, "ts": ts, "type": "clicks"})
            seen.append(aid)
            if rng.random() < 0.08:
                events.append({"aid": aid, "ts": ts + 3000, "type": "carts"})
                if rng.random() < 0.4:
                    events.append({"aid": aid, "ts": ts + 9000, "type": "orders"})
        if truncate:
            if len(events) < 2:
                events = events + [dict(events[0], ts=events[0]["ts"] + 1000)]
            k = int(rng.integers(1, len(events)))
            events = events[:k]
        yield {"session": first_id + i, "events": events}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw_synth")
    ap.add_argument("--train-sessions", type=int, default=20_000)
    ap.add_argument("--test-sessions", type=int, default=2_000)
    ap.add_argument("--n-items", type=int, default=2_000)
    ap.add_argument("--n-cat", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w") as f:
        for s in gen_sessions(rng, a.train_sessions, 0, T0, T0 + 28 * DAY, a.n_items, a.n_cat, False):
            f.write(json.dumps(s) + "\n")
    with open(out / "test.jsonl", "w") as f:
        for s in gen_sessions(rng, a.test_sessions, a.train_sessions, T0 + 28 * DAY,
                              T0 + 35 * DAY, a.n_items, a.n_cat, True):
            f.write(json.dumps(s) + "\n")
    print(f"Données synthétiques écrites dans {out}")


if __name__ == "__main__":
    main()
