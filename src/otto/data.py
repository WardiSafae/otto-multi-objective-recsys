"""Chargement, conversion JSONL -> Parquet et découpage de validation locale."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .config import TYPE2ID, TYPES


def jsonl_to_parquet(jsonl_path: str | Path, out_dir: str | Path,
                     sessions_per_part: int = 100_000) -> int:
    """Convertit un fichier .jsonl (train/test) en parquets à plat.

    Colonnes : session (int32), aid (int32), ts (int32, secondes), type (int8 : 0/1/2).
    Retourne le nombre de sessions converties.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sess: list[int] = []
    aid: list[int] = []
    ts: list[int] = []
    typ: list[int] = []
    part = 0
    n_sessions = 0
    n_in_part = 0

    def flush() -> None:
        nonlocal part, n_in_part
        if not sess:
            return
        df = pd.DataFrame({
            "session": np.asarray(sess, dtype=np.int32),
            "aid": np.asarray(aid, dtype=np.int32),
            "ts": (np.asarray(ts, dtype=np.int64) // 1000).astype(np.int32),
            "type": np.asarray(typ, dtype=np.int8),
        })
        df.to_parquet(out_dir / f"part_{part:05d}.parquet", index=False)
        part += 1
        n_in_part = 0
        sess.clear(); aid.clear(); ts.clear(); typ.clear()

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            s, evs = obj["session"], obj["events"]
            sess.extend([s] * len(evs))
            aid.extend(e["aid"] for e in evs)
            ts.extend(e["ts"] for e in evs)
            typ.extend(TYPE2ID[e["type"]] for e in evs)
            n_sessions += 1
            n_in_part += 1
            if n_in_part >= sessions_per_part:
                flush()
                print(f"  {n_sessions:,} sessions converties", flush=True)
    flush()
    return n_sessions


def ensure_sorted(df: pd.DataFrame) -> pd.DataFrame:
    """Garantit que les événements sont contigus par session et triés par temps."""
    s = df["session"].to_numpy()
    if (s[1:] < s[:-1]).any():
        df = df.sort_values(["session", "ts"], kind="stable").reset_index(drop=True)
    return df


def load_events(path: str | Path) -> pd.DataFrame:
    """Charge un dossier de parquets (part_*.parquet) ou un parquet unique."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.glob("part_*.parquet"))
    if not files:
        raise FileNotFoundError(f"Aucun parquet trouvé dans {path}")
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    return ensure_sorted(df)


def iter_session_chunks(ev: pd.DataFrame, chunk_sessions: int) -> Iterator[pd.DataFrame]:
    """Découpe `ev` (trié, contigu par session) en blocs d'environ `chunk_sessions` sessions."""
    sess = ev["session"].to_numpy()
    _, starts = np.unique(sess, return_index=True)  # np.unique trie : OK car contigu et trié
    n = len(starts)
    for i in range(0, n, chunk_sessions):
        lo = starts[i]
        hi = starts[i + chunk_sessions] if i + chunk_sessions < n else len(ev)
        yield ev.iloc[lo:hi].copy()


@dataclass
class Split:
    train_part: pd.DataFrame            # événements d'entraînement (avant la coupure)
    val_input: pd.DataFrame             # sessions de validation tronquées
    val_labels: dict[str, pd.DataFrame]  # type -> DataFrame(session, aid)


def make_validation_split(train: pd.DataFrame, days: int = 7, seed: int = 42) -> Split:
    """Reproduit le protocole de test : la dernière semaine sert de validation.

    - train_part : événements antérieurs à la coupure (sessions commencées avant la coupure).
    - val_input  : sessions commencées après la coupure, tronquées en un point aléatoire.
    - val_labels : clics = prochain clic ; paniers/commandes = tous les aid futurs.
    """
    cutoff = int(train["ts"].max()) - days * 86400
    start = train.groupby("session", sort=False)["ts"].min()
    val_ids = start.index[start.to_numpy() >= cutoff]

    is_val = train["session"].isin(val_ids).to_numpy()
    train_part = train[~is_val & (train["ts"].to_numpy() < cutoff)].reset_index(drop=True)

    v = train[is_val].reset_index(drop=True)
    n_row = v.groupby("session")["session"].transform("size").to_numpy()
    v = v[n_row >= 2].reset_index(drop=True)

    n = v.groupby("session", sort=False).size()
    rng = np.random.default_rng(seed)
    cut = 1 + (rng.random(len(n)) * (n.to_numpy() - 1)).astype(np.int64)  # dans [1, n-1]
    cut_row = np.repeat(cut, n.to_numpy())
    pos = v.groupby("session", sort=False).cumcount().to_numpy()

    val_input = v[pos < cut_row].reset_index(drop=True)
    fut = v[pos >= cut_row]

    labels = {
        "clicks": fut[fut["type"] == 0].drop_duplicates("session")[["session", "aid"]],
        "carts": fut[fut["type"] == 1][["session", "aid"]].drop_duplicates(),
        "orders": fut[fut["type"] == 2][["session", "aid"]].drop_duplicates(),
    }
    labels = {t: labels[t].reset_index(drop=True) for t in TYPES}
    return Split(train_part, val_input, labels)


def sample_sessions(ev: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Sous-échantillon aléatoire de n sessions (conserve l'ordre)."""
    ids = ev["session"].unique()
    if len(ids) <= n:
        return ev
    keep = np.random.default_rng(seed).choice(ids, size=n, replace=False)
    return ev[ev["session"].isin(keep)].reset_index(drop=True)
