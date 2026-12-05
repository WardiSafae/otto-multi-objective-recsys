"""Écriture et vérification du fichier de soumission Kaggle."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import TOP_N, TYPES


def to_labels(pred: pd.DataFrame, type_name: str) -> pd.DataFrame:
    """DataFrame(session, aid, rank) -> DataFrame(session_type, labels)."""
    d = pred.sort_values(["session", "rank"], kind="stable")
    d = d[d["rank"] < TOP_N]
    d["aid_s"] = d["aid"].astype(str)
    lab = d.groupby("session", sort=False)["aid_s"].agg(" ".join)
    out = lab.reset_index()
    out["session_type"] = out["session"].astype(str) + "_" + type_name
    return out[["session_type", "aid_s"]].rename(columns={"aid_s": "labels"})


def write_submission(pred_by_type: dict[str, pd.DataFrame], path: str | Path) -> pd.DataFrame:
    sub = pd.concat([to_labels(pred_by_type[t], t) for t in TYPES], ignore_index=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    return sub


def check_submission(sub: pd.DataFrame, sample_path: str | Path | None = None,
                     test_sessions: list[int] | None = None) -> None:
    """Vérifie format, unicité et ≤ 20 aid par ligne ; compare à sample_submission.csv si fourni."""
    assert list(sub.columns) == ["session_type", "labels"], "colonnes invalides"
    assert sub["session_type"].is_unique, "session_type dupliqués"
    n_lab = sub["labels"].str.count(" ") + 1
    assert (n_lab <= TOP_N).all(), "plus de 20 aid sur une ligne"
    if sample_path is not None:
        sample = pd.read_csv(sample_path, usecols=["session_type"])
        missing = set(sample["session_type"]) - set(sub["session_type"])
        extra = set(sub["session_type"]) - set(sample["session_type"])
        assert not missing, f"{len(missing)} lignes manquantes vs sample_submission"
        assert not extra, f"{len(extra)} lignes en trop vs sample_submission"
    if test_sessions is not None:
        expected = {f"{s}_{t}" for s in test_sessions for t in TYPES}
        assert expected == set(sub["session_type"]), "sessions de test incomplètes"
