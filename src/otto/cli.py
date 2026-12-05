"""Interface en ligne de commande : python -m otto.cli <prepare|validate|tune|predict>."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import Config
from .data import jsonl_to_parquet


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="otto", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("prepare", help="convertit train.jsonl / test.jsonl en parquet")
    a.add_argument("--raw-dir", default="data/raw")
    a.add_argument("--parquet-dir", default="data/parquet")

    def add_common(sp):
        sp.add_argument("--parquet-dir", default="data/parquet")
        sp.add_argument("--train-every", type=int, default=None,
                        help="garde 1 session de train sur k (ex. 4) pour accélérer")
        sp.add_argument("--covis-max-events", type=int, default=None)
        sp.add_argument("--covis-max-rows", type=int, default=None)
        sp.add_argument("--chunk-sessions", type=int, default=None)
        sp.add_argument("--covis-chunk-sessions", type=int, default=None)
        sp.add_argument("--extra-sources", default=None,
                        help="sources de candidats supplémentaires, séparées par des virgules : "
                             "next,browse_n,i2v (défaut) ; 'none' = version 0.3")
        sp.add_argument("--i2v-epochs", type=int, default=None)
        sp.add_argument("--cache-dir", default=None,
                        help="dossier de cache (graphes, candidats) : réexécutions beaucoup plus rapides")
        sp.add_argument("--weights", default=None,
                        help="fichier de poids produit par `tune` (sinon poids par défaut de scoring.py)")

    v = sub.add_parser("validate", help="validation locale avec ablation")
    add_common(v)
    v.add_argument("--reports-dir", default="reports")
    v.add_argument("--val-sessions", type=int, default=None)
    v.add_argument("--val-days", type=int, default=None)

    t = sub.add_parser("tune", help="règle les poids du mélange (réglage / contrôle sur sessions disjointes)")
    t.add_argument("--cache-dir", required=True, help="le même que pour `validate`")
    t.add_argument("--out", default="reports/weights.json")

    r = sub.add_parser("predict", help="génère submission.csv")
    add_common(r)
    r.add_argument("--out", default="submission.csv")
    r.add_argument("--sample-submission", default=None)

    args = p.parse_args(argv)
    cfg = Config()
    for name in ("train_every", "covis_max_events", "covis_max_rows", "chunk_sessions",
                 "covis_chunk_sessions", "val_sessions", "val_days"):
        if getattr(args, name, None) is not None:
            setattr(cfg, name, getattr(args, name))

    if getattr(args, "extra_sources", None) is not None:
        cfg.extra_sources = () if args.extra_sources == "none" else tuple(x.strip() for x in args.extra_sources.split(","))
    if getattr(args, "i2v_epochs", None) is not None:
        cfg.i2v_epochs = args.i2v_epochs

    if args.cmd == "prepare":
        raw, out = Path(args.raw_dir), Path(args.parquet_dir)
        for name in ("train", "test"):
            if not (raw / f"{name}.jsonl").exists():
                raise SystemExit(f"Fichier introuvable : {raw / f'{name}.jsonl'} (vérifiez --raw-dir)")
            print(f"Conversion de {name}.jsonl ...")
            n = jsonl_to_parquet(raw / f"{name}.jsonl", out / name)
            print(f"  {n:,} sessions")
    elif args.cmd == "validate":
        from .pipeline import run_validation
        run_validation(args.parquet_dir, args.reports_dir, cfg, args.cache_dir, args.weights)
    elif args.cmd == "tune":
        from .tune import run_tune
        run_tune(args.cache_dir, args.out, cfg)
    elif args.cmd == "predict":
        from .pipeline import run_prediction
        run_prediction(args.parquet_dir, args.out, cfg, args.sample_submission, args.cache_dir, args.weights)


if __name__ == "__main__":
    main()
