"""Reproducible experiments for extracting the buyer's highest offered price."""
import argparse
import json
from pathlib import Path

import numpy as np

from lexical_rank import fit_and_score
from solve import best_prices, fit_thresholds
from .baseline import baseline_records, mine_oof, run_baseline
from .data import read_json, read_splits, row_hash, training_generator, write_json
from .roles import annotation_queue, read_reviewed


def mine(splits, output, folds, limit, strong):
    calibration = splits["cal"]
    rows = splits["fit"]
    out_of_fold = {}

    def record(index, fitting, held):
        if strong:
            from .baseline import batch_baseline
            _, estimates = batch_baseline(fitting, calibration, held)
        else:
            lexical = fit_and_score(fitting, calibration, held)
            spans, confidence = best_prices(calibration, lexical["val"], None, 0)
            cuts = fit_thresholds(np.array([r["vertical"] for r in calibration]),
                                  np.array([r["target"] for r in calibration]), spans, confidence)
            spans, confidence = best_prices(held, lexical["test"], None, 0)
            estimates = baseline_records(held, spans, confidence, cuts)
        out_of_fold.update(zip(map(row_hash, held), estimates, strict=True))
        print(f"mining: fold {index + 1}/{folds}", flush=True)

    mine_oof(splits, folds, record)
    records = [out_of_fold[row_hash(row)] for row in rows]
    selected = annotation_queue(rows, records, training_generator(rows), limit)
    write_json(output, selected)
    print(f"queued {len(selected)} fitting dialogues for review", flush=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--deployment", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("baseline", "mine", "sparse", "trees", "retrieval", "encoder", "llm", "teacher", "evaluate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--output", type=Path, required=True)
        if name == "mine":
            cmd.add_argument("--folds", type=int, default=3)
            cmd.add_argument("--limit", type=int, default=1500)
            cmd.add_argument("--strong", action="store_true")
        if name == "teacher":
            cmd.add_argument("--queue", type=Path, required=True)
            cmd.add_argument("--reviewed", type=Path, required=True)
            cmd.add_argument("--audit-report", type=Path, required=True)
            cmd.add_argument("--model", default="Qwen/Qwen3-14B")
            cmd.add_argument("--revision")
            cmd.add_argument("--device", default="cuda")
            cmd.add_argument("--threads", type=int, default=4)
            cmd.add_argument("--length", type=int, default=768)
            cmd.add_argument("--batch-size", type=int, default=4)
            cmd.add_argument("--limit", type=int, default=5000)
            cmd.add_argument("--confidence", type=float, default=0.55)
            cmd.add_argument("--audit-limit", type=int)
            cmd.add_argument("--bf16", action="store_true")
            cmd.add_argument("--quantize", action="store_true")
        if name == "evaluate":
            cmd.add_argument("--baseline", type=Path, required=True)
            cmd.add_argument("--expert", action="append", required=True, metavar="NAME=FILE")
            cmd.add_argument("--report", type=Path, required=True)
            cmd.add_argument("--locked-report", type=Path)
        if name in ("encoder", "llm"):
            cmd.add_argument("--annotations", type=Path, action="append", default=[])
            cmd.add_argument("--model", default="ai-forever/ruRoberta-large" if name == "encoder" else "Qwen/Qwen3-14B")
            cmd.add_argument("--revision")
            cmd.add_argument("--device", default="cuda")
            cmd.add_argument("--threads", type=int, default=4)
            cmd.add_argument("--batch-size", type=int, default=8 if name == "encoder" else 1)
            cmd.add_argument("--accumulation", type=int, default=4 if name == "encoder" else 16)
            cmd.add_argument("--length", type=int, default=384 if name == "encoder" else 1536)
            cmd.add_argument("--epochs", type=int, default=2)
            cmd.add_argument("--lr", type=float, default=2e-5 if name == "encoder" else 1e-4)
            cmd.add_argument("--seed", type=int, default=812)
            cmd.add_argument("--synthetic-pairs", type=int, default=300)
            cmd.add_argument("--train-limit", type=int)
            cmd.add_argument("--checkpoint", type=Path)
            if name == "encoder":
                cmd.add_argument("--init-checkpoint", type=Path)
                cmd.add_argument("--bf16", action="store_true")
                cmd.add_argument("--training-queue", type=Path)
                cmd.add_argument("--train-last-layers", type=int)
                cmd.add_argument("--score-focus", action="store_true")
                cmd.add_argument("--score-only", action="store_true")
                cmd.add_argument("--screen-baseline", type=Path)
                cmd.add_argument("--screen-limit", type=int, default=128)
                cmd.add_argument("--focus", action="append", default=[],
                                 choices=("Goods", "Transport", "Realty", "Services"))
        if name == "llm":
            cmd.add_argument("--actions-per-chunk", type=int, default=32)
            cmd.add_argument("--quantize", action="store_true")
            cmd.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.command in ("encoder", "llm"):
        if min(args.batch_size, args.accumulation, args.epochs, args.threads) < 1:
            parser.error("batch size, accumulation, epochs, and threads must be positive")
        if args.length < 64 or args.synthetic_pairs < 0:
            parser.error("length must be at least 64 and augmentation count must be nonnegative")
    if args.command == "encoder" and args.screen_limit < 1:
        parser.error("--screen-limit must be positive")
    if args.command == "encoder" and args.score_only and args.init_checkpoint is None:
        parser.error("--score-only requires --init-checkpoint")
    if args.command == "encoder" and args.score_focus and not args.focus:
        parser.error("--score-focus requires at least one --focus vertical")
    if args.command == "llm" and args.actions_per_chunk < 1:
        parser.error("actions per chunk must be positive")
    if args.deployment and args.command in ("mine", "teacher"):
        parser.error("mining and reviewing are available only on the experimental fitting partition")
    if args.command == "evaluate" and bool(args.locked_report) != args.deployment:
        parser.error("--deployment and --locked-report must be used together")
    return args


def main():
    args = cli()
    splits = read_splits(args.archive, args.data_dir, args.deployment)
    print({name: len(rows) for name, rows in splits.items()}, flush=True)
    if args.command == "mine":
        mine(splits, args.output, args.folds, args.limit, args.strong)
        return
    if args.command == "teacher":
        from .teacher import run_teacher
        queue, reviewed = read_json(args.queue), read_json(args.reviewed)
        allowed = {row_hash(row) for row in splits["fit"]}
        if any(record["row_key"] not in allowed for record in queue):
            raise ValueError("Teacher queue contains a dialogue outside the fitting partition")
        read_reviewed(reviewed, splits["fit"])
        labels, report = run_teacher(queue, reviewed, args)
        write_json(args.output, labels)
        write_json(args.audit_report, report)
        print(json.dumps(report, ensure_ascii=False))
        return
    if args.command == "evaluate":
        from .ensemble import evaluate
        experts = {}
        for spec in args.expert:
            name, sep, path = spec.partition("=")
            if not name or not sep or not path or name in experts or (name.startswith("stack") or name in {"baseline", "ensemble"}):
                raise ValueError(f"Expected a unique NAME=FILE expert, got {spec!r}")
            scores = read_json(path)
            experts[name] = scores[name] if name in scores else scores
        locked = read_json(args.locked_report) if args.locked_report else None
        if locked and list(experts) != locked.get("experts"):
            raise ValueError("Deployment experts must match the locked evaluation report and order")
        report = evaluate(splits, read_json(args.baseline), experts, args.output, args.report, locked)
        print(json.dumps({k: {
            "f1": v["models"]["ensemble"]["macro_f1"], "delta": v["delta_against_baseline"],
        } for k, v in report["evaluation"].items()}, indent=2))
        return
    if args.command == "baseline":
        result = run_baseline(splits)
    elif args.command == "sparse":
        from .sparse import run_sparse
        result = run_sparse(splits)
    elif args.command == "trees":
        from .trees import run_trees
        result = run_trees(splits)
    elif args.command == "retrieval":
        from .retrieval import run_retrieval
        result = run_retrieval(splits)
    else:
        annotations = [record for path in args.annotations for record in read_json(path)]
        reviewed = read_reviewed(annotations, splits["fit"])
        if args.command == "encoder":
            from .encoder import run_encoder
            result = run_encoder(splits, reviewed, args)
        else:
            from .llm import run_llm
            result = run_llm(splits, reviewed, args)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
