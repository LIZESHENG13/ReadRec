"""Training, evaluation, and data preparation entry points."""

import argparse
import json
from pathlib import Path

from readrec.data import DOMAINS


def main(argv=None):
    parser = argparse.ArgumentParser(prog="readrec", description="Latent Readouts for LLM-Based Recommendation")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train with validation loss selection")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--data-root", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--dataset", choices=DOMAINS)
    train.add_argument("--base-model", help="Override the backbone with a local directory or Hub model")
    train.add_argument("--limit", type=int, help="Limit examples for an installation check")
    train.add_argument("--max-steps", type=int, default=-1)

    evaluate = commands.add_parser("evaluate", help="Decode a complete split over its catalog")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--data-root", type=Path, required=True)
    evaluate.add_argument("--dataset", choices=DOMAINS, required=True)
    evaluate.add_argument("--split", choices=("valid", "test"), default="test")
    evaluate.add_argument("--decoding", choices=("B", "D"), default="D")
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--beams", type=int, default=10)
    evaluate.add_argument("--batch-size", type=int, default=8)
    evaluate.add_argument("--limit", type=int)
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")

    prepare = commands.add_parser("prepare-data", help="Build the Amazon 2018 chronological splits")
    prepare.add_argument("--dataset", choices=DOMAINS, required=True)
    prepare.add_argument("--reviews", type=Path, required=True)
    prepare.add_argument("--metadata", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)

    recommend = commands.add_parser("recommend", help="Rank catalog titles for one history")
    recommend.add_argument("--checkpoint", required=True)
    recommend.add_argument("--catalog", type=Path, required=True)
    recommend.add_argument("--history", type=Path, required=True, help="JSON list of item titles")
    recommend.add_argument("--dataset", choices=DOMAINS, required=True)
    recommend.add_argument("--decoding", choices=("B", "D"), default="D")
    recommend.add_argument("--beams", type=int, default=10)
    recommend.add_argument("--device", default="cuda")
    recommend.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")

    args = parser.parse_args(argv)
    if args.command == "train":
        from readrec.train import train
        train(args)
    elif args.command == "evaluate":
        from readrec.evaluate import evaluate as run_evaluation
        run_evaluation(args)
    elif args.command == "prepare-data":
        from readrec.prepare import prepare_data
        prepare_data(args)
    else:
        from readrec.data import catalog_titles
        from readrec.decoding import recommend_batch
        from readrec.runtime import load_checkpoint
        history = json.loads(args.history.read_text())
        if not isinstance(history, list) or not all(isinstance(t, str) for t in history):
            raise ValueError("history must be a JSON list of title strings")
        model, tokenizer = load_checkpoint(args.checkpoint, args.device, args.dtype)
        result = recommend_batch(
            model, tokenizer, [history], DOMAINS[args.dataset], catalog_titles(args.catalog),
            beams=args.beams, decoding=args.decoding,
        )
        print(json.dumps(result[0], ensure_ascii=False, indent=2))
