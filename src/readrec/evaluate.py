"""Generate complete ranked titles and report the benchmark metrics."""

import json

from readrec.data import (
    DOMAINS, catalog_titles, read_rows, sha256, split_file, title_history, write_json,
)
from readrec.decoding import CatalogConstraint, recommend_batch
from readrec.metrics import clean_title, ranking_metrics
from readrec.runtime import load_checkpoint


def evaluate(args):
    source = split_file(args.data_root, args.dataset, args.split)
    catalog = split_file(args.data_root, args.dataset, "info")
    rows = read_rows(source)
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("limit must be positive")
        rows = rows[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output / f"{args.split}_{args.decoding}.jsonl"
    if prediction_path.exists():
        raise ValueError("Predictions already exist; choose a new output directory")
    model, tokenizer = load_checkpoint(args.checkpoint, args.device, args.dtype)
    titles = catalog_titles(catalog)
    available = {clean_title(title) for title in titles}
    constraint = CatalogConstraint(tokenizer, titles, 0)
    records = []
    temporary = prediction_path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for start in range(0, len(rows), args.batch_size):
            chunk = rows[start:start + args.batch_size]
            predictions = recommend_batch(
                model, tokenizer, [title_history(row) for row in chunk],
                DOMAINS[args.dataset], titles, beams=args.beams, decoding=args.decoding,
                constraint=constraint,
            )
            for index, (row, predicted) in enumerate(zip(chunk, predictions), start):
                if not all(clean_title(title) in available for title in predicted):
                    raise RuntimeError("A generated title is absent from the catalog")
                record = dict(row_index=index, target=f'"{row["item_title"]}"', predict=predicted)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                records.append(record)
            print(json.dumps(dict(completed=len(records), total=len(rows))), flush=True)
    temporary.replace(prediction_path)
    report = dict(
        dataset=args.dataset, split=args.split, decoding=args.decoding,
        beams=args.beams, checkpoint=args.checkpoint, complete=args.limit is None,
        full_catalog=True, csv_sha256=sha256(source), catalog_sha256=sha256(catalog),
        metrics=ranking_metrics(records, cutoffs=tuple(k for k in (1, 5, 10) if k <= args.beams)),
    )
    write_json(args.output / f"{args.split}_{args.decoding}.metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)
