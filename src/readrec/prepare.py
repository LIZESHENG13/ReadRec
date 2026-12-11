"""Prepare the paper's Amazon 2018 data splits from downloaded source files."""

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import random
import shutil
import tempfile

from readrec.data import sha256, write_json


WINDOWS = {
    "Toys_and_Games": ("2017-01", "2018-11"),
    "Arts_Crafts_and_Sewing": ("2016-04", "2018-11"),
    "Musical_Instruments": ("2014-12", "2018-10"),
}
FIELDS = [
    "user_id", "item_asins", "item_asin", "history_item_id", "item_id",
    "history_item_title", "item_title", "history_rating", "rating",
    "history_timestamp", "timestamp",
]


def prepare_data(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Data preparation requires an empty output directory")
    start, end = WINDOWS[args.dataset]
    first, last = [
        int(datetime.strptime(date, "%Y-%m").replace(tzinfo=timezone.utc).timestamp())
        for date in (start, end)
    ]
    titles = {}
    rejected = set()
    with gzip.open(args.metadata, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            title = record.get("title")
            item = record["asin"]
            if not isinstance(title, str) or "<span id" in title:
                rejected.add(item)
                continue
            title = title.replace("&quot;", '"').replace("&amp;", "&").strip(" ").strip('"')
            # Toys retains the original preparation's whitespace convention.
            if args.dataset != "Toys_and_Games":
                title = title.replace("\t", " ").strip(" ")
            if len(title) <= 1 or len(title.split(" ")) > 20:
                rejected.add(item)
            else:
                titles[item] = title
    reviews = []
    with gzip.open(args.reviews, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            stamp = int(record["unixReviewTime"])
            item = record["asin"]
            if first <= stamp <= last and item in titles and item not in rejected:
                reviews.append((record["reviewerID"], item, record["overall"], stamp))
    while True:
        users = Counter(row[0] for row in reviews)
        items = Counter(row[1] for row in reviews)
        retained = [row for row in reviews if users[row[0]] >= 5 and items[row[1]] >= 5]
        if len(retained) == len(reviews):
            break
        reviews = retained
    if not reviews:
        raise ValueError("No interactions survive five-core filtering")
    item_order = list(dict.fromkeys(row[1] for row in reviews))
    random.Random(42).shuffle(item_order)
    item_ids = {item: index for index, item in enumerate(item_order)}
    per_user = defaultdict(list)
    for row in reviews:
        per_user[row[0]].append(row)
    examples = []
    for user, interactions in per_user.items():
        interactions.sort(key=lambda row: row[3])
        for target_index in range(1, len(interactions)):
            history = interactions[max(0, target_index - 10):target_index]
            _, target, rating, timestamp = interactions[target_index]
            examples.append([
                user, [r[1] for r in history], target,
                [item_ids[r[1]] for r in history], item_ids[target],
                [titles[r[1]] for r in history], titles[target],
                [r[2] for r in history], rating, [r[3] for r in history], timestamp,
            ])
    examples.sort(key=lambda row: row[-1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".readrec-data-", dir=args.output.parent))
    basename = f"{args.dataset}_5_{start.replace('-0', '-')}-{end.replace('-0', '-')}"
    try:
        (temporary / "info").mkdir()
        with (temporary / "info" / f"{basename}.txt").open("w", encoding="utf-8") as stream:
            for item in item_order:
                stream.write(f"{titles[item]}\t{item_ids[item]}\n")
        boundaries = (0, int(len(examples) * .8), int(len(examples) * .9), len(examples))
        for index, split in enumerate(("train", "valid", "test")):
            (temporary / split).mkdir()
            with (temporary / split / f"{basename}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                writer.writerows(examples[boundaries[index]:boundaries[index + 1]])
        write_json(temporary / "preparation.json", dict(
            dataset=args.dataset, window=[start, end], timezone="UTC", five_core=5,
            max_history=10, users=len(per_user), items=len(item_order),
            examples=len(examples), source_sha256=dict(
                reviews=sha256(args.reviews), metadata=sha256(args.metadata),
            ),
            files={str(p.relative_to(temporary)):sha256(p) for p in temporary.glob("*/*")},
        ))
        if args.output.exists():
            args.output.rmdir()
        temporary.rename(args.output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print((args.output / "preparation.json").read_text())
