"""Read chronologically prepared examples and build the paper's title prompt."""

import ast
import csv
import hashlib
import json
from pathlib import Path

from torch.utils.data import Dataset


TOKENS = ("<|Thought|>", "<|StartPredict|>", "<|EndPredict|>")
DOMAINS = {
    "Toys_and_Games": "toys and games",
    "Arts_Crafts_and_Sewing": "arts products",
    "Musical_Instruments": "music instruments",
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def split_file(root, dataset, split):
    files = sorted((Path(root) / dataset / split).glob("*.txt" if split == "info" else "*.csv"))
    if len(files) != 1:
        raise ValueError(f"Expected one {split} file under {Path(root) / dataset}, found {len(files)}")
    return files[0]


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    if not records:
        raise ValueError(f"No examples in {path}")
    return records


def title_history(row):
    titles = ast.literal_eval(row["history_item_title"])
    if not isinstance(titles, list) or not titles or not all(isinstance(t, str) for t in titles):
        raise ValueError("history_item_title must encode a nonempty list of strings")
    return titles


def prompt_parts(titles, category):
    # Preserve wording and whitespace, including the original prompt's spelling.
    instruction = (
        "Below is an instruction that describes a task, paired with an input that "
        "provides further context. Write a response that appropriately completes "
        "the request. \n\n### Instruction: \n"
        f"Given a list of {category} the user recetenly enjoy, please write a new "
        f"{category} that the user may bought\n"
    )
    quoted = ", ".join(f'"{title}"' for title in titles)
    history = (
        f"### User Input: \nThe user has palyed the following {category}s before: "
        f"{quoted}.\n"
    )
    return instruction, history, "### Response: \n"


def encode_text(tokenizer, text, *, bos=False):
    ids = tokenizer.encode(text, add_special_tokens=False)
    while ids and ids[0] == tokenizer.bos_token_id:
        ids = ids[1:]
    while ids and ids[-1] == tokenizer.eos_token_id:
        ids = ids[:-1]
    if bos and tokenizer.bos_token_id is not None:
        ids.insert(0, tokenizer.bos_token_id)
    return ids


def encode_history(tokenizer, titles, category, readouts=4):
    if readouts < 0 or not titles:
        raise ValueError("A nonempty history and nonnegative readout count are required")
    if any(token in title for title in titles for token in TOKENS):
        raise ValueError("Item titles must not contain reserved readout or prediction tokens")
    instruction, history, response = prompt_parts(titles, category)
    ids = encode_text(tokenizer, instruction, bos=True)
    ids += encode_text(tokenizer, history) + encode_text(tokenizer, response)
    ids += [tokenizer.convert_tokens_to_ids(TOKENS[0])] * readouts
    ids += [tokenizer.convert_tokens_to_ids(TOKENS[1])]
    return ids


def catalog_titles(path):
    with Path(path).open(encoding="utf-8") as stream:
        titles = [line.rstrip("\n").split("\t", 1)[0].strip(" ") for line in stream if line.strip()]
    if not titles:
        raise ValueError("The catalog must contain titles")
    return titles


class TitleDataset(Dataset):
    def __init__(self, path, tokenizer, category, readouts=4, *, generation=False, limit=None):
        self.rows = read_rows(path)
        if limit is not None:
            if limit < 1:
                raise ValueError("limit must be positive")
            self.rows = self.rows[:limit]
        self.samples = []
        for row in self.rows:
            ids = encode_history(tokenizer, title_history(row), category, readouts)
            sample = dict(input_ids=ids, attention_mask=[1] * len(ids))
            if not generation:
                target = encode_text(tokenizer, f'"{row["item_title"]}"')
                target.append(tokenizer.convert_tokens_to_ids(TOKENS[2]))
                sample = dict(
                    input_ids=ids + target, attention_mask=[1] * (len(ids) + len(target)),
                    labels=[-100] * len(ids) + target,
                )
            self.samples.append(sample)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]
