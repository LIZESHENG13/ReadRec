"""Title-based Recall and NDCG with the paper's duplicate-match convention."""

import math


def clean_title(title):
    return str(title).strip(" \n").strip('"').strip(" ")


def ranking_metrics(records, cutoffs=(5, 10)):
    if not records:
        raise ValueError("Cannot evaluate an empty prediction set")
    ranks = []
    for record in records:
        target = clean_title(record["target"])
        matches = [i for i, title in enumerate(record["predict"]) if clean_title(title) == target]
        ranks.append(matches[-1] if matches else math.inf)
    result = {"samples": len(records)}
    for k in cutoffs:
        result[f"Recall@{k}"] = sum(r < k for r in ranks) / len(ranks)
        result[f"NDCG@{k}"] = sum(1 / math.log2(r + 2) for r in ranks if r < k) / len(ranks)
    return result
