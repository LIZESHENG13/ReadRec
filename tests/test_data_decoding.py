import csv
import tempfile
from pathlib import Path
import unittest

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from readrec.data import TOKENS, TitleDataset, encode_history
from readrec.decoding import CatalogConstraint, recommend_batch
from readrec.metrics import clean_title, ranking_metrics
from test_model import tiny_model


def tiny_tokenizer():
    vocabulary = {
        "[PAD]":0, "[UNK]":1, TOKENS[2]:2, TOKENS[0]:3, TOKENS[1]:4,
        '"':5, "Guitar":6, "Strings":7, "Pedal":8, "Picks":9,
        "Case":10, "Tuner":11,
    }
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
        eos_token=TOKENS[2], additional_special_tokens=[TOKENS[0], TOKENS[1]],
        padding_side="left",
    )


class DataAndDecodingTests(unittest.TestCase):
    def test_targets_are_excluded_from_generation_inputs(self):
        tokenizer = tiny_tokenizer()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["history_item_title", "item_title"])
                writer.writeheader()
                writer.writerow(dict(history_item_title="['Guitar', 'Strings']", item_title="Pedal"))
            train = TitleDataset(path, tokenizer, "music instruments")[0]
            generation = TitleDataset(path, tokenizer, "music instruments", generation=True)[0]
        self.assertNotIn("labels", generation)
        prefix = len(generation["input_ids"])
        self.assertEqual(train["input_ids"][:prefix], generation["input_ids"])
        self.assertEqual(train["labels"][:prefix], [-100] * prefix)
        self.assertEqual(train["labels"][-1], 2)
        self.assertEqual(generation["input_ids"].count(3), 4)

    def test_beam_outputs_are_catalog_titles_in_both_settings(self):
        tokenizer = tiny_tokenizer()
        titles = ["Guitar", "Strings", "Pedal", "Picks", "Case", "Tuner"]
        model = tiny_model()
        with torch.inference_mode():
            for decoding in ("B", "D"):
                result = recommend_batch(
                    model, tokenizer, [["Guitar"], ["Guitar", "Strings"]],
                    "music instruments", titles, beams=3, decoding=decoding,
                )
                self.assertEqual(len(result), 2)
                for ranking in result:
                    self.assertEqual(len(ranking), 3)
                    self.assertTrue(all(clean_title(title) in titles for title in ranking))

    def test_constraint_keeps_original_token_probabilities(self):
        tokenizer = tiny_tokenizer()
        constraint = CatalogConstraint(tokenizer, ["Guitar", "Case"], 2)
        scores = torch.randn(2, 64)
        masked = constraint(torch.tensor([[1, 4], [1, 4]]), scores)
        allowed = torch.isfinite(masked)
        torch.testing.assert_close(masked[allowed], scores.log_softmax(-1)[allowed])
        self.assertTrue(torch.isneginf(masked[~allowed]).all())

    def test_reserved_tokens_are_rejected(self):
        with self.assertRaises(ValueError):
            encode_history(tiny_tokenizer(), ["Guitar <|Thought|>"], "music instruments")

    def test_duplicate_title_uses_last_matching_rank(self):
        result = ranking_metrics([dict(target='"Guitar"', predict=["Guitar", "Case", '"Guitar"'])])
        self.assertEqual(result["Recall@5"], 1.0)
        self.assertAlmostEqual(result["NDCG@5"], .5)


if __name__ == "__main__":
    unittest.main()
