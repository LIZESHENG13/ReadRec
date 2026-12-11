import argparse
import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from readrec.prepare import prepare_data


class PreparationTests(unittest.TestCase):
    def test_domain_whitespace_and_chronological_splits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metadata = root / "metadata.json.gz"
            reviews = root / "reviews.json.gz"
            with gzip.open(metadata, "wt") as stream:
                for item in range(5):
                    stream.write(json.dumps(dict(asin=str(item), title=f'"Title {item} "')) + "\n")
            with gzip.open(reviews, "wt") as stream:
                for user in range(5):
                    for item in range(5):
                        stream.write(json.dumps(dict(
                            reviewerID=str(user), asin=str(item), overall=5.0,
                            unixReviewTime=1483228800 + 10 * user + item,
                        )) + "\n")
            for domain in ("Toys_and_Games", "Arts_Crafts_and_Sewing"):
                output = root / domain
                prepare_data(argparse.Namespace(
                    dataset=domain, metadata=metadata, reviews=reviews, output=output,
                ))
                manifest = json.loads((output / "preparation.json").read_text())
                self.assertEqual(manifest["examples"], 20)
                self.assertEqual(manifest["users"], 5)
                times = []
                for split, count in (("train", 16), ("valid", 2), ("test", 2)):
                    path = next((output / split).glob("*.csv"))
                    with path.open(newline="") as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual(len(rows), count)
                    times.extend(int(row["timestamp"]) for row in rows)
                    self.assertEqual(rows[0]["item_title"].endswith(" "), domain == "Toys_and_Games")
                self.assertEqual(times, sorted(times))


if __name__ == "__main__":
    unittest.main()
