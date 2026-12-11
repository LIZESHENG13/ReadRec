# Data preparation

The input is the Amazon Review Data 2018 category 5-core archive and its metadata.
Download links are listed on
https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/.

| Dataset directory | Inclusive start | Inclusive end | Train | Validation | Test | Items |
|---|---|---|---:|---:|---:|---:|
| Toys_and_Games | 2017-01-01 | 2018-11-01 | 53,898 | 6,737 | 6,738 | 6,299 |
| Arts_Crafts_and_Sewing | 2016-04-01 | 2018-11-01 | 70,117 | 8,765 | 8,765 | 6,435 |
| Musical_Instruments | 2014-12-01 | 2018-10-01 | 70,168 | 8,771 | 8,771 | 5,253 |

Dates are interpreted in UTC. The windows, including the first-day end
boundaries, match the experiment inputs.

Titles are cleaned by replacing HTML quote and ampersand entities and trimming
outer spaces followed by outer quotes. Toys preserves this original title
whitespace convention. Arts and Instruments additionally replace tabs with
spaces and trim any spaces left inside the outer quotes, matching their
archived preparation. Missing titles, titles containing the HTML span marker,
titles with at most one character, and titles over twenty space-separated words
are excluded. Iterative five-core filtering is then applied inside the window.

Interactions are sorted within each user. Each interaction after the first gives
one example with up to ten preceding interactions. Examples are sorted globally
by target timestamp and split at floor(0.8 n) and floor(0.9 n).
Item order is shuffled with seed 42 for assigning catalog IDs.

The model reads the titles. CSV files retain IDs, ratings, and timestamps for
auditing and conventional recommendation comparisons.

The expected output layout is

    data/Arts_Crafts_and_Sewing/
      train/*.csv
      valid/*.csv
      test/*.csv
      info/*.txt
      preparation.json

The catalog is a tab-separated file with title and numeric item ID.
CSV histories use Python list literals, parsed with ast.literal_eval.
See ../results/data_manifest.json for the hashes of the actual experiment files.
