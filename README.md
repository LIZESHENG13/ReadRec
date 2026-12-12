# ReadRec

**Latent Readouts for LLM-Based Recommendation**

ReadRec adds four learned readout positions after a user's interaction history.
Causal attention turns these shared starting embeddings into states that depend
on the user's history. A single decoder then generates catalog item titles.

The released model uses Qwen2.5-1.5B with four independent tail readouts.
The readouts add 6,144 parameters. The backbone and readouts are fine-tuned
jointly using the next title as the target.

## Install

Use Python 3.11 or later and install a PyTorch build appropriate for your machine.

    git clone https://github.com/LIZESHENG13/ReadRec.git
    cd ReadRec
    python -m pip install -e .

The package pins Transformers 4.53.3, the version used for the experiments.
The recorded experiments used PyTorch 2.14.0+cu130 on A800 GPUs.

## Pretrained checkpoints

The complete fine-tuned decoder and four readouts are available for each domain.
ReadRec-B and ReadRec-D share the same checkpoint.

| Dataset | Hugging Face model |
|---|---|
| Toys | [ReadRec-Qwen2.5-1.5B-Toys](https://huggingface.co/LiZesheng/ReadRec-Qwen2.5-1.5B-Toys) |
| Arts | [ReadRec-Qwen2.5-1.5B-Arts](https://huggingface.co/LiZesheng/ReadRec-Qwen2.5-1.5B-Arts) |
| Instruments | [ReadRec-Qwen2.5-1.5B-Instruments](https://huggingface.co/LiZesheng/ReadRec-Qwen2.5-1.5B-Instruments) |

Pass a model ID directly to the evaluation or recommendation command, for example

    readrec evaluate \
      --checkpoint LiZesheng/ReadRec-Qwen2.5-1.5B-Arts \
      --data-root data \
      --dataset Arts_Crafts_and_Sewing \
      --split test --decoding D \
      --output runs/arts-pretrained/evaluation

## Prepare the data

The paper evaluates Amazon Reviews 2018 Toys and Games, Arts Crafts and Sewing,
and Musical Instruments. Download the category's 5-core reviews and metadata
from the [dataset website](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/).
Then run, for example,

    readrec prepare-data \
      --dataset Arts_Crafts_and_Sewing \
      --reviews /path/to/Arts_Crafts_and_Sewing_5.json.gz \
      --metadata /path/to/meta_Arts_Crafts_and_Sewing.json.gz \
      --output data/Arts_Crafts_and_Sewing

The preparation command filters titles, applies iterative five-core filtering,
builds histories of up to ten items, and divides examples chronologically.
See [the data protocol](docs/data.md) for the exact windows and file hashes.

## Train

    CUDA_VISIBLE_DEVICES=0 readrec train \
      --config configs/arts.toml \
      --data-root data \
      --output runs/arts

The default protocol uses full-parameter BF16 tuning, microbatch 2, an effective
batch of 128, AdamW at 3e-4, 20 warmup steps, and up to three epochs.
The checkpoint is selected using validation title cross-entropy with patience one.
The selected checkpoint is available through runs/arts/best.

The loss averages supervised title tokens within each microbatch and
accumulates those means with equal weights. Keep micro_batch=2 to reproduce
the reported optimization protocol.

## Evaluate

    CUDA_VISIBLE_DEVICES=0 readrec evaluate \
      --checkpoint runs/arts/best \
      --data-root data \
      --dataset Arts_Crafts_and_Sewing \
      --split test --decoding D \
      --output runs/arts/evaluation

Beam search uses the full catalog with ten beams. Set --decoding B for ordinary
length-normalized beam scoring or --decoding D for the unnormalized setting
used by the paper's D comparisons. Both settings use the same trained model.
The evaluator writes predictions, metrics, and data fingerprints.

## Recommend for one history

Save a JSON list of historical titles in history.json, then run

    readrec recommend \
      --checkpoint /path/to/released/checkpoint \
      --catalog data/Musical_Instruments/info/Musical_Instruments_5_2014-12-2018-10.txt \
      --dataset Musical_Instruments \
      --history history.json --decoding D

Use titles from the relevant category and its catalog.

## Results

Complete test splits, Qwen2.5-1.5B, four independent readouts.

| Dataset | Model | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
|---|---|---:|---:|---:|---:|
| Toys | ReadRec-B | 0.0862 | 0.0647 | 0.1088 | 0.0720 |
| Toys | ReadRec-D | 0.0947 | 0.0714 | 0.1181 | 0.0791 |
| Arts | ReadRec-B | 0.1159 | 0.1000 | 0.1434 | 0.1089 |
| Arts | ReadRec-D | 0.1250 | 0.1061 | 0.1450 | 0.1126 |
| Instruments | ReadRec-B | 0.1051 | 0.0906 | 0.1250 | 0.0970 |
| Instruments | ReadRec-D | 0.1072 | 0.0924 | 0.1268 | 0.0987 |

[The result files](results/) record unrounded scores and prediction hashes.
See [the checkpoint guide](docs/checkpoints.md) for the model format and loading.
The tensor hashes and validation-selection records of the three published
checkpoints are in results/checkpoints.json.

## Structure

    configs/              Per-domain training settings
    src/readrec/
      model.py            Readout embeddings and title loss
      data.py             Prompt construction and dataset loading
      prepare.py          Amazon 2018 preparation
      train.py            Validation-selected fine-tuning
      decoding.py         Full-catalog constrained beam search
      evaluate.py         Predictions and metrics
    scripts/              Checkpoint export
    tests/                Small CPU regression checks
    results/              Reported scores and data fingerprints

Run the CPU checks with

    python -m unittest discover -s tests -v

## License and acknowledgments

The release code is licensed under Apache-2.0 and implements ReadRec directly
on Transformers. Qwen2.5-1.5B is also distributed under Apache-2.0.
The title-prompt and evaluation protocol follows
[IntuRec](https://github.com/Ten-Mao/IntuRec).
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution.
