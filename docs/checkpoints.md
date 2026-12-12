# Checkpoints

The release format contains the complete fine-tuned Qwen2.5-1.5B decoder
and four independently learned readout embeddings. The vocabulary includes
Thought, StartPredict, and EndPredict special tokens.
ReadRec-B and ReadRec-D load the same model and use different beam scoring.

## Download and load

The public model IDs are

    LiZesheng/ReadRec-Qwen2.5-1.5B-Toys
    LiZesheng/ReadRec-Qwen2.5-1.5B-Arts
    LiZesheng/ReadRec-Qwen2.5-1.5B-Instruments

The package downloads a checkpoint when given its model ID.

    from readrec.runtime import load_checkpoint
    model, tokenizer = load_checkpoint("LiZesheng/ReadRec-Qwen2.5-1.5B-Arts")

To download the complete folder explicitly, use

    hf download LiZesheng/ReadRec-Qwen2.5-1.5B-Arts \
      --local-dir checkpoints/ReadRec-Qwen2.5-1.5B-Arts

All release files have been checked against their published SHA-256 values.
The checkpoint manifest records the immutable Hub commit for each model.

## File format

Each model folder contains

    config.json
    generation_config.json
    model.py
    model-00001-of-00002.safetensors
    model-00002-of-00002.safetensors
    model.safetensors.index.json
    tokenizer.json
    tokenizer_config.json
    special_tokens_map.json
    vocab.json
    merges.txt
    README.md
    provenance.json
    checksums.json
    LICENSE

The package loader is

    from readrec.runtime import load_checkpoint
    model, tokenizer = load_checkpoint("/path/to/checkpoint")

The included model.py and auto_map also support Hugging Face's custom-model
loader. Review the included source before enabling trust_remote_code.

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        "/path/to/checkpoint", trust_remote_code=True, torch_dtype="auto"
    )

Export an archived, validation-selected research checkpoint with

    python scripts/export_checkpoint.py \
      --source /path/to/checkpoint-1096 \
      --output /path/to/ReadRec-Qwen2.5-1.5B-Arts

The exporter compares all tensor keys and values with the source checkpoint.
It writes shards below 1.8 GB, tokenizer assets, a portable model class,
validation-selection provenance, and SHA-256 checksums.
The optimizer state and local training arguments are omitted from model exports.

The exported models are fine-tuned next-item recommenders. Their catalog and
prompt must match the relevant domain. The main runs fine-tune the complete
decoder, so the readout embeddings alone are insufficient to reproduce them.
