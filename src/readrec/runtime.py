"""Load model weights with the vocabulary and readout parameters intact."""

import torch
from transformers import AutoTokenizer

from readrec.model import ReadRecForCausalLM


def load_checkpoint(checkpoint, device="cuda", dtype="bfloat16"):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    tokenizer.padding_side = "left"
    model = ReadRecForCausalLM.from_pretrained(
        checkpoint, torch_dtype=getattr(torch, dtype), attn_implementation="sdpa",
    ).to(device).eval()
    if model.config.vocab_size != len(tokenizer):
        raise ValueError("Checkpoint and tokenizer vocabulary sizes differ")
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = model.config.eos_token_id
    return model, tokenizer
