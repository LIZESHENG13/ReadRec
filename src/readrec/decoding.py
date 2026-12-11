"""Full-catalog title constraints with the B and D scoring settings."""

import torch
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

from readrec.data import TOKENS, encode_history


class CatalogConstraint(LogitsProcessor):
    def __init__(self, tokenizer, titles, prefix_width):
        self.prefix_width = prefix_width
        self.end = tokenizer.convert_tokens_to_ids(TOKENS[2])
        self.next_tokens = {}
        self.max_length = 0
        for title in titles:
            tokens = tokenizer.encode(f'"{title}"', add_special_tokens=False) + [self.end]
            self.max_length = max(self.max_length, len(tokens))
            for length, token in enumerate(tokens):
                self.next_tokens.setdefault(tuple(tokens[:length]), set()).add(token)
        self.next_tokens = {key: sorted(value) for key, value in self.next_tokens.items()}

    def __call__(self, input_ids, scores):
        log_probs = scores.log_softmax(dim=-1)
        allowed = torch.full_like(log_probs, -float("inf"))
        prefixes = input_ids[:, self.prefix_width:].tolist()
        rows, columns = [], []
        for row, prefix in enumerate(prefixes):
            tokens = [self.end] if self.end in prefix else self.next_tokens.get(tuple(prefix), [])
            if not tokens:
                raise RuntimeError(f"Generated prefix left the catalog trie: {prefix}")
            rows.extend([row] * len(tokens))
            columns.extend(tokens)
        allowed[rows, columns] = 0
        return log_probs + allowed


@torch.inference_mode()
def recommend_batch(model, tokenizer, histories, category, titles, *, beams=10, decoding="D",
                    constraint=None):
    if decoding not in ("B", "D") or not 1 <= beams <= len(set(titles)):
        raise ValueError("Choose B or D and a beam count no larger than the catalog")
    prefixes = [
        encode_history(tokenizer, history, category, model.config.prompt_slots)
        for history in histories
    ]
    batch = tokenizer.pad(
        [dict(input_ids=ids, attention_mask=[1] * len(ids)) for ids in prefixes],
        padding=True, return_tensors="pt",
    ).to(model.device)
    width = batch["input_ids"].shape[1]
    if constraint is None:
        constraint = CatalogConstraint(tokenizer, titles, width)
    constraint.prefix_width = width

    config = GenerationConfig(
        num_beams=beams, num_return_sequences=beams, do_sample=False,
        length_penalty=1.0 if decoding == "B" else 0.0,
        max_new_tokens=constraint.max_length,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=constraint.end,
        use_cache=True, renormalize_logits=False,
    )
    sequences = model.generate(
        **batch, generation_config=config,
        logits_processor=LogitsProcessorList([constraint]),
    )
    predictions = []
    for tokens in sequences[:, width:].tolist():
        if constraint.end not in tokens:
            raise RuntimeError("Catalog decoding reached its token budget before termination")
        predictions.append(tokenizer.decode(tokens[:tokens.index(constraint.end)], skip_special_tokens=True))
    return [predictions[i:i + beams] for i in range(0, len(predictions), beams)]
