"""A Qwen2 decoder with learned readout positions."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen2ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast


class ReadRecForCausalLM(Qwen2ForCausalLM):
    """Contextualize shared readout embeddings with the preceding history.

    The prompt_embeddings.weight key retains compatibility with the research
    checkpoints. Each readout starts from the Thought token embedding and
    receives its own gradient from next-title prediction.
    """

    def __init__(self, config):
        super().__init__(config)
        count = getattr(config, "prompt_slots", 4)
        if count < 0:
            raise ValueError("prompt_slots must be nonnegative")
        self.config.prompt_slots = count
        self.config.prompt_structure = "slots"
        self.prompt_embeddings = nn.Embedding(count, config.hidden_size)
        self._init_weights(self.prompt_embeddings)

    @torch.no_grad()
    def initialize_readouts(self):
        token = self.get_input_embeddings().weight[self.config.thought_token_id]
        self.prompt_embeddings.weight.copy_(token.expand_as(self.prompt_embeddings.weight))

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None,
        past_key_values=None, inputs_embeds=None, labels=None, use_cache=None,
        output_attentions=None, output_hidden_states=None, return_dict=None,
        cache_position=None, logits_to_keep=0, **kwargs,
    ):
        # Trainer accumulates microbatch token means, matching the paper runs.
        kwargs.pop("num_items_in_batch", None)
        if input_ids is not None and inputs_embeds is None:
            marker = input_ids.eq(self.config.thought_token_id)
            if marker.any():
                counts = marker.sum(dim=1)
                if (counts != self.config.prompt_slots).any():
                    raise ValueError("Each history prefix must contain prompt_slots readouts")
                ordinal = marker.long().cumsum(dim=1)[marker] - 1
                inputs_embeds = self.get_input_embeddings()(input_ids)
                inputs_embeds[marker] = self.prompt_embeddings(ordinal).to(inputs_embeds.dtype)
                input_ids = None

        options = dict(
            input_ids=input_ids, inputs_embeds=inputs_embeds,
            attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, cache_position=cache_position,
            use_cache=use_cache, output_attentions=output_attentions,
            output_hidden_states=output_hidden_states, **kwargs,
        )
        if labels is None:
            return super().forward(
                **options, return_dict=return_dict, logits_to_keep=logits_to_keep
            )

        # Project supervised title positions to save dense history logits.
        states = self.model(**options, return_dict=True)
        targets = labels[:, 1:]
        active = targets.ne(-100)
        if not active.any():
            raise ValueError("At least one target title token is required")
        selected = states.last_hidden_state[:, :-1][active]
        logits = self.lm_head(selected).float()
        loss = F.cross_entropy(logits, targets[active])
        result = CausalLMOutputWithPast(
            loss=loss, logits=None, past_key_values=states.past_key_values,
            hidden_states=states.hidden_states, attentions=states.attentions,
        )
        return result.to_tuple() if return_dict is False else result
