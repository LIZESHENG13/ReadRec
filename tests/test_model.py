import tempfile
import unittest

import torch
from torch.nn import functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from readrec.model import ReadRecForCausalLM


def tiny_model():
    config = Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, pad_token_id=0, eos_token_id=2,
        attention_dropout=0.0, tie_word_embeddings=True,
    )
    config.prompt_slots = 4
    config.thought_token_id = 3
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return ReadRecForCausalLM(config).eval()


class ModelTests(unittest.TestCase):
    def test_sparse_loss_matches_dense_loss_and_backpropagates(self):
        model = tiny_model()
        ids = torch.tensor([[8, 9, 3, 3, 3, 3, 4, 11, 12, 2]])
        labels = ids.clone()
        labels[:, :7] = -100
        embeds = model.get_input_embeddings()(ids)
        embeds[:, 2:6] = model.prompt_embeddings.weight
        dense = Qwen2ForCausalLM.forward(model, inputs_embeds=embeds).logits
        expected = F.cross_entropy(dense[:, :-1].reshape(-1, 64), labels[:, 1:].reshape(-1))
        actual = model(input_ids=ids, labels=labels, use_cache=False).loss
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(model.prompt_embeddings.weight.grad).all())
        self.assertTrue((model.prompt_embeddings.weight.grad.norm(dim=1) > 0).all())

    def test_cached_decoding_matches_full_prefix(self):
        model = tiny_model()
        prefix = torch.tensor([[8, 9, 3, 3, 3, 3, 4]])
        with torch.inference_mode():
            cached = model(input_ids=prefix, use_cache=True)
            step = model(input_ids=torch.tensor([[11]]), past_key_values=cached.past_key_values,
                         attention_mask=torch.ones(1, 8, dtype=torch.long), use_cache=True)
            full = model(input_ids=torch.cat([prefix, torch.tensor([[11]])], dim=1), use_cache=False)
        torch.testing.assert_close(step.logits[:, -1], full.logits[:, -1], atol=2e-6, rtol=2e-5)

    def test_safetensors_round_trip_keeps_readouts(self):
        model = tiny_model()
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory, safe_serialization=True)
            restored = ReadRecForCausalLM.from_pretrained(directory)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)

    def test_wrong_readout_count_is_rejected(self):
        with self.assertRaises(ValueError):
            tiny_model()(input_ids=torch.tensor([[8, 3, 3, 4]]))


if __name__ == "__main__":
    unittest.main()
