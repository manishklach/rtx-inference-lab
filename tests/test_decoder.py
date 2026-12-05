"""Offline model regression with seeded tiny GPT-2 weights."""
import sys
import unittest
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import generate


class Decoder(unittest.TestCase):
    @torch.inference_mode()
    def test_batched_greedy_tokens_match_reference(self):
        torch.manual_seed(14)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=97, n_positions=32,
                                           n_embd=32, n_layer=2, n_head=4)).eval()
        prompts = torch.randint(97, (3, 7))
        ids = prompts
        for _ in range(5):
            token = model(ids, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, token], dim=1)
        for cached in (False, True):
            with self.subTest(cached=cached):
                torch.testing.assert_close(generate(model, prompts, 5, cached), ids[:, -5:])
