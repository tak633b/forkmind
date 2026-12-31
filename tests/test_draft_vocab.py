#!/usr/bin/env python3
"""Unit tests for Draft Vocabulary Pruning candidate token_ids mapping."""
import sys
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dflash_mlx import CandidateSelector, DFlashConfig
from omlx_kernels.vocabulary import _SELECTION_MAX_VOCAB_SHARE


class TestDraftVocabSelector(unittest.TestCase):
    def _make_selector(self, vocab_size: int = 64, top_k: int = 4) -> CandidateSelector:
        cfg = DFlashConfig(
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=32,
            vocab_size=vocab_size,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            max_position_embeddings=128,
            block_size=4,
            target_layer_ids=(0,),
            num_target_layers=1,
            mask_token_id=0,
            selector_rank=8,
            selector_top_k=top_k,
        )
        return CandidateSelector(cfg)

    def test_selection_max_vocab_share_threshold(self):
        self.assertGreaterEqual(_SELECTION_MAX_VOCAB_SHARE, 0.82)

    def test_select_with_token_ids_matches_full_vocab_greedy(self):
        rng = np.random.default_rng(7)
        vocab_size = 64
        top_k = 4
        seq_len = 4
        selector = self._make_selector(vocab_size=vocab_size, top_k=top_k)

        hidden = mx.array(rng.normal(size=(1, seq_len, 16)).astype(np.float32))
        anchor_ids = mx.array([5], dtype=mx.int32)
        logits_np = rng.normal(size=(1, seq_len, vocab_size)).astype(np.float32)
        logits = mx.array(logits_np)

        # Ensure the selected subset contains the top-k tokens for every position
        top_per_pos = np.argsort(logits_np[0], axis=-1)[:, -top_k:].ravel()
        extra = np.array([0, 3, 11, 27, 42, 61], dtype=np.int32)
        subset_ids = np.unique(np.concatenate([top_per_pos.astype(np.int32), extra]))

        sub_logits = mx.array(logits_np[:, :, subset_ids])
        token_ids = mx.array(subset_ids, dtype=mx.int32)

        full_path, full_cands, full_q = selector.select(hidden, logits, anchor_ids, temperature=0.0)
        sub_path, sub_cands, sub_q = selector.select(
            hidden, sub_logits, anchor_ids, temperature=0.0, token_ids=token_ids
        )
        mx.eval(full_path, full_cands, sub_path, sub_cands)

        self.assertIsNone(full_q)
        self.assertIsNone(sub_q)
        self.assertEqual(sub_path.tolist(), full_path.tolist())
        self.assertEqual(
            [sorted(row) for row in sub_cands[0].tolist()],
            [sorted(row) for row in full_cands[0].tolist()],
        )

    def test_select_with_token_ids_and_neg_inf_padding(self):
        rng = np.random.default_rng(19)
        vocab_size = 64
        top_k = 4
        seq_len = 3
        selector = self._make_selector(vocab_size=vocab_size, top_k=top_k)

        hidden = mx.array(rng.normal(size=(1, seq_len, 16)).astype(np.float32))
        anchor_ids = mx.array([2], dtype=mx.int32)
        logits_np = rng.normal(size=(1, seq_len, vocab_size)).astype(np.float32)
        logits = mx.array(logits_np)

        top_per_pos = np.argsort(logits_np[0], axis=-1)[:, -top_k:].ravel()
        subset_ids = np.unique(np.concatenate([top_per_pos.astype(np.int32), np.array([1, 15, 33], dtype=np.int32)]))
        pad_len = 8

        sub_logits_np = logits_np[:, :, subset_ids]
        pad_logits_np = np.full((1, seq_len, pad_len), -np.inf, dtype=np.float32)
        padded_sub_logits = mx.array(np.concatenate([sub_logits_np, pad_logits_np], axis=-1))
        padded_token_ids = mx.array(
            np.concatenate([subset_ids, np.zeros((pad_len,), dtype=np.int32)]),
            dtype=mx.int32,
        )

        full_path, full_cands, _ = selector.select(hidden, logits, anchor_ids, temperature=0.0)
        sub_path, sub_cands, _ = selector.select(
            hidden, padded_sub_logits, anchor_ids, temperature=0.0, token_ids=padded_token_ids
        )
        mx.eval(full_path, full_cands, sub_path, sub_cands)

        self.assertEqual(sub_path.tolist(), full_path.tolist())
        self.assertEqual(
            [sorted(row) for row in sub_cands[0].tolist()],
            [sorted(row) for row in full_cands[0].tolist()],
        )


if __name__ == "__main__":
    unittest.main()
