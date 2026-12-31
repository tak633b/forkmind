#!/usr/bin/env python3
"""Unit tests for PEND concurrent verification (arXiv:2612.46503v1)."""
import sys
import unittest
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pend_verifier import PENDConfig, pend_verify_from_stats


class TestPENDVerifier(unittest.TestCase):
    def test_strict_exact_matches_and_bonus(self):
        draft = [10, 20, 30, 40]
        top1 = [10, 20, 30, 40, 50]
        r = [0.0, 0.0, 0.0, 0.0]
        c = [0.9, 0.9, 0.9, 0.9]
        acc, bonus, st = pend_verify_from_stats(draft, top1, r, c)
        self.assertEqual(acc, 4)
        self.assertEqual(bonus, 50)
        self.assertEqual(st["pend_rescued_mismatches"], 0)

    def test_benign_mismatch_rescued_by_confident_continuation(self):
        # Position 1 has a mild mismatch (r=0.3 <= 0.85), followed by 2 confident exact matches (c=0.9)
        draft = [10, 99, 30, 40, 50]
        top1 = [10, 20, 30, 40, 50, 60]
        r = [0.0, 0.30, 0.0, 0.0, 0.0]
        c = [0.9, 0.50, 0.90, 0.90, 0.90]
        acc, bonus, st = pend_verify_from_stats(draft, top1, r, c, PENDConfig(tau_r=0.85, z0=0.8, lambda_z=0.6, tau_d=0.25, w_max=4))
        self.assertEqual(acc, 5)
        self.assertEqual(bonus, 60)
        self.assertEqual(st["pend_rescued_mismatches"], 1)

    def test_bad_mismatch_rejected_immediately_at_gate(self):
        # Position 1 has r=0.95 > tau_r=0.85 -> immediate rejection, only pos 0 accepted
        draft = [10, 99, 30, 40]
        top1 = [10, 20, 30, 40, 50]
        r = [0.0, 0.95, 0.0, 0.0]
        c = [0.9, 0.90, 0.95, 0.95]
        acc, bonus, st = pend_verify_from_stats(draft, top1, r, c)
        self.assertEqual(acc, 1)
        self.assertEqual(bonus, 20)
        self.assertEqual(st["pend_rescued_mismatches"], 0)

    def test_concurrent_overlapping_mismatches_joint_commit(self):
        # Two overlapping benign mismatches at pos 0 (r=0.2) and pos 1 (r=0.2), followed by 3 strong matches (c=0.9)
        draft = [91, 92, 30, 40, 50]
        top1 = [10, 20, 30, 40, 50, 60]
        r = [0.20, 0.20, 0.0, 0.0, 0.0]
        c = [0.50, 0.50, 0.90, 0.90, 0.90]
        acc, bonus, st = pend_verify_from_stats(draft, top1, r, c, PENDConfig(tau_r=0.85, z0=0.8, lambda_z=0.6, tau_d=0.25, w_max=4))
        self.assertEqual(acc, 5)
        self.assertEqual(bonus, 60)
        self.assertEqual(st["pend_rescued_mismatches"], 2)
        self.assertEqual(st["pend_concurrent_spans"], 1)

    def test_unresolved_mismatch_rolls_back_safely_to_anchor(self):
        # Mismatch at pos 1 admitted, but subsequent positions have tiny confidence c=0.05 -> cannot meet z_req -> rollback to pos 1
        draft = [10, 99, 30, 40]
        top1 = [10, 20, 30, 40, 50]
        r = [0.0, 0.50, 0.0, 0.0]
        c = [0.9, 0.50, 0.05, 0.05]
        acc, bonus, st = pend_verify_from_stats(draft, top1, r, c, PENDConfig(tau_r=0.85, z0=0.8, lambda_z=0.6, tau_d=0.25, w_max=3))
        self.assertEqual(acc, 1)
        self.assertEqual(bonus, 20)
        self.assertEqual(st["pend_rescued_mismatches"], 0)
        self.assertGreaterEqual(st["pend_early_rejects"], 1)


if __name__ == "__main__":
    unittest.main()
