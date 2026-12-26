"""Exercise the main retrieval network without external source checkouts."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/src"))
from atmosbench_models import build_model, DEFAULT_BACKBONE


class RetrievalTest(unittest.TestCase):
    def test_main_architecture(self):
        for representation, channels in (("fullrange", 6), ("physical_sdc", 7)):
            with self.subTest(representation=representation):
                model = build_model({"architecture": DEFAULT_BACKBONE, "representation": representation},
                                    ROOT / "missing-checkout")
                if channels == 7:
                    self.assertEqual(sum(p.numel() for p in model.parameters()), 28_838_392)
                curtain = torch.randn(1, channels, 24, 32, requires_grad=True)
                result = model(curtain)["mean_norm"]
                self.assertEqual(result.shape, (1, 1, 24, 32))
                self.assertTrue(torch.all((result >= 0) & (result <= 1)))
                result.mean().backward()
                self.assertTrue(torch.isfinite(curtain.grad).all())
                self.assertGreater(curtain.grad.abs().sum().item(), 0)
                del model, result
