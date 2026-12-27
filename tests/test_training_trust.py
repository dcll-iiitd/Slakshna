"""Training trust: cosine + held-out loss improvement (federated_communication/training_trust.py)."""

import glob
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from federated_communication import training_trust as tt


class Signals(unittest.TestCase):
    def test_cosine(self):
        a = {"x": torch.tensor([1.0, 0.0]), "y": torch.tensor([2.0])}
        self.assertAlmostEqual(tt.cosine(a, {k: 3 * v for k, v in a.items()}), 1.0, places=6)
        self.assertAlmostEqual(tt.cosine(a, {k: -v for k, v in a.items()}), -1.0, places=6)
        self.assertEqual(tt.cosine(a, {"x": a["x"]}), 0.0)  # different tensors
        for bad in (0.0, float("nan"), float("inf")):
            self.assertEqual(tt.cosine(a, {k: torch.full_like(v, bad) for k, v in a.items()}), 0.0)

    def test_improvement_is_relative_to_our_own(self):
        self.assertAlmostEqual(tt.improvement(2.0, 1.5, 1.0), 0.5)
        self.assertEqual(tt.improvement(2.0, 0.5, 1.0), 1.0)
        self.assertAlmostEqual(tt.improvement(2.0, 2.2, 1.0), -0.2)
        self.assertEqual(tt.improvement(2.0, 9.0, 1.0), -1.0)
        self.assertEqual(tt.improvement(2.0, float("nan"), 1.0), -1.0)

    def test_noise_is_not_blown_up_when_our_own_delta_does_nothing(self):
        for own in (2.0, 2.5, float("nan")):
            self.assertAlmostEqual(tt.improvement(2.0, 1.999, own), 0.05)


class Scores(unittest.TestCase):
    def test_weights_cover_only_what_arrived(self):
        w = tt.softmax_weights({"me": 0.0, "a": 0.0, "gone": 5.0}, ["me", "a"])
        self.assertEqual(w, {"me": 0.5, "a": 0.5})

    def test_good_rises_bad_falls_absent_and_self_only_decay(self):
        alpha = {"me": 0.0, "good": 0.0, "bad": 0.0, "gone": 1.0}
        for _ in range(20):
            w = tt.softmax_weights(alpha, ["me", "good", "bad"])
            tt.update_scores(alpha, w, {"good": 1.5, "bad": -1.5}, beta=0.1)
        w = tt.softmax_weights(alpha, ["me", "good", "bad"])
        self.assertTrue(w["good"] > w["me"] > w["bad"])
        self.assertEqual(alpha["me"], 0.0)
        self.assertAlmostEqual(alpha["gone"], tt.DECAY ** 20)


class HeldOutSplit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src, self.out = os.path.join(tmp.name, "src"), os.path.join(tmp.name, "out")
        os.makedirs(self.src)
        self.write("a.parquet", range(0, 60))
        self.write("b.parquet", range(60, 100))
        with open(os.path.join(self.src, "metadata.json"), "w") as f:
            f.write("{}")

    def write(self, name, ids):
        pq.write_table(pa.table({"input_ids": [[i, i, i] for i in ids],
                                 "labels": [[-100, -100, i if i % 2 else -100] for i in ids]}),
                       os.path.join(self.src, name))

    def ids(self, path):
        files = glob.glob(os.path.join(path, "*.parquet")) if os.path.isdir(path) else [path]
        return [r[0] for f in files for r in pq.read_table(f).column("input_ids").to_pylist()]

    def test_no_row_is_both_trained_on_and_held_out(self):
        train, held = tt.split_heldout(self.src, self.out, 8)
        self.assertEqual(sorted(self.ids(train) + self.ids(held)), list(range(100)))
        self.assertEqual(len(self.ids(held)), 8)
        self.assertTrue(all(i % 2 for i in self.ids(held)))  # only rows that have something to predict
        self.assertTrue(os.path.exists(os.path.join(train, "metadata.json")))
        self.assertEqual(len(self.ids(self.src)), 100)  # the source is left alone

    def test_split_is_kept_until_the_data_changes(self):
        train, held = tt.split_heldout(self.src, self.out, 8)
        first, mtime = self.ids(held), os.path.getmtime(held)
        tt.split_heldout(self.src, self.out, 8)
        self.assertEqual((self.ids(held), os.path.getmtime(held)), (first, mtime))
        self.write("c.parquet", range(100, 300))
        tt.split_heldout(self.src, self.out, 8)
        self.assertEqual(sorted(self.ids(train) + self.ids(held)), list(range(300)))

    def test_at_most_a_tenth_and_never_nothing(self):
        _, held = tt.split_heldout(self.src, self.out, 1000)
        self.assertEqual(len(self.ids(held)), 10)
        os.remove(os.path.join(self.src, "a.parquet"))
        self.write("b.parquet", range(5))
        with self.assertRaises(ValueError):
            tt.split_heldout(self.src, self.out, 8)


class Tiny(torch.nn.Module):
    """Loss is the squared distance of the summed parameters from 3."""

    def __init__(self):
        super().__init__()
        self.base = torch.nn.Parameter(torch.tensor([1.0]))
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(1, 1, bias=False)})
        torch.nn.init.constant_(self.lora_A["default"].weight, 7.0)

    def forward(self, input_ids, labels):
        return SimpleNamespace(loss=((self.base + self.lora_A["default"].weight - 3.0) ** 2).sum())


BATCH = [{"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[-100, 2]])}]


class HeldOutLoss(unittest.TestCase):
    def test_lora_starts_from_the_round_adapter_and_each_delta_is_applied_alone(self):
        d = {"me": {"lora_A.weight": torch.tensor([[1.0]])}, "bad": {"lora_A.weight": torch.tensor([[-1.0]])}}
        base, losses = tt.heldout_losses(Tiny(), {"lora_A.weight": torch.tensor([[0.5]])}, d, BATCH, lora=True)
        self.assertAlmostEqual(base, 2.25)
        self.assertAlmostEqual(losses["me"], 0.25)
        self.assertAlmostEqual(losses["bad"], 6.25)

    def test_first_round_starts_from_zero_like_aggregation(self):
        base, _ = tt.heldout_losses(Tiny(), {}, {"me": {"lora_A.weight": torch.zeros(1, 1)}}, BATCH, lora=True)
        self.assertAlmostEqual(base, 4.0)

    def test_full_mode_starts_from_the_model_itself(self):
        base, losses = tt.heldout_losses(Tiny(), {}, {"me": {"base": torch.tensor([-5.0])}}, BATCH, lora=False)
        self.assertAlmostEqual(base, 25.0)
        self.assertAlmostEqual(losses["me"], 0.0)

    def test_deltas_that_do_not_fit_the_model_are_an_error(self):
        with self.assertRaises(RuntimeError):
            tt.heldout_losses(Tiny(), {}, {"me": {"dummy": torch.zeros(1)}}, BATCH, lora=True)


if __name__ == "__main__":
    unittest.main()
