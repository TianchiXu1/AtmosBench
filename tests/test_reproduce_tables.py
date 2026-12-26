"""Verify the reported reserved-test table and its analysis population."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReproduceTablesTest(unittest.TestCase):
    def test_checkpoint_roster(self):
        sys.path.insert(0, str(ROOT / "code/src"))
        self.addCleanup(sys.path.pop, 0)
        from atmosbench_models import canonical_model_id, DEFAULT_MODEL_ID
        cfg = json.loads((ROOT / "code/configs/evaluation.json").read_text())
        released = {k: v for k, v in cfg["models"].items() if v.get("released")}
        self.assertEqual(DEFAULT_MODEL_ID, "physicalsdc_run1")
        self.assertEqual(len(released), 3)
        for i, (seed, epoch) in enumerate(((20260710, 9), (20260714, 8), (20260718, 7)), 1):
            name = f"physicalsdc_run{i}"
            self.assertEqual(canonical_model_id("adair_" + name), name)
            self.assertEqual(canonical_model_id(name), name)
            row = released[name]
            self.assertEqual((row["file"], row["seed"], row["epoch"]), (name + ".pt", seed, epoch))
        for condition in cfg["conditions"].values():
            self.assertTrue(set(condition.get("models", [])) <= cfg["models"].keys())

    def test_legacy_checkpoint_names(self):
        sys.path.insert(0, str(ROOT / "code/src"))
        self.addCleanup(sys.path.pop, 0)
        from checkpoint_names import canonical_model_id, checkpoint_path
        self.assertEqual(canonical_model_id("adair"), "adair")
        self.assertEqual(canonical_model_id("logunet_rawlog_run1"), "logunet_rawlog_run1")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for arm in ("physicalsdc", "rawlog", "clip", "null", "asinh"):
                name = f"{arm}_run1"
                old = root / f"adair_{name}.pt"
                new = root / f"{name}.pt"
                self.assertEqual(canonical_model_id(old.stem), name)
                old.touch()
                self.assertEqual(checkpoint_path(root, new.name), old)
                new.touch()
                self.assertEqual(checkpoint_path(root, new.name), new)

    def test_noise_training(self):
        rows = json.loads((ROOT / "results/robustness.json").read_text())["common_noise_trained"]
        models = json.loads((ROOT / "code/configs/evaluation.json").read_text())["models"]
        expected = {"physical_clip": ("308.23", "265.19"), "physical_null": ("240.43", "216.66"),
                    "signed_asinh": ("261.90", "253.25"), "fullrange": ("311.40", "282.90"),
                    "physical_sdc": ("302.02", "239.25")}
        self.assertEqual(len(rows), 10)
        self.assertEqual({(r["representation"], r["test_observation"]): r["reported_log10_mae_millidex"]
                          for r in rows}, {(arm, condition): value for arm, pair in expected.items()
                                           for condition, value in zip(("clean", "additive_1"), pair)})
        for row in rows:
            model = models[row["representation"] + "_noise_1sigma"]
            self.assertEqual((model["epoch"], model["seed"], model["training_condition"]),
                             (int(row["selected_epoch"]), int(row["training_seed"]), "additive_1"))
            self.assertAlmostEqual(float(row["log10_mae"]) * 1000,
                                   float(row["reported_log10_mae_millidex"]), delta=0.01)

    def test_paper_table(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results"
            subprocess.run([sys.executable, str(ROOT / "code/scripts/reproduce_tables.py"),
                            "--output", str(output)], check=True, capture_output=True, text=True)
            simulation = json.loads((output / "simulation.json").read_text())
            scores = simulation["reported_seed_event_scores"]
            self.assertEqual(len(scores), 184)
            self.assertEqual({int(row["seed"]) for row in scores if row["backbone"] == "AdaIR"},
                             {20260710, 20260714, 20260718})

            expected = {
                "physical_sdc": ((40.18, 0.32), (34.12, 2.24), (190.07, 2.76)),
                "fullrange": ((45.90, 0.62), (35.14, 2.61), (199.66, 6.97)),
                "physical_clip": ((242.87, 11.01), (74.79, 1.28), (325.04, 3.76)),
                "physical_null": ((233.66, 14.29), (73.87, 0.78), (325.02, 0.51)),
                "signed_asinh": ((105.39, 8.16), (57.63, 3.75), (271.22, 6.75)),
            }
            rows = {(row["representation"], row["metric"]): row
                    for row in simulation["paired_seed_display"] if row["backbone"] == "AdaIR"}
            for representation, metrics in expected.items():
                for (metric, scale), (mean, sd) in zip((('log10_mae', 1e3), ('linear_mae', 1e6),
                                                        ('linear_rmse', 1e6)), metrics):
                    row = rows[representation, metric]
                    self.assertEqual(round(float(row["mean"]) * scale, 2), mean)
                    self.assertEqual(round(float(row["sample_sd"]) * scale, 2), sd)


if __name__ == "__main__":
    unittest.main()
