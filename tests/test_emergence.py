import tempfile
import unittest
from pathlib import Path

from experiments.emergence import run_ablation_study, run_configuration


class EmergenceTests(unittest.TestCase):
    def test_full_configuration_completes_task(self) -> None:
        rows = run_configuration("full", episodes=10, seed=3)
        self.assertEqual(len(rows), 10)
        self.assertGreaterEqual(
            sum(row["success_rate"] for row in rows) / len(rows),
            1.0,
        )

    def test_hierarchy_ablation_loses_success(self) -> None:
        full = run_configuration("full", episodes=10, seed=3)
        ablated = run_configuration("no_hierarchy", episodes=10, seed=3)
        full_success = sum(row["success_rate"] for row in full) / len(full)
        ablated_success = sum(row["success_rate"] for row in ablated) / len(ablated)
        self.assertGreater(full_success, ablated_success)

    def test_ablation_study_writes_metrics_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summaries = run_ablation_study(
                output_dir=directory,
                episodes=5,
                seeds=(0, 1),
            )
            self.assertEqual(len(summaries), 4)
            self.assertTrue((Path(directory) / "ablation_metrics.csv").exists())
            self.assertTrue((Path(directory) / "ablation_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
