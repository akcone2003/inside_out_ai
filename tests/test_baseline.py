import tempfile
import unittest
from pathlib import Path

from agents.baseline import QLearningAgent
from environment import GridWorld
from experiments.evaluate import evaluate_policy
from experiments.train import train_experiment


class BaselineTests(unittest.TestCase):
    def test_update_uses_bellman_target(self) -> None:
        env = GridWorld()
        agent = QLearningAgent(env, learning_rate=0.5, discount_factor=0.9)
        agent.q_table[1][0][0] = [2.0, 0.0, 0.0, 0.0]
        result = agent.update((0, 0, 0), GridWorld.RIGHT, 1.0, (1, 0, 0), False)
        self.assertAlmostEqual(result, 1.4)

    def test_checkpoint_round_trip(self) -> None:
        env = GridWorld()
        agent = QLearningAgent(env, seed=4)
        agent.q_table[0][0][0][GridWorld.RIGHT] = 3.25
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "q_table.json"
            agent.save(checkpoint)
            restored = QLearningAgent(env)
            restored.load(checkpoint)
        self.assertEqual(restored.values((0, 0, 0))[GridWorld.RIGHT], 3.25)

    def test_training_saves_metrics_and_learns_task(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summary = train_experiment(
                output_dir=directory,
                episodes=2500,
                evaluation_episodes=40,
                seeds=(7,),
            )
            self.assertTrue((Path(directory) / "config.json").exists())
            self.assertTrue(
                (Path(directory) / "metrics" / "training_metrics.csv").exists()
            )
            self.assertTrue(
                (Path(directory) / "metrics" / "evaluation_metrics.csv").exists()
            )
            self.assertTrue(
                (Path(directory) / "figures" / "learning_curve.svg").exists()
            )
            self.assertTrue(
                (Path(directory) / "checkpoints" / "q_table_seed_7.json").exists()
            )
            self.assertGreaterEqual(float(summary["mean_success_rate"]), 0.95)

    def test_greedy_evaluation_is_reproducible(self) -> None:
        env = GridWorld()
        first = QLearningAgent(env, seed=5)
        second = QLearningAgent(env, seed=5)
        first_results = evaluate_policy(first, episodes=3, seed=22)
        second_results = evaluate_policy(second, episodes=3, seed=22)
        self.assertEqual(first_results, second_results)


if __name__ == "__main__":
    unittest.main()