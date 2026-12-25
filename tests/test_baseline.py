import tempfile
import unittest
from pathlib import Path

from agents.baseline import FeatureQLearningAgent, QLearningAgent
from environment import GridWorld
from experiments.evaluate import evaluate_policy
from experiments.train import train_experiment
from modules.episodic_memory import EpisodicMemory
from modules.working_memory import WorkingMemory
from modules.world_model import WorldModel
from modules.intrinsic_motivation import IntrinsicMotivation


class BaselineTests(unittest.TestCase):
    def test_update_uses_bellman_target(self) -> None:
        env = GridWorld()
        agent = QLearningAgent(env, learning_rate=0.5, discount_factor=0.9)
        agent.q_table[1][0][0] = [2.0, 0.0, 0.0, 0.0]
        result = agent.update((0, 0, 0), GridWorld.RIGHT, 1.0, (1, 0, 0), False)
        self.assertAlmostEqual(result, 1.4)

    def test_feature_agent_uses_layout_relative_features(self) -> None:
        env = GridWorld()
        agent = FeatureQLearningAgent(env, seed=3)
        features = agent.features(env, env.reset())
        self.assertEqual(len(features), agent.feature_count)
        action = agent.select_action(env, env.reset(), epsilon=0.0)
        self.assertIn(action, GridWorld.ACTIONS)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "feature.json"
            agent.save(checkpoint)
            restored = FeatureQLearningAgent(env)
            restored.load(checkpoint)
        self.assertEqual(restored.weights, agent.weights)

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

    def test_memory_modules_store_and_retrieve_transitions(self) -> None:
        working = WorkingMemory(capacity=2)
        working.add((0, 0, 0), action=1, reward=-0.01)
        working.add((1, 0, 0), action=1, reward=-0.01)
        working.add((2, 0, 0), action=1, reward=-0.01)
        self.assertEqual(len(working), 2)
        self.assertEqual(working.recent_states(), [(1, 0, 0), (2, 0, 0)])

        episodic = EpisodicMemory(capacity=10, seed=3)
        episodic.add((0, 0, 0), 1, (1, 0, 0), -0.01, False)
        episodic.add((7, 6, 1), 3, (7, 7, 1), 10.99, True, 2.0)
        similar = episodic.retrieve_similar((7, 6, 1), limit=1)
        self.assertEqual(similar[0].state, (7, 6, 1))
        replay = episodic.replay_batch(4)
        self.assertGreater(len(replay), 0)

    def test_world_model_learns_transitions_and_reward(self) -> None:
        model = WorldModel()
        state = (0, 0, 0)
        self.assertIsNone(model.predict(state, GridWorld.DOWN)[0])

        surprise = model.observe(state, GridWorld.DOWN, (1, 0, 0), -0.01, False)
        self.assertGreaterEqual(surprise, 1.0)
        predicted_state, predicted_reward, predicted_terminated = model.predict(
            state, GridWorld.DOWN
        )
        self.assertEqual(predicted_state, (1, 0, 0))
        self.assertAlmostEqual(predicted_reward, -0.01)
        self.assertFalse(predicted_terminated)

        surprise = model.observe(state, GridWorld.DOWN, (1, 0, 0), -0.01, False)
        self.assertAlmostEqual(surprise, 0.0)

    def test_intrinsic_motivation_rewards_novelty_and_progress(self) -> None:
        intrinsic = IntrinsicMotivation()
        state = (0, 0, 0)
        first = intrinsic.compute(state, GridWorld.RIGHT, 1.0)
        repeated = intrinsic.compute(state, GridWorld.RIGHT, 0.25)
        other_action = intrinsic.compute(state, GridWorld.DOWN, 1.0)
        self.assertGreater(first, repeated)
        self.assertGreater(other_action, 0.0)
        self.assertEqual(intrinsic.visit_count(state, GridWorld.RIGHT), 2)

    def test_generalization_runner_writes_results(self) -> None:
        env = GridWorld()
        agent = QLearningAgent(env, seed=5)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "q_table.json"
            agent.save(checkpoint)
            from experiments.generalization import run_generalization

            summary = run_generalization(
                checkpoint,
                output_dir=Path(directory) / "generalization",
                episodes=3,
            )
            self.assertEqual(len(summary["layouts"]), 3)
            self.assertTrue(
                (Path(directory) / "generalization" / "generalization_summary.json").exists()
            )

    def test_multi_layout_training_records_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            train_experiment(
                output_dir=directory,
                episodes=30,
                evaluation_episodes=3,
                seeds=(7,),
                training_layouts=("original", "held_out_a", "held_out_b"),
            )
            import csv

            with (Path(directory) / "metrics" / "training_metrics.csv").open(
                newline="", encoding="utf-8"
            ) as file:
                rows = list(csv.DictReader(file))
            self.assertEqual({row["layout"] for row in rows}, {
                "original",
                "held_out_a",
                "held_out_b",
            })

    def test_invalid_training_layout_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            train_experiment(
                output_dir="unused",
                episodes=1,
                evaluation_episodes=1,
                seeds=(0,),
                training_layouts=("missing_layout",),
            )

    def test_greedy_evaluation_supports_held_out_layout(self) -> None:
        env = GridWorld()
        agent = QLearningAgent(env, seed=5)
        rows = evaluate_policy(
            agent,
            episodes=3,
            seed=22,
            start=(0, 7),
            resource=(4, 1),
            goal=(7, 0),
            obstacles=frozenset({(1, 5), (2, 5), (3, 2)}),
        )
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertIn(row["success"], (0, 1))

    def test_greedy_evaluation_is_reproducible(self) -> None:
        env = GridWorld()
        first = QLearningAgent(env, seed=5)
        second = QLearningAgent(env, seed=5)
        first_results = evaluate_policy(first, episodes=3, seed=22)
        second_results = evaluate_policy(second, episodes=3, seed=22)
        self.assertEqual(first_results, second_results)


if __name__ == "__main__":
    unittest.main()