import unittest

from environment import LAYOUTS, GridWorld


class GridWorldTests(unittest.TestCase):
    def test_reset_returns_initial_state(self) -> None:
        env = GridWorld()
        self.assertEqual(env.reset(), (0, 0, 0))
        self.assertEqual(env.steps, 0)

    def test_legal_and_blocked_moves(self) -> None:
        env = GridWorld()
        env.reset()
        state, _, terminated, truncated, _ = env.step(GridWorld.UP)
        self.assertEqual(state, (0, 0, 0))  # Boundary collision.
        self.assertFalse(terminated)
        self.assertFalse(truncated)

        env.reset()
        env.step(GridWorld.RIGHT)
        state, _, _, _, _ = env.step(GridWorld.DOWN)
        self.assertEqual(state, (1, 1, 0))

        env.reset()
        env.step(GridWorld.RIGHT)
        env.step(GridWorld.RIGHT)
        state, _, _, _, _ = env.step(GridWorld.DOWN)
        self.assertEqual(state, (1, 2, 0))

        env.reset()
        env.step(GridWorld.RIGHT)
        env.step(GridWorld.RIGHT)
        env.step(GridWorld.RIGHT)
        state, _, _, _, _ = env.step(GridWorld.DOWN)
        self.assertEqual(state, (0, 3, 0))  # Obstacle at (1, 3) blocks movement.

    def test_collect_resource_once(self) -> None:
        env = GridWorld()
        env.reset()
        for action in (
            GridWorld.DOWN,
            GridWorld.DOWN,
            GridWorld.DOWN,
            GridWorld.RIGHT,
            GridWorld.RIGHT,
            GridWorld.RIGHT,
        ):
            state, reward, _, _, info = env.step(action)
        self.assertEqual(state, (3, 3, 1))
        self.assertTrue(info["collected_resource"])
        self.assertAlmostEqual(reward, GridWorld.STEP_REWARD + GridWorld.RESOURCE_REWARD)

        env.step(GridWorld.LEFT)
        _, reward, _, _, info = env.step(GridWorld.RIGHT)
        self.assertFalse(info["collected_resource"])
        self.assertAlmostEqual(reward, GridWorld.STEP_REWARD)

    def test_goal_requires_resource_and_success_terminates(self) -> None:
        env = GridWorld()
        env.agent_position = (7, 6)
        state, reward, terminated, truncated, info = env.step(GridWorld.RIGHT)
        self.assertEqual(state, (7, 7, 0))
        self.assertAlmostEqual(reward, GridWorld.STEP_REWARD)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertFalse(info["success"])

        env.has_resource = True
        env.step(GridWorld.LEFT)
        _, reward, terminated, truncated, info = env.step(GridWorld.RIGHT)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["success"])
        self.assertAlmostEqual(reward, GridWorld.STEP_REWARD + GridWorld.GOAL_REWARD)

    def test_step_limit_is_truncation(self) -> None:
        env = GridWorld(max_steps=1)
        env.reset()
        _, _, terminated, truncated, _ = env.step(GridWorld.UP)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        with self.assertRaises(RuntimeError):
            env.step(GridWorld.DOWN)

    def test_named_layouts_are_valid(self) -> None:
        for layout in LAYOUTS.values():
            env = GridWorld(
                start=layout["start"],
                resource=layout["resource"],
                goal=layout["goal"],
                obstacles=layout["obstacles"],
            )
            self.assertEqual(env.reset(), (*env.START, 0))

    def test_custom_layout_rejects_overlap(self) -> None:
        with self.assertRaises(ValueError):
            GridWorld(start=(0, 0), resource=(0, 0), goal=(7, 7))

    def test_render_shows_entities_and_obstacles(self) -> None:
        rendered = GridWorld().render()
        self.assertIn("A", rendered)
        self.assertIn("R", rendered)
        self.assertIn("G", rendered)
        self.assertIn("#", rendered)


if __name__ == "__main__":
    unittest.main()