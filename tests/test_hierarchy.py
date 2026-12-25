import unittest

from agents.hierarchical_agent import HierarchicalAgent
from environment import GridWorld
from modules.planning import GoalPlanner
from modules.adaptive_communication import AdaptiveCommunication


class HierarchyTests(unittest.TestCase):
    def test_planner_switches_goals(self) -> None:
        env = GridWorld()
        planner = GoalPlanner(
            resource=env.RESOURCE,
            goal=env.GOAL,
            obstacles=env.OBSTACLES,
            rows=env.ROWS,
            columns=env.COLUMNS,
        )
        self.assertEqual(planner.select_goal((0, 0, 0)), env.RESOURCE)
        self.assertEqual(planner.select_goal((3, 3, 1)), env.GOAL)

    def test_planner_avoids_obstacles_and_reaches_resource(self) -> None:
        env = GridWorld()
        state = env.reset()
        agent = HierarchicalAgent(env)

        for _ in range(env.max_steps):
            action = agent.select_action(state)
            state, _, terminated, truncated, info = env.step(action)
            if info["has_resource"]:
                break
            if terminated or truncated:
                break

        self.assertTrue(info["has_resource"])

    def test_hierarchical_agent_completes_resource_goal_task(self) -> None:
        env = GridWorld()
        state = env.reset()
        agent = HierarchicalAgent(env)

        success = False
        for _ in range(env.max_steps):
            action = agent.select_action(state)
            state, _, terminated, truncated, info = env.step(action)
            if terminated:
                success = bool(info["success"])
                break
            if truncated:
                break

        self.assertTrue(success)

    def test_adaptive_communication_changes_after_feedback(self) -> None:
        communication = AdaptiveCommunication(initial_weight=0.5)
        success_weight = communication.update("planner", "low_level", 10.99)
        failure_weight = communication.update("planner", "low_level", -0.01)
        self.assertGreater(success_weight, 0.5)
        self.assertLess(failure_weight, success_weight)

    def test_fixed_communication_does_not_adapt(self) -> None:
        communication = AdaptiveCommunication(
            initial_weight=0.5,
            adaptive=False,
        )
        communication.update("planner", "low_level", 10.99)
        self.assertEqual(
            communication.weight("planner", "low_level"),
            0.5,
        )

    def test_hierarchical_agent_exposes_communication_ablation(self) -> None:
        env = GridWorld()
        adaptive = HierarchicalAgent(env, adaptive_communication=True)
        fixed = HierarchicalAgent(env, adaptive_communication=False)
        adaptive.communication.update("planner", "low_level", 10.99)
        fixed.communication.update("planner", "low_level", 10.99)
        self.assertGreater(
            adaptive.communication.weight("planner", "low_level"),
            fixed.communication.weight("planner", "low_level"),
        )

    def test_hierarchy_ablation_disables_goal_selection(self) -> None:
        env = GridWorld()
        agent = HierarchicalAgent(env, hierarchy_enabled=False)
        self.assertEqual(agent.select_goal((0, 0, 0)), (-1, -1))


if __name__ == "__main__":
    unittest.main()
