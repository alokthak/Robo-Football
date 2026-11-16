import random
import unittest
from dataclasses import replace

from robo_football.agents import HEURISTICS, greedy, make_agent, mcts, minimax
from robo_football.game import advance, choices, initial_state


class AgentTests(unittest.TestCase):
    def test_alpha_beta_matches_minimax(self):
        state = initial_state(10)
        rng = random.Random(19)
        for _ in range(5):
            for heuristic in HEURISTICS.values():
                for depth in (1, 2, 3):
                    plain = minimax(state, depth, heuristic)
                    pruned = minimax(state, depth, heuristic, pruning=True)
                    self.assertEqual((plain.move, plain.value), (pruned.move, pruned.value))
                    self.assertLessEqual(pruned.visited, plain.visited)
            state = advance(state, rng.choice(choices(state)))

    def test_greedy_matches_depth_one_and_agents_return_legal_moves(self):
        state = initial_state()
        self.assertEqual(greedy(state), minimax(state, 1))
        for name in ("random", "greedy", "minimax", "alpha-beta", "mcts"):
            self.assertIn(make_agent(name)(state).move, choices(state))

    def test_mcts_rollout_modes_are_reproducible(self):
        state = initial_state(10)
        for depth in (None, 2):
            first = mcts(state, random.Random(9), 32, depth)
            second = mcts(state, random.Random(9), 32, depth)
            self.assertEqual(first, second)
            self.assertIn(first.move, choices(state))

    def test_terminal_result_prefers_wins(self):
        state = replace(initial_state(1), score=(1, 0), remaining=0)
        self.assertEqual(minimax(state, 3).value, 100_000)
        self.assertIsNone(mcts(state, random.Random(0)).move)
