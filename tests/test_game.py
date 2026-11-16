import random
import unittest
from dataclasses import replace

from robo_football.game import FORMATION, Move, apply_move, choices, initial_state, legal_moves


def position(carrier=3, turn=0, remaining=5, **cells):
    positions = list(FORMATION)
    for player, cell in cells.items():
        positions[int(player[1:])] = cell
    return replace(initial_state(remaining), positions=tuple(positions), carrier=carrier, turn=turn)


class GameTests(unittest.TestCase):
    def test_blocked_pass_and_friendly_intermediate(self):
        state = position(p4=(2, 4), p2=(2, 2), p6=(2, 3))
        passing = Move("pass", 3, receiver=4)
        self.assertNotIn(passing, legal_moves(state))
        with self.assertRaises(ValueError):
            apply_move(state, passing)
        state = position(p4=(2, 4), p2=(2, 2))
        after = apply_move(state, passing)
        self.assertEqual((after.carrier, after.turn, state.carrier), (4, 1, 3))

    def test_diagonal_tackle_with_multiple_opponents(self):
        state = position(p6=(4, 2), p7=(4, 0), p8=(5, 1))
        after = apply_move(state, Move("dribble", 3, (3, 1)))
        self.assertEqual((after.carrier, after.turn), (6, 1))

    def test_illegal_shot_and_overlap(self):
        state = initial_state()
        for move in (Move("shoot", 3), Move("dribble", 3, (1, 0))):
            with self.assertRaises(ValueError):
                apply_move(state, move)

    def test_save_at_one_column_and_goal_at_two(self):
        saved = apply_move(position(p3=(4, 1)), Move("shoot", 3))
        self.assertEqual((saved.score, saved.carrier, saved.turn), ((0, 0), 5, 1))
        goal = apply_move(position(p3=(4, 0)), Move("shoot", 3))
        self.assertEqual((goal.score, goal.carrier, goal.turn), ((1, 0), 8, 1))
        self.assertEqual(goal.positions, FORMATION)
        reply = apply_move(position(carrier=8, turn=1, p8=(1, 4), p2=(2, 4)), Move("shoot", 8))
        self.assertEqual((reply.score, reply.carrier, reply.turn), ((0, 1), 3, 0))

    def test_keeper_stays_on_its_line(self):
        with self.assertRaises(ValueError):
            apply_move(initial_state(), Move("dribble", 3, (0, 1)))
        keeper = position(carrier=5, turn=1)
        self.assertNotIn(Move("dribble", 5, (4, 2)), legal_moves(keeper))
        self.assertIn(Move("dribble", 5, (5, 1)), legal_moves(keeper))
        defense = replace(initial_state(), turn=1)
        self.assertNotIn(Move("reposition", 5, (4, 2)), legal_moves(defense))

    def test_blocked_carrier_forces_skip(self):
        state = position(p3=(0, 0), p1=(2, 3), p4=(2, 4),
                         p6=(0, 1), p7=(1, 0), p8=(1, 1))
        self.assertEqual(legal_moves(state), ())
        (skip,) = choices(state)
        after = apply_move(state, skip)
        self.assertEqual(skip.kind, "skip")
        self.assertEqual(after, replace(state, turn=1, remaining=4))

    def test_random_match_alternates_and_ends_at_budget(self):
        rng = random.Random(17)
        state = initial_state()
        for index in range(state.remaining):
            self.assertEqual(state.turn, index % 2)
            state = apply_move(state, rng.choice(choices(state)))
            self.assertEqual(len(set(state.positions)), 10)
        self.assertTrue(state.terminal)
        self.assertEqual(choices(state), ())
