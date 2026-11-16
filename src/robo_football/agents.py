"""Baseline, minimax and Monte Carlo agents sharing the same game rules."""

import math
import random
from dataclasses import dataclass, field
from functools import partial
from typing import Optional

from .game import COLS, ROWS, Move, State, advance, choices, clear_pass, neighbors, team_players


def outcome(state, team):
    lead = state.score[team] - state.score[1 - team]
    return (lead > 0) - (lead < 0)


def progress(row, team):
    return row if team == 0 else ROWS - 1 - row


def position_value(state, team):
    owner = state.carrier // 5
    row, col = state.positions[state.carrier]
    value = 8 + 3 * progress(row, owner) + (COLS // 2 - abs(col - COLS // 2))
    return value if team == owner else -value


def structure_value(state, team):
    owner = state.carrier // 5
    source = state.positions[state.carrier]
    opponent = 1 - owner
    defenders = {state.positions[p] for p in team_players(opponent)}
    lanes = sum(
        clear_pass(source, state.positions[p], defenders)
        for p in team_players(owner)
    )
    pressure = len(defenders.intersection(neighbors(source)))
    keeper_col = state.positions[opponent * 5][1]
    open_shot = progress(source[0], owner) >= 4 and abs(keeper_col - source[1]) > 1
    value = 8 + 3 * lanes - 3 * pressure + 12 * open_shot
    return value if team == owner else -value


HEURISTICS = {"position": position_value, "structure": structure_value}


def evaluate(state, team, heuristic):
    if state.terminal:
        return 100_000 * outcome(state, team)
    return 100 * (state.score[team] - state.score[1 - team]) + heuristic(state, team)


@dataclass
class Decision:
    move: Optional[Move]
    value: float
    visited: int = 0
    expanded: int = 0


def minimax(state, depth, heuristic=position_value, pruning=False):
    if depth < 1:
        raise ValueError("Search depth must be positive")
    team = state.turn
    visited = expanded = 0

    def search(node, remaining, alpha, beta):
        nonlocal visited, expanded
        visited += 1
        if remaining == 0 or node.terminal:
            return evaluate(node, team, heuristic), None
        expanded += 1
        maximizing = node.turn == team
        best_value = -math.inf if maximizing else math.inf
        best_move = None
        for move in choices(node):
            value, _ = search(advance(node, move), remaining - 1, alpha, beta)
            if (maximizing and value > best_value) or (not maximizing and value < best_value):
                best_value, best_move = value, move
            if pruning:
                if maximizing:
                    alpha = max(alpha, best_value)
                else:
                    beta = min(beta, best_value)
                if alpha >= beta:
                    break
        return best_value, best_move

    value, move = search(state, depth, -math.inf, math.inf)
    return Decision(move, value, visited, expanded)


def greedy(state, heuristic=position_value):
    if state.terminal:
        return Decision(None, evaluate(state, state.turn, heuristic), 1)
    moves = choices(state)
    value, move = max(
        ((evaluate(advance(state, move), state.turn, heuristic), move) for move in moves),
        key=lambda scored: scored[0],
    )
    return Decision(move, value, len(moves) + 1, 1)


@dataclass
class TreeNode:
    state: State
    move: Optional[Move] = None
    children: list = field(default_factory=list)
    untried: list = field(init=False)
    visits: int = 0
    total: float = 0.0

    def __post_init__(self):
        self.untried = list(choices(self.state))


def mcts(state, rng, simulations=64, rollout_depth=12, heuristic=position_value):
    if simulations < 1 or (rollout_depth is not None and rollout_depth < 1):
        raise ValueError("Simulation budget and limited rollout depth must be positive")
    team = state.turn
    if state.terminal:
        return Decision(None, outcome(state, team), 1)
    root = TreeNode(state)
    tree_nodes = 1
    for _ in range(simulations):
        node = root
        path = [node]
        while not node.untried and node.children:
            sign = 1 if node.state.turn == team else -1
            node = max(node.children, key=lambda child: (
                sign * child.total / child.visits
                + math.sqrt(2 * math.log(node.visits) / child.visits)
            ))
            path.append(node)
        if node.untried:
            move = node.untried.pop(rng.randrange(len(node.untried)))
            child = TreeNode(advance(node.state, move), move)
            node.children.append(child)
            node = child
            path.append(node)
            tree_nodes += 1
        rollout = node.state
        limit = rollout.remaining if rollout_depth is None else min(rollout.remaining, rollout_depth)
        for _ in range(limit):
            rollout = advance(rollout, rng.choice(choices(rollout)))
        reward = outcome(rollout, team) if rollout.terminal else math.tanh(
            evaluate(rollout, team, heuristic) / 100
        )
        for step in path:
            step.visits += 1
            step.total += reward

    best = max(root.children, key=lambda child: (child.visits, child.total / child.visits))
    return Decision(best.move, best.total / best.visits, tree_nodes)


AGENT_NAMES = ("random", "greedy", "minimax", "alpha-beta", "mcts")


def make_agent(name, seed=0, depth=2, heuristic="position", simulations=64, rollout_depth=12):
    scoring = HEURISTICS[heuristic]
    if name == "greedy":
        return partial(greedy, heuristic=scoring)
    if name in ("minimax", "alpha-beta"):
        return partial(minimax, depth=depth, heuristic=scoring, pruning=name == "alpha-beta")
    rng = random.Random(seed)
    if name == "mcts":
        return partial(mcts, rng=rng, simulations=simulations, rollout_depth=rollout_depth, heuristic=scoring)
    if name == "random":
        def choose_random(state):
            moves = choices(state)
            return Decision(rng.choice(moves) if moves else None, 0)
        return choose_random
    raise ValueError(f"Unknown agent: {name}")
