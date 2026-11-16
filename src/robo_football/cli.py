"""Play and display agent matches from the command line."""

import argparse

from .agents import AGENT_NAMES, HEURISTICS, make_agent
from .game import DEFAULT_TURNS, advance, initial_state, render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", choices=AGENT_NAMES, default="greedy")
    parser.add_argument("--b", choices=AGENT_NAMES, default="alpha-beta")
    for team in ("a", "b"):
        parser.add_argument(f"--heuristic-{team}", choices=HEURISTICS, default="position")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--rollout-depth", type=int, default=12, help="Use 0 for full rollouts")
    parser.add_argument("--turns", type=int, default=DEFAULT_TURNS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trace", action="store_true", help="Print every move and board")
    args = parser.parse_args()
    if min(args.turns, args.depth, args.simulations) < 1 or args.rollout_depth < 0:
        parser.error("turns, depth and simulations must be positive and rollout depth nonnegative")
    agents = [
        make_agent(name, args.seed + team, args.depth, heuristic, args.simulations, args.rollout_depth or None)
        for team, (name, heuristic) in enumerate(((args.a, args.heuristic_a), (args.b, args.heuristic_b)))
    ]
    state = initial_state(args.turns)
    if args.trace:
        print(render(state))
    while not state.terminal:
        move = agents[state.turn](state).move
        if args.trace:
            print(f"\n{'AB'[state.turn]}: {move}")
        state = advance(state, move)
        if args.trace:
            print(render(state))
    a, b = state.score
    result = "draw" if a == b else ("A wins" if a > b else "B wins")
    print(f"A ({args.a}) {a}–{b} B ({args.b}) | {result}")


if __name__ == "__main__":
    main()
