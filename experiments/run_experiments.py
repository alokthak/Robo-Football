"""Reproduce the search benchmarks, tournaments, and Markdown report tables."""

import argparse
import csv
import random
import statistics
import sys
from pathlib import Path
from time import perf_counter

from robo_football.agents import make_agent, minimax, outcome, progress
from robo_football.game import advance, choices, initial_state, render


OPENING_SEED = 2026
DETERMINISTIC_MATCHUPS = {
    "greedy vs search": (("greedy", {}), ("alpha-beta", {"depth": 2})),
    "heuristic comparison": (
        ("alpha-beta", {"depth": 3}),
        ("alpha-beta", {"depth": 3, "heuristic": "structure"}),
    ),
    "depth 2 vs 1": (("alpha-beta", {"depth": 2}), ("alpha-beta", {"depth": 1})),
    "depth 3 vs 1": (("alpha-beta", {"depth": 3}), ("alpha-beta", {"depth": 1})),
    "depth 3 vs 2": (("alpha-beta", {"depth": 3}), ("alpha-beta", {"depth": 2})),
}
MATCHUPS = {
    **DETERMINISTIC_MATCHUPS,
    "limited MCTS vs alpha-beta": (("mcts", {}), ("alpha-beta", {"depth": 3})),
    "full MCTS vs limited MCTS": (("mcts", {"rollout_depth": None}), ("mcts", {})),
    "limited MCTS vs random": (("mcts", {}), ("random", {})),
}


def opening(seed, plies):
    rng = random.Random(seed)
    state = initial_state()
    for _ in range(plies):
        state = advance(state, rng.choice(choices(state)))
    return state


def tactical_openings(count):
    """Find scoreless positions with an available move that threatens a goal."""
    samples = []
    seed = OPENING_SEED + 10_000
    while len(samples) < count:
        rng = random.Random(seed)
        state = initial_state()
        for plies in range(1, 51):
            state = advance(state, rng.choice(choices(state)))
            if state.score != (0, 0):
                break
            if state.carrier // 5 != state.turn:
                continue
            moves = choices(state)
            keeper_col = state.positions[(1 - state.turn) * 5][1]
            if any(move.kind == "shoot" for move in moves):
                if abs(keeper_col - state.positions[state.carrier][1]) > 1:
                    continue
            for move in moves:
                if move.kind not in ("dribble", "pass"):
                    continue
                successor = advance(state, move)
                row, col = successor.positions[successor.carrier]
                if (successor.carrier // 5 == state.turn
                        and progress(row, state.turn) >= 4 and abs(keeper_col - col) > 1):
                    samples.append((seed, plies, state))
                    break
            else:
                continue
            break
        seed += 1
    return samples


def benchmark(repeats):
    positions = {"kickoff + 4": opening(2, 4), "kickoff + 7": opening(5, 7)}
    rows = []
    for label, state in positions.items():
        for depth in (1, 2, 3, 4):
            baseline = minimax(state, depth)
            for pruning in (False, True):
                times = []
                for _ in range(repeats):
                    start = perf_counter()
                    result = minimax(state, depth, pruning=pruning)
                    times.append((perf_counter() - start) * 1000)
                assert (result.move, result.value) == (baseline.move, baseline.value)
                rows.append(dict(
                    position=label, depth=depth, agent="alpha-beta" if pruning else "minimax",
                    expanded=result.expanded, visited=result.visited,
                    median_ms=f"{statistics.median(times):.4f}", value=result.value,
                    move=str(result.move),
                ))
    return rows, positions


def tournament(matchup, pair, states):
    rows = []
    for index, (seed, plies, start) in enumerate(states):
        for left_team in (0, 1):
            agents = [None, None]
            for offset, (name, options) in enumerate(pair):
                team = left_team if offset == 0 else 1 - left_team
                agents[team] = make_agent(name, seed=4200 + 2 * index + offset, **options)

            state = start
            seconds = [0.0, 0.0]
            turns = [0, 0]
            shots = [0, 0]
            turnovers = [0, 0]
            while not state.terminal:
                team = state.turn
                begin = perf_counter()
                move = agents[team](state).move
                seconds[team] += perf_counter() - begin
                turns[team] += 1
                shots[team] += move.kind == "shoot"
                state = advance(state, move)
                turnovers[team] += move.kind == "dribble" and state.carrier // 5 != team

            right_team = 1 - left_team
            rows.append(dict(
                matchup=matchup, opening=index + 1, opening_seed=seed,
                opening_plies=plies, opening_a_goals=start.score[0],
                opening_b_goals=start.score[1], left_side="AB"[left_team],
                left_goals=state.score[left_team], right_goals=state.score[right_team],
                left_result=outcome(state, left_team),
                left_ms_per_turn=f"{seconds[left_team] * 1000 / turns[left_team]:.4f}",
                right_ms_per_turn=f"{seconds[right_team] * 1000 / turns[right_team]:.4f}",
                left_shots=shots[left_team], right_shots=shots[right_team],
                left_dribble_turnovers=turnovers[left_team],
                right_dribble_turnovers=turnovers[right_team],
            ))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(tournaments):
    rows = []
    for matchup in dict.fromkeys(row["matchup"] for row in tournaments):
        games = [game for game in tournaments if game["matchup"] == matchup]
        outcomes = [game["left_result"] for game in games]
        wins, losses, draws = (outcomes.count(value) for value in (1, -1, 0))
        rows.append(dict(
            matchup=matchup, games=len(games), wins=wins, losses=losses, draws=draws,
            win_pct=f"{100 * wins / len(games):.1f}", loss_pct=f"{100 * losses / len(games):.1f}",
            draw_pct=f"{100 * draws / len(games):.1f}",
            left_ms=f"{statistics.median(float(g['left_ms_per_turn']) for g in games):.3f}",
            right_ms=f"{statistics.median(float(g['right_ms_per_turn']) for g in games):.3f}",
            left_shots=sum(g["left_shots"] for g in games), right_shots=sum(g["right_shots"] for g in games),
            left_turnovers=sum(g["left_dribble_turnovers"] for g in games),
            right_turnovers=sum(g["right_dribble_turnovers"] for g in games),
        ))
    return rows


def write_chart(path, rows):
    """Render the expansion counts as a GitHub-compatible SVG line chart."""
    import math
    from html import escape

    colors = {"minimax": "#c06019", "alpha-beta": "#2467c0"}
    max_power = math.ceil(math.log10(max(r["expanded"] for r in rows)))
    top, height = 55, 225

    def y(count):
        return top + height * (1 - math.log10(count) / max_power)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 375" role="img">',
        "<title>Expanded nodes by search depth on two positions</title>",
        '<rect width="760" height="375" fill="white"/>',
        '<g font-family="sans-serif" font-size="14" fill="#263648">',
        '<text x="385" y="22" text-anchor="middle">Expanded nodes by search depth (log scale)</text>',
    ]
    for panel, label in enumerate(dict.fromkeys(row["position"] for row in rows)):
        start = 60 + 365 * panel
        svg.append(f'<text x="{start + 140}" y="44" text-anchor="middle">{escape(label)}</text>')
        for power in range(max_power + 1):
            line_y = y(10 ** power)
            svg.append(f'<path d="M{start},{line_y} h280" stroke="#d4dbe4"/>')
            svg.append(f'<text x="{start - 8}" y="{line_y + 4}" text-anchor="end">{10 ** power}</text>')
        for depth in range(1, 5):
            svg.append(f'<text x="{start + 15 + 83 * (depth - 1)}" y="302" text-anchor="middle">{depth}</text>')
        for agent, color in colors.items():
            points = [
                (start + 15 + 83 * (r["depth"] - 1), y(r["expanded"]))
                for r in rows if r["position"] == label and r["agent"] == agent
            ]
            coords = " ".join(f"{x},{point_y}" for x, point_y in points)
            svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
            svg.extend(f'<circle cx="{x}" cy="{point_y}" r="4" fill="{color}"/>' for x, point_y in points)
    svg.append('<text x="385" y="326" text-anchor="middle">Search depth (plies)</text>')
    for index, (agent, color) in enumerate(colors.items()):
        x = 270 + 120 * index
        svg.append(f'<path d="M{x},352 h24" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<text x="{x + 32}" y="357">{agent}</text>')
    svg.append("</g></svg>")
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--openings", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if min(args.openings, args.repeats) < 1:
        parser.error("openings and repeats must be positive")
    data = args.output / "data"
    figures = args.output / "figures"
    for folder in (data, figures):
        folder.mkdir(parents=True, exist_ok=True)

    benchmarks, positions = benchmark(args.repeats)
    write_csv(data / "pruning.csv", benchmarks)
    write_chart(figures / "pruning.svg", benchmarks)
    (data / "positions.txt").write_text(
        "\n\n".join(f"{label}\n{render(state)}" for label, state in positions.items()) + "\n",
        encoding="utf-8",
    )
    states = [
        (OPENING_SEED + i, 4 + i % 4, opening(OPENING_SEED + i, 4 + i % 4))
        for i in range(args.openings)
    ]
    games = []
    for matchup, agents in MATCHUPS.items():
        print(f"Running {matchup}", file=sys.stderr, flush=True)
        games.extend(tournament(matchup, agents, states))
    write_csv(data / "games.csv", games)
    write_csv(data / "tournaments.csv", summarize(games))

    tactics = tactical_openings(args.openings)
    tactical_games = []
    for matchup, agents in DETERMINISTIC_MATCHUPS.items():
        print(f"Running {matchup} from tactical openings", file=sys.stderr, flush=True)
        tactical_games.extend(tournament(matchup, agents, tactics))
    write_csv(data / "tactical_games.csv", tactical_games)
    write_csv(data / "tactical_tournaments.csv", summarize(tactical_games))


if __name__ == "__main__":
    main()
