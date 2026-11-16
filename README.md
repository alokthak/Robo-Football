# Robo-Football

A two-player tactical football game on a 6×5 board, with adversarial search agents and reproducible benchmarks. The game, tests, and experiments run on Python 3.9+ and use the standard library.

## Run a match

From the repository root, run the following on macOS or Linux.

```sh
PYTHONPATH=src python3 -m robo_football.cli --a greedy --b alpha-beta --depth 2
PYTHONPATH=src python3 -m robo_football.cli --a mcts --b random --turns 12 --trace
```

To install the project locally, run `python3 -m pip install -e .`. You can then use the `robo-football` command in place of `PYTHONPATH=src python3 -m robo_football.cli`. Use `--help` for the agent names and options. For MCTS, set `--rollout-depth 0` to sample through the end of the match.

## Rules and design choices

Each side has four outfield players and a goalkeeper. Team A attacks toward row 5 and Team B attacks toward row 0. A starts with the ball. Turns alternate even when one side keeps possession.

```text
A 0–0 B | A to move | 80 turns left
 .   .  A0   .   .
A1   .   .   .  A2
 .  A3*  .  A4   .
 .  B3   .  B4   .
B1   .   .   .  B2
 .   .  B0   .   .
```

- The team with possession can dribble one square into an empty cell, pass along a row, column, or exact diagonal, or shoot from the opponent's two nearest rows. Only opponents can block a pass. A dribble ending adjacent to an opponent turns the ball over, including on diagonals. When several opponents qualify, the lowest-numbered opponent wins possession.
- The defending team repositions one player into an empty neighboring cell. A defensive move does not tackle the carrier. Goalkeepers move sideways on their goal lines on both repositioning moves and dribbles, and can pass after a save.
- A shot is saved when the opposing goalkeeper is at most one column away from the shooter. On a save the keeper takes possession. On a goal the board resets and the conceding team starts with its number 3 player in possession.
- A team with no legal action skips its turn. The match ends after 80 total turns by default. This gives each team 40 turns and bounds tournament and full-rollout costs. The higher score wins, with equal scores a draw.

## Agents

| Agent | Decision rule |
| --- | --- |
| Random | Uniform over the available moves. |
| Greedy | Highest evaluation after one move. |
| Minimax | Full depth-limited search, with depth measured in team turns. |
| Alpha-beta | Same evaluation, depth, and move order as minimax, with early cutoffs. |
| MCTS | UCT selection, uniform random rollouts, and a final move chosen by visit count. Uses match outcome at terminal states and a bounded heuristic value at limited rollout horizons. |

Both search heuristics give goals a weight of 100 and use the final match outcome at terminal states. The **position** heuristic values possession, forward progress and central columns. The **structure** heuristic values clear passing options and open shots while penalizing adjacent defenders. Scores are evaluated from the root team's perspective, and opponent turns minimize that score.

## Tests and experiments

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 experiments/run_experiments.py --output /tmp/robo-football-results
```

The experiment command writes per-game and summary CSVs, the pruning benchmark and board snapshots, and an SVG plot. The checked-in [results report](results/report.md) links to the data and explains the comparisons.

- [Game state and rules](src/robo_football/game.py)
- [Agent implementations](src/robo_football/agents.py)
- [Experiment runner](experiments/run_experiments.py)
