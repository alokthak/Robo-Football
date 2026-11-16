"""Immutable states and deterministic rules for Robo-Football."""

from dataclasses import dataclass, replace
from typing import Tuple

ROWS, COLS = 6, 5
DEFAULT_TURNS = 80
Cell = Tuple[int, int]
FORMATION_A = ((0, 2), (1, 0), (1, 4), (2, 1), (2, 3))
FORMATION = FORMATION_A + tuple((ROWS - 1 - row, col) for row, col in FORMATION_A)
DIRECTIONS = tuple(
    (dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)
)


@dataclass(frozen=True)
class State:
    positions: Tuple[Cell, ...] = FORMATION
    carrier: int = 3
    turn: int = 0
    score: Tuple[int, int] = (0, 0)
    remaining: int = DEFAULT_TURNS

    @property
    def terminal(self):
        return self.remaining == 0


@dataclass(frozen=True)
class Move:
    kind: str
    player: int
    destination: Cell = (-1, -1)
    receiver: int = -1


def team_players(team):
    return range(team * 5, team * 5 + 5)


def initial_state(turns=DEFAULT_TURNS):
    if turns < 1:
        raise ValueError("Turn budget must be positive")
    return State(remaining=turns)


def neighbors(cell):
    row, col = cell
    for dr, dc in DIRECTIONS:
        target = (row + dr, col + dc)
        if 0 <= target[0] < ROWS and 0 <= target[1] < COLS:
            yield target


def clear_pass(source, target, opponents):
    dr, dc = target[0] - source[0], target[1] - source[1]
    if (dr, dc) == (0, 0) or (dr and dc and abs(dr) != abs(dc)):
        return False
    step_r = (dr > 0) - (dr < 0)
    step_c = (dc > 0) - (dc < 0)
    return all(
        (source[0] + i * step_r, source[1] + i * step_c) not in opponents
        for i in range(1, max(abs(dr), abs(dc)))
    )


def legal_moves(state):
    if state.terminal:
        return ()
    attack = state.carrier // 5 == state.turn
    occupied = set(state.positions)
    players = (state.carrier,) if attack else team_players(state.turn)
    moves = []
    for player in players:
        source = state.positions[player]
        for target in neighbors(source):
            if target in occupied or (player % 5 == 0 and target[0] != source[0]):
                continue
            moves.append(Move("dribble" if attack else "reposition", player, target))
    if attack:
        source = state.positions[state.carrier]
        opponents = {state.positions[player] for player in team_players(1 - state.turn)}
        for teammate in team_players(state.turn):
            if clear_pass(source, state.positions[teammate], opponents):
                moves.append(Move("pass", state.carrier, receiver=teammate))
        attacking_rows = (4, 5) if state.turn == 0 else (0, 1)
        if source[0] in attacking_rows:
            moves.append(Move("shoot", state.carrier))
    return tuple(moves)


def apply_move(state, move):
    if move not in choices(state):
        raise ValueError(f"Illegal move: {move}")
    return advance(state, move)


def advance(state, move):
    """Apply a move already obtained from legal_moves."""
    next_team = 1 - state.turn
    positions, carrier, score = state.positions, state.carrier, state.score
    if move.kind in ("dribble", "reposition"):
        updated = list(positions)
        updated[move.player] = move.destination
        positions = tuple(updated)
        if move.kind == "dribble":
            adjacent = set(neighbors(move.destination))
            carrier = next(
                (p for p in team_players(next_team) if positions[p] in adjacent),
                carrier,
            )
    elif move.kind == "pass":
        carrier = move.receiver
    elif move.kind == "shoot":
        keeper = next_team * 5
        if abs(positions[keeper][1] - positions[carrier][1]) <= 1:
            carrier = keeper
        else:
            goals = list(score)
            goals[state.turn] += 1
            score = tuple(goals)
            positions, carrier = FORMATION, next_team * 5 + 3
    else:  # Forced skip when no legal move exists.
        if move.kind != "skip":
            raise ValueError(f"Unknown move type: {move.kind}")
    return replace(
        state, positions=positions, carrier=carrier, score=score,
        turn=next_team, remaining=state.remaining - 1,
    )


def choices(state):
    """Legal moves plus a forced skip for a blocked, nonterminal team."""
    if state.terminal:
        return ()
    return legal_moves(state) or (Move("skip", -1),)


def render(state):
    board = [[" . " for _ in range(COLS)] for _ in range(ROWS)]
    for player, (row, col) in enumerate(state.positions):
        team = "AB"[player // 5]
        board[row][col] = f"{team}{player % 5}{'*' if player == state.carrier else ' '}"
    header = f"A {state.score[0]}–{state.score[1]} B | {'AB'[state.turn]} to move | {state.remaining} turns left"
    return "\n".join([header] + [" ".join(row).rstrip() for row in board])
