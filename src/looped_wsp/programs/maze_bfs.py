"""Compile grid-maze BFS into one shared looped transformer block."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from looped_wsp.compile import FFNCompiler, empty_block, write_exact_lookup_2d, write_value_copy
from looped_wsp.transformer import BlockWeights, LoopedTransformer, RunResult

WALL = "#"
OPEN = " "
START = "S"
GOAL = "G"
PATH = "o"

CONST, ROW, COL, SQUARE = 0, 1, 2, 3
WALL_F, START_F, GOAL_F = 4, 5, 6
M0, M1, M2 = 7, 8, 9
PTR_DOWN, PTR_LEFT, PTR_RIGHT, PTR_UP = 10, 11, 12, 13
ON_PATH = 14
BUF0 = 15
D_MODEL = 35
N_HEADS = 4
D_K = 5
D_FF = 86
LOOKUP_SCALE = 100.0

# Direction order matches the paper tie-break: down, left, right, up.
DIRECTIONS = (
    ("down", 1, 0, PTR_DOWN, PTR_UP),
    ("left", 0, -1, PTR_LEFT, PTR_RIGHT),
    ("right", 0, 1, PTR_RIGHT, PTR_LEFT),
    ("up", -1, 0, PTR_UP, PTR_DOWN),
)
RESIDUE = (M0, M1, M2)


@dataclass
class Maze:
    grid: np.ndarray
    start: tuple[int, int]
    goal: tuple[int, int]

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])

    @property
    def n_cells(self) -> int:
        return self.height * self.width


@dataclass
class MazeSolution:
    maze: Maze
    path: list[tuple[int, int]] | None
    marked: np.ndarray
    steps: int
    halted: bool
    hidden: np.ndarray


def generate_maze(size: int, seed: int, wall_prob: float = 0.28) -> Maze:
    """Generate a solvable HxW maze with border walls, start, and goal."""
    if size < 5:
        raise ValueError("maze size must be at least 5")
    rng = np.random.default_rng(seed)
    for _ in range(256):
        grid = np.full((size, size), WALL, dtype="<U1")
        interior = grid[1:-1, 1:-1]
        interior[:] = OPEN
        mask = rng.random(interior.shape) < wall_prob
        interior[mask] = WALL
        start = (1, 1)
        goal = (size - 2, size - 2)
        grid[start] = START
        grid[goal] = GOAL
        maze = Maze(grid=grid, start=start, goal=goal)
        if _open_path_exists(maze):
            return maze
    raise RuntimeError(f"failed to generate a solvable maze of size {size}")


def _open_path_exists(maze: Maze) -> bool:
    seen = {maze.start}
    stack = [maze.start]
    while stack:
        row, col = stack.pop()
        if (row, col) == maze.goal:
            return True
        for d_row, d_col, _, _ in ((1, 0, 0, 0), (0, -1, 0, 0), (0, 1, 0, 0), (-1, 0, 0, 0)):
            n_row, n_col = row + d_row, col + d_col
            if not (0 <= n_row < maze.height and 0 <= n_col < maze.width):
                continue
            if (n_row, n_col) in seen:
                continue
            if maze.grid[n_row, n_col] == WALL:
                continue
            seen.add((n_row, n_col))
            stack.append((n_row, n_col))
    return False


def compile_maze_weights() -> tuple[BlockWeights, dict[str, object]]:
    sqrt_dk = float(np.sqrt(D_K))
    weights = empty_block(D_MODEL, N_HEADS, D_K, D_FF)
    head_roles = []
    for head, (name, d_row, d_col, _ptr, opposite) in enumerate(DIRECTIONS):
        write_exact_lookup_2d(
            weights,
            head=head,
            row_dim=ROW,
            col_dim=COL,
            square_dim=SQUARE,
            const_dim=CONST,
            delta_row=d_row,
            delta_col=d_col,
            scale=LOOKUP_SCALE,
            sqrt_dk=sqrt_dk,
        )
        src = [M0, M1, M2, opposite, ON_PATH]
        dst = [BUF0 + 5 * head + i for i in range(5)]
        write_value_copy(weights, head, src, dst)
        head_roles.append(
            f"head {head}: exact lookup of the {name} neighbor; "
            f"copy residues, opposite pointer, and path flag into the buffer"
        )

    ffn = FFNCompiler(D_MODEL, D_FF)
    visited_inputs = {WALL_F: -8.0, M0: -8.0, M1: -8.0, M2: -8.0}
    for k in range(3):
        inputs = dict(visited_inputs)
        for head in range(N_HEADS):
            inputs[BUF0 + 5 * head + k] = 2.0
        target = RESIDUE[(k + 1) % 3]
        ffn.add_tau(inputs, -0.5, {target: 1.0}, role=f"wave residue {k} -> {(k + 1) % 3}")

    for j, (name, _dr, _dc, ptr_dim, _opp) in enumerate(DIRECTIONS):
        ffn.add_clear(ptr_dim, role=f"clear previous {name} pointer")
        for k in range(3):
            inputs = {RESIDUE[k]: 2.0, BUF0 + 5 * j + ((k - 1) % 3): 2.0}
            for earlier in range(j):
                inputs[BUF0 + 5 * earlier + ((k - 1) % 3)] = (
                    inputs.get(BUF0 + 5 * earlier + ((k - 1) % 3), 0.0) - 2.0
                )
            ffn.add_tau(
                inputs,
                -2.5,
                {ptr_dim: 1.0},
                role=f"pointer {name} if residue {k} and neighbor residue {(k - 1) % 3}",
            )

    for head, (name, _dr, _dc, _ptr, _opp) in enumerate(DIRECTIONS):
        inputs = {
            BUF0 + 5 * head + 4: 2.0,
            BUF0 + 5 * head + 3: 2.0,
            ON_PATH: -2.0,
        }
        ffn.add_tau(inputs, -2.5, {ON_PATH: 1.0}, role=f"path grows from {name} neighbor")

    for dim in range(BUF0, D_MODEL):
        ffn.add_clear(dim, role=f"clear buffer dim {dim}")

    if ffn.next_neuron != D_FF:
        raise RuntimeError(f"maze FFN used {ffn.next_neuron} neurons, expected {D_FF}")

    weights.W_1 = ffn.W_1
    weights.b_1 = ffn.b_1
    weights.W_2 = ffn.W_2
    weights.b_2 = ffn.b_2
    meta = {
        "d_model": D_MODEL,
        "n_heads": N_HEADS,
        "d_k": D_K,
        "d_ff": D_FF,
        "head_roles": head_roles,
        "ffn_roles": ffn.roles,
        "hidden_layout": [
            "0 const 1",
            "1 row",
            "2 col",
            "3 row^2+col^2",
            "4 wall",
            "5 start",
            "6 goal",
            "7-9 distance-to-goal residue flags",
            "10-13 pointer flags down/left/right/up",
            "14 on-path flag",
            "15-34 neighbor buffer, five flags per direction",
        ],
    }
    return weights, meta


class MazeBFSProgram:
    name = "maze"

    def __init__(self, beta: float = 1.0) -> None:
        weights, meta = compile_maze_weights()
        self.meta = meta
        self.model = LoopedTransformer(weights, beta=beta)

    def encode(self, maze: Maze) -> np.ndarray:
        hidden = np.zeros((maze.n_cells, D_MODEL), dtype=np.float64)
        for row in range(maze.height):
            for col in range(maze.width):
                idx = row * maze.width + col
                cell = maze.grid[row, col]
                hidden[idx, CONST] = 1.0
                hidden[idx, ROW] = float(row)
                hidden[idx, COL] = float(col)
                hidden[idx, SQUARE] = float(row * row + col * col)
                hidden[idx, WALL_F] = 1.0 if cell == WALL else 0.0
                hidden[idx, START_F] = 1.0 if cell == START else 0.0
                hidden[idx, GOAL_F] = 1.0 if cell == GOAL else 0.0
                if cell == GOAL:
                    hidden[idx, M0] = 1.0
                if cell == START:
                    hidden[idx, ON_PATH] = 1.0
        return hidden

    def decode(
        self, maze: Maze, hidden: np.ndarray
    ) -> tuple[list[tuple[int, int]] | None, np.ndarray]:
        marked = maze.grid.copy()
        path_flags = hidden[:, ON_PATH]
        for row in range(maze.height):
            for col in range(maze.width):
                idx = row * maze.width + col
                if maze.grid[row, col] == OPEN and path_flags[idx] >= 0.5:
                    marked[row, col] = PATH
        path = self._follow_pointers(maze, hidden)
        return path, marked

    def _follow_pointers(
        self, maze: Maze, hidden: np.ndarray
    ) -> list[tuple[int, int]] | None:
        start_idx = maze.start[0] * maze.width + maze.start[1]
        if maze.start == maze.goal:
            return [maze.start]
        if hidden[start_idx, M0] + hidden[start_idx, M1] + hidden[start_idx, M2] < 0.5:
            return None
        path = [maze.start]
        seen = {maze.start}
        row, col = maze.start
        for _ in range(maze.n_cells):
            idx = row * maze.width + col
            chosen = None
            for _name, d_row, d_col, ptr_dim, _opp in DIRECTIONS:
                if hidden[idx, ptr_dim] >= 0.5:
                    chosen = (row + d_row, col + d_col)
                    break
            if chosen is None:
                return None
            if chosen in seen:
                return None
            path.append(chosen)
            seen.add(chosen)
            if chosen == maze.goal:
                return path
            row, col = chosen
        return None

    def solve(self, maze: Maze, max_steps: int | None = None) -> MazeSolution:
        hidden = self.encode(maze)
        steps = 2 * maze.n_cells if max_steps is None else max_steps
        result: RunResult = self.model.run(hidden, max_steps=steps, halt_atol=1e-7)
        path, marked = self.decode(maze, result.hidden)
        return MazeSolution(
            maze=maze,
            path=path,
            marked=marked,
            steps=result.steps,
            halted=result.halted,
            hidden=result.hidden,
        )

    def render(self, solution: MazeSolution) -> str:
        lines = ["".join(row.tolist()) for row in solution.marked]
        return "\n".join(lines)


def circuit_roles() -> dict[str, object]:
    _weights, meta = compile_maze_weights()
    return meta
