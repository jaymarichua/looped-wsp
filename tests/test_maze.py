"""Maze BFS compiled weights must match an independent oracle."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from looped_wsp.oracles import maze_bfs
from looped_wsp.programs.maze_bfs import MazeBFSProgram, generate_maze


def _assert_shortest(program: MazeBFSProgram, size: int, seed: int) -> None:
    maze = generate_maze(size, seed)
    solution = program.solve(maze)
    oracle = maze_bfs(maze)
    assert oracle is not None
    assert solution.path is not None
    assert solution.path[0] == maze.start
    assert solution.path[-1] == maze.goal
    assert len(solution.path) == len(oracle)
    for i in range(len(solution.path) - 1):
        a = solution.path[i]
        b = solution.path[i + 1]
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
        assert maze.grid[b] != "#"


def test_maze_parameter_budget() -> None:
    program = MazeBFSProgram()
    assert program.model.count_parameters() < 20000
    assert program.model.d_model == 35
    assert program.model.n_heads == 4


def test_maze_small_medium_and_ood() -> None:
    program = MazeBFSProgram()
    for size, seeds in ((7, range(5)), (11, range(4)), (15, range(3))):
        for seed in seeds:
            _assert_shortest(program, size, seed)


def test_zero_weights_do_not_solve_maze() -> None:
    program = MazeBFSProgram()
    maze = generate_maze(7, seed=1)
    hidden = program.encode(maze)
    for mat in program.model.weights.matrices().values():
        mat[...] = 0.0
    result = program.model.run(hidden, max_steps=20)
    path, _marked = program.decode(maze, result.hidden)
    oracle = maze_bfs(maze)
    assert oracle is not None
    assert path != oracle


def test_maze_program_solve_calls_transformer_run() -> None:
    source = Path("src/looped_wsp/programs/maze_bfs.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    solve = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "MazeBFSProgram":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "solve":
                    solve = item
    assert solve is not None
    called = [
        n.func.attr
        for n in ast.walk(solve)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    ]
    assert "run" in called
    text = ast.get_source_segment(source, solve) or ""
    assert "deque" not in text
    assert "maze_bfs" not in text


def test_maze_encode_writes_positions_and_flags() -> None:
    maze = generate_maze(7, seed=0)
    hidden = MazeBFSProgram().encode(maze)
    assert hidden.shape == (49, 35)
    np.testing.assert_array_equal(hidden[:, 0], np.ones(49))
