"""Independent reference solvers used only for verification, never inside the transformer."""

from __future__ import annotations

from collections import deque

import numpy as np

from looped_wsp.programs.maze_bfs import GOAL, OPEN, START, Maze
from looped_wsp.programs.taint_reachability import TaintGraph

MAZE_MOVES = ((1, 0), (0, -1), (0, 1), (-1, 0))


def maze_bfs(maze: Maze) -> list[tuple[int, int]] | None:
    """Shortest path with the same down, left, right, up tie-break as the compiled block."""
    start = maze.start
    goal = maze.goal
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    queue: deque[tuple[int, int]] = deque([start])
    height, width = maze.grid.shape
    while queue:
        row, col = queue.popleft()
        if (row, col) == goal:
            path = [(row, col)]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])  # type: ignore[arg-type]
            path.reverse()
            return path
        for d_row, d_col in MAZE_MOVES:
            n_row, n_col = row + d_row, col + d_col
            if not (0 <= n_row < height and 0 <= n_col < width):
                continue
            if (n_row, n_col) in parent:
                continue
            cell = maze.grid[n_row, n_col]
            if cell not in (OPEN, START, GOAL):
                continue
            parent[(n_row, n_col)] = (row, col)
            queue.append((n_row, n_col))
    return None


def maze_distance_map(maze: Maze) -> np.ndarray:
    """Distance from the goal through open cells. Unreachable cells stay -1."""
    height, width = maze.grid.shape
    dist = np.full((height, width), -1, dtype=np.int32)
    goal = maze.goal
    dist[goal] = 0
    queue: deque[tuple[int, int]] = deque([goal])
    while queue:
        row, col = queue.popleft()
        for d_row, d_col in MAZE_MOVES:
            n_row, n_col = row + d_row, col + d_col
            if not (0 <= n_row < height and 0 <= n_col < width):
                continue
            if dist[n_row, n_col] != -1:
                continue
            cell = maze.grid[n_row, n_col]
            if cell not in (OPEN, START, GOAL):
                continue
            dist[n_row, n_col] = dist[row, col] + 1
            queue.append((n_row, n_col))
    return dist


def taint_reachability(graph: TaintGraph) -> dict[str, object]:
    """Directed reachability that stops at sanitizer and deny barriers."""
    n_nodes = len(graph.names)
    incoming: list[list[int]] = [[] for _ in range(n_nodes)]
    for src, dst in graph.edges:
        incoming[dst].append(src)

    tainted = [False] * n_nodes
    hops = [-1] * n_nodes
    queue: deque[int] = deque()
    for src in graph.sources:
        if src in graph.sanitizers or src in graph.denies:
            continue
        tainted[src] = True
        hops[src] = 0
        queue.append(src)

    while queue:
        node = queue.popleft()
        if node in graph.sanitizers or node in graph.denies:
            continue
        for dst in range(n_nodes):
            if node not in incoming[dst]:
                continue
            if tainted[dst]:
                continue
            if dst in graph.sanitizers or dst in graph.denies:
                continue
            tainted[dst] = True
            hops[dst] = hops[node] + 1
            queue.append(dst)

    reachable_sinks = []
    unreachable_sinks = []
    for sink in sorted(graph.sinks):
        record = {"index": sink, "name": graph.names[sink], "hops": hops[sink]}
        if tainted[sink]:
            reachable_sinks.append(record)
        else:
            unreachable_sinks.append(record)
    return {
        "tainted": tainted,
        "hops": hops,
        "reachable_sinks": reachable_sinks,
        "unreachable_sinks": unreachable_sinks,
    }


def prefix_parity(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.int64).reshape(-1)
    out = np.zeros_like(bits)
    running = 0
    for i, bit in enumerate(bits):
        running ^= int(bit) & 1
        out[i] = running
    return out
