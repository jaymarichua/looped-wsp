"""Command-line interface for compiled looped weight-space programs."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence

import numpy as np

from looped_wsp.oracles import maze_bfs, prefix_parity, taint_reachability
from looped_wsp.programs.maze_bfs import MazeBFSProgram, generate_maze
from looped_wsp.programs.parity_chain import ParityChainProgram, generate_bits
from looped_wsp.programs.taint_reachability import (
    TaintReachabilityProgram,
    builtin_examples,
    generate_graph,
)


def _print_inspect(program_name: str) -> int:
    if program_name == "maze":
        program = MazeBFSProgram()
    elif program_name == "taint":
        program = TaintReachabilityProgram()
    elif program_name == "parity":
        program = ParityChainProgram()
    else:
        raise ValueError(f"unknown program {program_name}")
    report = program.model.sparsity_report()
    meta = program.meta
    print(f"program: {program_name}")
    print(f"d_model: {report['d_model']}")
    print(f"n_heads: {report['n_heads']}")
    print(f"d_k: {report['d_k']}")
    print(f"d_ff: {report['d_ff']}")
    print(f"parameters: {report['parameters']}")
    print(f"nonzero_weights: {report['nonzero']}")
    print("hidden layout:")
    for line in meta["hidden_layout"]:
        print(f"  {line}")
    print("attention heads:")
    for line in meta["head_roles"]:
        print(f"  {line}")
    print("ffn neurons:")
    for i, line in enumerate(meta["ffn_roles"]):
        print(f"  neuron {i}: {line}")
    print("per-head nonzero counts:")
    for head in report["heads"]:
        print(
            "  head {head}: W_Q {W_Q_nonzero} W_K {W_K_nonzero} "
            "W_V {W_V_nonzero} W_O {W_O_nonzero}".format(**head)
        )
    return 0


def _bench_maze(program: MazeBFSProgram) -> dict[str, object]:
    sizes = (("small", 7, 4), ("medium", 11, 4), ("ood", 15, 3))
    rows = []
    correct = 0
    total = 0
    steps = []
    t0 = time.perf_counter()
    for label, size, n_mazes in sizes:
        for i in range(n_mazes):
            maze = generate_maze(size, seed=1000 + 17 * size + i)
            solution = program.solve(maze)
            oracle = maze_bfs(maze)
            ok = _maze_match(solution.path, oracle)
            correct += int(ok)
            total += 1
            steps.append(solution.steps)
            path_len = None if oracle is None else len(oracle) - 1
            rows.append((label, size, i, ok, solution.steps, path_len))
    elapsed = time.perf_counter() - t0
    return {
        "name": "maze",
        "parameters": program.model.count_parameters(),
        "nonzero": program.model.count_nonzero(),
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "mean_steps": float(np.mean(steps)),
        "seconds": elapsed,
        "rows": rows,
    }


def _maze_match(path: list[tuple[int, int]] | None, oracle: list[tuple[int, int]] | None) -> bool:
    if path is None or oracle is None:
        return path is None and oracle is None
    if path[0] != oracle[0] or path[-1] != oracle[-1]:
        return False
    if len(path) != len(oracle):
        return False
    for i in range(len(path) - 1):
        a = path[i]
        b = path[i + 1]
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            return False
    return True


def _bench_taint(program: TaintReachabilityProgram) -> dict[str, object]:
    graphs = list(builtin_examples().values())
    graphs.extend(generate_graph(n, seed=50 + n) for n in (8, 16, 32))
    correct = 0
    steps = []
    t0 = time.perf_counter()
    for graph in graphs:
        solution = program.solve(graph)
        oracle = taint_reachability(graph)
        ok = solution.tainted == oracle["tainted"]
        if ok:
            for sink in oracle["reachable_sinks"]:
                match = next(
                    item for item in solution.reachable_sinks if item["name"] == sink["name"]
                )
                if match["hops"] != sink["hops"]:
                    ok = False
        correct += int(ok)
        steps.append(solution.steps)
    elapsed = time.perf_counter() - t0
    total = len(graphs)
    return {
        "name": "taint",
        "parameters": program.model.count_parameters(),
        "nonzero": program.model.count_nonzero(),
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "mean_steps": float(np.mean(steps)),
        "seconds": elapsed,
    }


def _bench_parity(program: ParityChainProgram) -> dict[str, object]:
    lengths = (("small", 16, 4), ("medium", 64, 3), ("ood", 256, 2))
    correct = 0
    total = 0
    steps = []
    t0 = time.perf_counter()
    for _label, length, n_seq in lengths:
        for i in range(n_seq):
            bits = generate_bits(length, seed=7 * length + i)
            solution = program.solve(bits)
            oracle = prefix_parity(bits)
            ok = bool(np.array_equal(solution.prefix, oracle))
            correct += int(ok)
            total += 1
            steps.append(solution.steps)
    elapsed = time.perf_counter() - t0
    return {
        "name": "parity",
        "parameters": program.model.count_parameters(),
        "nonzero": program.model.count_nonzero(),
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "mean_steps": float(np.mean(steps)),
        "seconds": elapsed,
    }


def cmd_bench(_args: argparse.Namespace) -> int:
    print("looped-wsp bench")
    print(
        f"{'program':<8} {'params':>8} {'nonzero':>8} {'acc':>8} "
        f"{'exact':>9} {'steps':>8} {'seconds':>9}"
    )
    reports = [
        _bench_maze(MazeBFSProgram()),
        _bench_taint(TaintReachabilityProgram()),
        _bench_parity(ParityChainProgram()),
    ]
    all_ok = True
    for report in reports:
        acc = 100.0 * float(report["accuracy"])
        exact = f"{report['correct']}/{report['total']}"
        print(
            f"{report['name']:<8} {report['parameters']:8d} {report['nonzero']:8d} "
            f"{acc:7.1f}% {exact:>9} {report['mean_steps']:8.1f} {report['seconds']:9.3f}"
        )
        if report["correct"] != report["total"]:
            all_ok = False
    return 0 if all_ok else 1


def cmd_inspect(args: argparse.Namespace) -> int:
    return _print_inspect(args.program)


def cmd_solve_maze(args: argparse.Namespace) -> int:
    maze = generate_maze(args.size, args.seed)
    program = MazeBFSProgram()
    solution = program.solve(maze)
    oracle = maze_bfs(maze)
    print(f"size: {args.size}")
    print(f"seed: {args.seed}")
    print(f"parameters: {program.model.count_parameters()}")
    print(f"nonzero_weights: {program.model.count_nonzero()}")
    print(f"loops: {solution.steps}")
    print(f"halted: {solution.halted}")
    print(program.render(solution))
    if solution.path is None:
        print("path: none")
        return 1
    print(f"path_length: {len(solution.path) - 1}")
    print("path: " + " -> ".join(f"({r},{c})" for r, c in solution.path))
    if not _maze_match(solution.path, oracle):
        print("oracle_match: no")
        return 1
    print("oracle_match: yes")
    return 0


def cmd_check_taint(args: argparse.Namespace) -> int:
    examples = builtin_examples()
    if args.example not in examples:
        print("unknown example. available:")
        for name in examples:
            print(f"  {name}")
        return 2
    graph = examples[args.example]
    program = TaintReachabilityProgram()
    solution = program.solve(graph)
    oracle = taint_reachability(graph)
    print(f"example: {args.example}")
    print(f"title: {graph.title}")
    print(f"nodes: {len(graph.names)}")
    print(f"edges: {len(graph.edges)}")
    print(f"parameters: {program.model.count_parameters()}")
    print(f"nonzero_weights: {program.model.count_nonzero()}")
    print(f"loops: {solution.steps}")
    print(f"halted: {solution.halted}")
    print("reachable sinks:")
    if not solution.reachable_sinks:
        print("  none")
    for sink in solution.reachable_sinks:
        print(f"  {sink['name']} hops={sink['hops']}")
    print("unreachable sinks:")
    if not solution.unreachable_sinks:
        print("  none")
    for sink in solution.unreachable_sinks:
        print(f"  {sink['name']}")
    match = solution.tainted == oracle["tainted"]
    print(f"oracle_match: {'yes' if match else 'no'}")
    return 0 if match else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="looped-wsp",
        description="Compiled looped transformers for exact algorithmic reasoning.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("bench", help="run maze, taint, and parity benchmarks")
    bench.set_defaults(func=cmd_bench)

    inspect = sub.add_parser("inspect", help="print block dimensions and circuit roles")
    inspect.add_argument("--program", required=True, choices=("maze", "taint", "parity"))
    inspect.set_defaults(func=cmd_inspect)

    solve = sub.add_parser("solve-maze", help="generate and solve a maze with compiled weights")
    solve.add_argument("--size", type=int, default=11)
    solve.add_argument("--seed", type=int, default=42)
    solve.set_defaults(func=cmd_solve_maze)

    taint = sub.add_parser("check-taint", help="run a built-in taint or IAM graph")
    taint.add_argument("--example", default="iam_passrole")
    taint.set_defaults(func=cmd_check_taint)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
