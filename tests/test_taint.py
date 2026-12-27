"""Taint and IAM compiled weights must match the reference oracle."""

from __future__ import annotations

import ast
from pathlib import Path

from looped_wsp.oracles import taint_reachability
from looped_wsp.programs.taint_reachability import (
    TaintReachabilityProgram,
    builtin_examples,
    generate_graph,
)


def test_builtin_graphs_match_oracle() -> None:
    program = TaintReachabilityProgram()
    for name, graph in builtin_examples().items():
        solution = program.solve(graph)
        oracle = taint_reachability(graph)
        assert solution.tainted == oracle["tainted"], name
        for sink in oracle["reachable_sinks"]:
            got = next(item for item in solution.reachable_sinks if item["name"] == sink["name"])
            assert got["hops"] == sink["hops"], name
        for sink in oracle["unreachable_sinks"]:
            names = [item["name"] for item in solution.unreachable_sinks]
            assert sink["name"] in names


def test_sanitizer_and_deny_negative_controls() -> None:
    program = TaintReachabilityProgram()
    examples = builtin_examples()
    blocked = program.solve(examples["iam_passrole_boundary"])
    assert blocked.reachable_sinks == []
    cleaned = program.solve(examples["appsec_sanitized"])
    assert cleaned.reachable_sinks == []
    opened = program.solve(examples["iam_passrole"])
    assert any(item["name"] == "worker_admin_policy" for item in opened.reachable_sinks)
    branched = program.solve(examples["appsec_branch_sanitizer"])
    assert any(item["name"] == "sql_execute" for item in branched.reachable_sinks)


def test_generated_graphs_including_larger_ood() -> None:
    program = TaintReachabilityProgram()
    for n_nodes in (8, 12, 16, 24, 32):
        graph = generate_graph(n_nodes, seed=3 * n_nodes)
        solution = program.solve(graph)
        oracle = taint_reachability(graph)
        assert solution.tainted == oracle["tainted"]


def test_taint_solve_uses_transformer_step() -> None:
    source = Path("src/looped_wsp/programs/taint_reachability.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    solve = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "TaintReachabilityProgram":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "solve":
                    solve = item
    assert solve is not None
    text = ast.get_source_segment(source, solve) or ""
    assert "self.model.step" in text
    assert "deque" not in text
    assert "taint_reachability" not in text
