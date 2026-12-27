"""Prefix-parity compiled weights must generalise across sequence length."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from looped_wsp.oracles import prefix_parity
from looped_wsp.programs.parity_chain import ParityChainProgram, generate_bits


def test_parity_short_and_ood_lengths() -> None:
    program = ParityChainProgram()
    for length in (1, 2, 8, 16, 32, 64, 128, 256):
        bits = generate_bits(length, seed=length + 9)
        solution = program.solve(bits)
        np.testing.assert_array_equal(solution.prefix, prefix_parity(bits))


def test_parity_all_zeros_and_ones() -> None:
    program = ParityChainProgram()
    zeros = np.zeros(40, dtype=np.int64)
    ones = np.ones(40, dtype=np.int64)
    np.testing.assert_array_equal(program.solve(zeros).prefix, prefix_parity(zeros))
    np.testing.assert_array_equal(program.solve(ones).prefix, prefix_parity(ones))


def test_parity_solve_uses_transformer_run() -> None:
    source = Path("src/looped_wsp/programs/parity_chain.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    solve = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "ParityChainProgram":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "solve":
                    solve = item
    assert solve is not None
    text = ast.get_source_segment(source, solve) or ""
    assert "self.model.run" in text
    assert "prefix_parity" not in text
