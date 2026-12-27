"""Tests for the numpy looped transformer runtime."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from looped_wsp.transformer import BlockWeights, LoopedTransformer


def _identity_weights(
    d_model: int = 4, n_heads: int = 1, d_k: int = 2, d_ff: int = 3
) -> BlockWeights:
    return BlockWeights(
        W_Q=np.zeros((n_heads, d_model, d_k)),
        W_K=np.zeros((n_heads, d_model, d_k)),
        W_V=np.zeros((n_heads, d_model, d_k)),
        W_O=np.zeros((n_heads, d_k, d_model)),
        W_1=np.zeros((d_model, d_ff)),
        b_1=np.zeros(d_ff),
        W_2=np.zeros((d_ff, d_model)),
        b_2=np.zeros(d_model),
    )


def test_zero_block_is_fixed_point() -> None:
    model = LoopedTransformer(_identity_weights())
    hidden = np.arange(12, dtype=np.float64).reshape(3, 4)
    result = model.run(hidden, max_steps=5)
    assert result.halted
    assert result.steps == 1
    np.testing.assert_allclose(result.hidden, hidden)


def test_count_parameters_matches_matrix_sizes() -> None:
    weights = _identity_weights()
    model = LoopedTransformer(weights)
    expected = sum(mat.size for mat in weights.matrices().values())
    assert model.count_parameters() == expected
    report = model.sparsity_report()
    assert report["parameters"] == expected
    assert report["nonzero"] == 0
    assert len(report["heads"]) == 1
    assert len(report["neurons"]) == 3


def test_step_uses_attention_and_relu_ffn() -> None:
    weights = _identity_weights(d_model=2, n_heads=1, d_k=1, d_ff=1)
    weights.W_Q[0, 0, 0] = 1.0
    weights.W_K[0, 0, 0] = 1.0
    weights.W_V[0, 1, 0] = 1.0
    weights.W_O[0, 0, 1] = 1.0
    weights.W_1[1, 0] = 1.0
    weights.W_2[0, 0] = 1.0
    model = LoopedTransformer(weights, beta=8.0)
    hidden = np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float64)
    out = model.step(hidden)
    assert out.shape == hidden.shape
    assert not np.allclose(out, hidden)


def test_forward_source_has_no_graph_search() -> None:
    source = Path("src/looped_wsp/transformer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    banned = {"deque", "bfs", "dijkstra", "networkx"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id.lower() not in banned
        if isinstance(node, ast.Attribute):
            assert node.attr.lower() not in banned
