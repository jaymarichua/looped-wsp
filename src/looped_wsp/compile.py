"""Helpers that write attention and ReLU FFN weights by formula."""

from __future__ import annotations

import numpy as np

from looped_wsp.transformer import BlockWeights


class FFNCompiler:
    """Allocate ReLU neurons that implement snapping and linear writes."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        self.d_model = d_model
        self.d_ff = d_ff
        self.W_1 = np.zeros((d_model, d_ff), dtype=np.float64)
        self.b_1 = np.zeros(d_ff, dtype=np.float64)
        self.W_2 = np.zeros((d_ff, d_model), dtype=np.float64)
        self.b_2 = np.zeros(d_model, dtype=np.float64)
        self.next_neuron = 0
        self.roles: list[str] = []

    def _alloc(self, role: str) -> int:
        if self.next_neuron >= self.d_ff:
            raise RuntimeError(f"FFN overflow while adding neuron for {role}")
        idx = self.next_neuron
        self.next_neuron += 1
        self.roles.append(role)
        return idx

    def add_relu(
        self,
        inputs: dict[int, float],
        bias: float,
        outputs: dict[int, float],
        role: str,
    ) -> int:
        idx = self._alloc(role)
        for dim, weight in inputs.items():
            self.W_1[dim, idx] += weight
        self.b_1[idx] += bias
        for dim, weight in outputs.items():
            self.W_2[idx, dim] += weight
        return idx

    def add_tau(
        self,
        inputs: dict[int, float],
        bias: float,
        outputs: dict[int, float],
        role: str,
    ) -> None:
        """Snap tau(z) = ReLU(z) - ReLU(z - 1) onto the listed output dims."""
        self.add_relu(inputs, bias, outputs, role=f"{role} [relu z]")
        neg = {dim: -weight for dim, weight in outputs.items()}
        self.add_relu(inputs, bias - 1.0, neg, role=f"{role} [relu z-1]")

    def add_clear(self, dim: int, role: str) -> None:
        """Write x <- 0 by adding ReLU(-x) - ReLU(x)."""
        self.add_relu({dim: -1.0}, 0.0, {dim: 1.0}, role=f"{role} [relu -x]")
        self.add_relu({dim: 1.0}, 0.0, {dim: -1.0}, role=f"{role} [relu x]")

    def add_linear_copy(self, src: int, dst: int, scale: float, role: str) -> None:
        """Add scale * src onto dst using ReLU(src) - ReLU(-src) = src."""
        self.add_relu({src: 1.0}, 0.0, {dst: scale}, role=f"{role} [relu src]")
        self.add_relu({src: -1.0}, 0.0, {dst: -scale}, role=f"{role} [relu -src]")


def empty_block(d_model: int, n_heads: int, d_k: int, d_ff: int) -> BlockWeights:
    return BlockWeights(
        W_Q=np.zeros((n_heads, d_model, d_k), dtype=np.float64),
        W_K=np.zeros((n_heads, d_model, d_k), dtype=np.float64),
        W_V=np.zeros((n_heads, d_model, d_k), dtype=np.float64),
        W_O=np.zeros((n_heads, d_k, d_model), dtype=np.float64),
        W_1=np.zeros((d_model, d_ff), dtype=np.float64),
        b_1=np.zeros(d_ff, dtype=np.float64),
        W_2=np.zeros((d_ff, d_model), dtype=np.float64),
        b_2=np.zeros(d_model, dtype=np.float64),
    )


def write_exact_lookup_1d(
    weights: BlockWeights,
    head: int,
    query_index_dim: int,
    key_index_dim: int,
    key_square_dim: int,
    const_dim: int,
    delta: float,
    scale: float,
    sqrt_dk: float,
) -> None:
    """Attend to the token whose integer index equals query_index + delta.

    Score is -scale * (k - (q + delta))^2 after the runtime multiplies by
    beta / sqrt(d_k). The query uses 2 * scale * sqrt(d_k) so the runtime
    scale cancels at beta = 1.
    """
    s = scale * sqrt_dk
    weights.W_Q[head, query_index_dim, 0] = 2.0 * s
    weights.W_Q[head, const_dim, 0] = 2.0 * s * delta
    weights.W_Q[head, const_dim, 1] = -s
    weights.W_K[head, key_index_dim, 0] = 1.0
    weights.W_K[head, key_square_dim, 1] = 1.0


def write_exact_lookup_2d(
    weights: BlockWeights,
    head: int,
    row_dim: int,
    col_dim: int,
    square_dim: int,
    const_dim: int,
    delta_row: float,
    delta_col: float,
    scale: float,
    sqrt_dk: float,
) -> None:
    """Attend to the grid cell at (row + delta_row, col + delta_col)."""
    s = scale * sqrt_dk
    weights.W_Q[head, row_dim, 0] = 2.0 * s
    weights.W_Q[head, const_dim, 0] = 2.0 * s * delta_row
    weights.W_Q[head, col_dim, 1] = 2.0 * s
    weights.W_Q[head, const_dim, 1] = 2.0 * s * delta_col
    weights.W_Q[head, const_dim, 2] = -s
    weights.W_K[head, row_dim, 0] = 1.0
    weights.W_K[head, col_dim, 1] = 1.0
    weights.W_K[head, square_dim, 2] = 1.0


def write_value_copy(
    weights: BlockWeights,
    head: int,
    src_dims: list[int],
    dst_dims: list[int],
) -> None:
    """Copy listed source hidden dims into listed destination dims."""
    if len(src_dims) > weights.d_k:
        raise ValueError("value copy width exceeds d_k")
    if len(src_dims) != len(dst_dims):
        raise ValueError("source and destination copy lists must match")
    for slot, (src, dst) in enumerate(zip(src_dims, dst_dims, strict=True)):
        weights.W_V[head, src, slot] = 1.0
        weights.W_O[head, slot, dst] = 1.0
