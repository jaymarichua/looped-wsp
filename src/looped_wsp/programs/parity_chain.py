"""Compile prefix-parity propagation into one shared looped transformer block."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from looped_wsp.compile import FFNCompiler, empty_block, write_exact_lookup_1d, write_value_copy
from looped_wsp.transformer import BlockWeights, LoopedTransformer

CONST, INDEX, INDEX2 = 0, 1, 2
BIT, IS_FIRST, PREFIX, BUF_PREV = 3, 4, 5, 6
D_MODEL = 7
N_HEADS = 1
D_K = 3
D_FF = 12
LOOKUP_SCALE = 100.0


@dataclass
class ParitySolution:
    bits: np.ndarray
    prefix: np.ndarray
    steps: int
    halted: bool
    hidden: np.ndarray


def compile_parity_weights() -> tuple[BlockWeights, dict[str, object]]:
    sqrt_dk = float(np.sqrt(D_K))
    weights = empty_block(D_MODEL, N_HEADS, D_K, D_FF)
    write_exact_lookup_1d(
        weights,
        head=0,
        query_index_dim=INDEX,
        key_index_dim=INDEX,
        key_square_dim=INDEX2,
        const_dim=CONST,
        delta=-1.0,
        scale=LOOKUP_SCALE,
        sqrt_dk=sqrt_dk,
    )
    write_value_copy(weights, 0, [PREFIX], [BUF_PREV])

    ffn = FFNCompiler(D_MODEL, D_FF)
    # Clear the previous prefix, then write the snapped update.
    ffn.add_clear(PREFIX, role="clear previous prefix parity")
    # First token: prefix = bit.
    ffn.add_tau({IS_FIRST: 2.0, BIT: 2.0}, -2.5, {PREFIX: 1.0}, role="prefix[0] = bit[0]")
    # Later tokens: prefix = bit XOR prev = ReLU(bit+prev) - 2 ReLU(bit+prev-1)
    # Only fire the XOR write when IS_FIRST is 0. Use (1 - is_first) by penalizing is_first.
    # XOR via two neurons is not a tau pair, so gate with a large is_first penalty on a
    # three-input construction:
    # z1 = bit + prev - 4*is_first; relu(z1) contributes +1
    # z2 = bit + prev - 1 - 4*is_first; relu(z2) contributes -2
    # When is_first=1 both z stay <= 0 for binary bits. When is_first=0 this is XOR.
    ffn.add_relu(
        {BIT: 1.0, BUF_PREV: 1.0, IS_FIRST: -4.0},
        0.0,
        {PREFIX: 1.0},
        role="xor relu(bit+prev)",
    )
    ffn.add_relu(
        {BIT: 1.0, BUF_PREV: 1.0, IS_FIRST: -4.0},
        -1.0,
        {PREFIX: -2.0},
        role="xor relu(bit+prev-1)",
    )
    ffn.add_clear(BUF_PREV, role="clear previous-parity buffer")
    # Remaining neurons stay unused zeros if D_FF is larger than needed.
    weights.W_1 = ffn.W_1
    weights.b_1 = ffn.b_1
    weights.W_2 = ffn.W_2
    weights.b_2 = ffn.b_2
    meta = {
        "d_model": D_MODEL,
        "n_heads": N_HEADS,
        "d_k": D_K,
        "d_ff": D_FF,
        "head_roles": [
            "head 0: exact lookup of the previous token; copy its prefix parity into the buffer"
        ],
        "ffn_roles": ffn.roles,
        "hidden_layout": [
            "0 const 1",
            "1 index",
            "2 index^2",
            "3 bit",
            "4 is_first",
            "5 prefix parity",
            "6 copied previous prefix parity",
        ],
        "neurons_used": ffn.next_neuron,
    }
    return weights, meta


def generate_bits(length: int, seed: int) -> np.ndarray:
    if length < 1:
        raise ValueError("length must be positive")
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=length, dtype=np.int64)


class ParityChainProgram:
    name = "parity"

    def __init__(self, beta: float = 1.0) -> None:
        weights, meta = compile_parity_weights()
        self.meta = meta
        self.model = LoopedTransformer(weights, beta=beta)

    def encode(self, bits: np.ndarray) -> np.ndarray:
        bits = np.asarray(bits, dtype=np.int64).reshape(-1)
        hidden = np.zeros((bits.shape[0], D_MODEL), dtype=np.float64)
        for i, bit in enumerate(bits):
            hidden[i, CONST] = 1.0
            hidden[i, INDEX] = float(i)
            hidden[i, INDEX2] = float(i * i)
            hidden[i, BIT] = float(int(bit) & 1)
            hidden[i, IS_FIRST] = 1.0 if i == 0 else 0.0
            hidden[i, PREFIX] = float(int(bit) & 1) if i == 0 else 0.0
        return hidden

    def decode(self, hidden: np.ndarray) -> np.ndarray:
        return (hidden[:, PREFIX] >= 0.5).astype(np.int64)

    def solve(self, bits: np.ndarray, max_steps: int | None = None) -> ParitySolution:
        bits = np.asarray(bits, dtype=np.int64).reshape(-1)
        hidden = self.encode(bits)
        limit = bits.shape[0] + 2 if max_steps is None else max_steps
        result = self.model.run(hidden, max_steps=limit, halt_atol=1e-7)
        return ParitySolution(
            bits=bits,
            prefix=self.decode(result.hidden),
            steps=result.steps,
            halted=result.halted,
            hidden=result.hidden,
        )
