"""Numpy looped transformer with a shared residual attention + ReLU FFN block."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _hardmax(scores: np.ndarray) -> np.ndarray:
    winners = np.argmax(scores, axis=-1)
    out = np.zeros_like(scores)
    rows = np.arange(scores.shape[0])[:, None]
    out[rows, winners] = 1.0
    return out


@dataclass
class BlockWeights:
    """Explicit matrices of one shared transformer block."""

    W_Q: np.ndarray
    W_K: np.ndarray
    W_V: np.ndarray
    W_O: np.ndarray
    W_1: np.ndarray
    b_1: np.ndarray
    W_2: np.ndarray
    b_2: np.ndarray

    def __post_init__(self) -> None:
        self.W_Q = np.asarray(self.W_Q, dtype=np.float64)
        self.W_K = np.asarray(self.W_K, dtype=np.float64)
        self.W_V = np.asarray(self.W_V, dtype=np.float64)
        self.W_O = np.asarray(self.W_O, dtype=np.float64)
        self.W_1 = np.asarray(self.W_1, dtype=np.float64)
        self.b_1 = np.asarray(self.b_1, dtype=np.float64)
        self.W_2 = np.asarray(self.W_2, dtype=np.float64)
        self.b_2 = np.asarray(self.b_2, dtype=np.float64)
        n_heads, d_model, d_k = self.W_Q.shape
        if self.W_K.shape != (n_heads, d_model, d_k):
            raise ValueError("W_K shape must match W_Q")
        if self.W_V.shape != (n_heads, d_model, d_k):
            raise ValueError("W_V shape must match W_Q")
        if self.W_O.shape != (n_heads, d_k, d_model):
            raise ValueError("W_O must have shape (n_heads, d_k, d_model)")
        d_ff = self.W_1.shape[1]
        if self.W_1.shape[0] != d_model:
            raise ValueError("W_1 rows must equal d_model")
        if self.b_1.shape != (d_ff,):
            raise ValueError("b_1 must have shape (d_ff,)")
        if self.W_2.shape != (d_ff, d_model):
            raise ValueError("W_2 must have shape (d_ff, d_model)")
        if self.b_2.shape != (d_model,):
            raise ValueError("b_2 must have shape (d_model,)")

    @property
    def n_heads(self) -> int:
        return int(self.W_Q.shape[0])

    @property
    def d_model(self) -> int:
        return int(self.W_Q.shape[1])

    @property
    def d_k(self) -> int:
        return int(self.W_Q.shape[2])

    @property
    def d_ff(self) -> int:
        return int(self.W_1.shape[1])

    def matrices(self) -> dict[str, np.ndarray]:
        return {
            "W_Q": self.W_Q,
            "W_K": self.W_K,
            "W_V": self.W_V,
            "W_O": self.W_O,
            "W_1": self.W_1,
            "b_1": self.b_1,
            "W_2": self.W_2,
            "b_2": self.b_2,
        }


@dataclass
class RunResult:
    hidden: np.ndarray
    steps: int
    halted: bool
    residuals: list[float] = field(default_factory=list)


class LoopedTransformer:
    """Apply one shared residual block until a fixed point or max_steps."""

    def __init__(
        self,
        weights: BlockWeights,
        beta: float = 1.0,
        hardmax: bool = False,
        causal: bool = False,
    ) -> None:
        self.weights = weights
        self.beta = float(beta)
        self.hardmax = bool(hardmax)
        self.causal = bool(causal)

    @property
    def d_model(self) -> int:
        return self.weights.d_model

    @property
    def n_heads(self) -> int:
        return self.weights.n_heads

    @property
    def d_k(self) -> int:
        return self.weights.d_k

    @property
    def d_ff(self) -> int:
        return self.weights.d_ff

    def count_parameters(self) -> int:
        return int(sum(mat.size for mat in self.weights.matrices().values()))

    def count_nonzero(self, atol: float = 0.0) -> int:
        total = 0
        for mat in self.weights.matrices().values():
            total += int(np.count_nonzero(np.abs(mat) > atol))
        return total

    def sparsity_report(self, atol: float = 0.0) -> dict[str, object]:
        matrices: dict[str, dict[str, int]] = {}
        for name, mat in self.weights.matrices().items():
            nonzero = int(np.count_nonzero(np.abs(mat) > atol))
            matrices[name] = {
                "size": int(mat.size),
                "nonzero": nonzero,
                "zero": int(mat.size) - nonzero,
            }
        heads = []
        for head in range(self.n_heads):
            heads.append(
                {
                    "head": head,
                    "W_Q_nonzero": int(np.count_nonzero(np.abs(self.weights.W_Q[head]) > atol)),
                    "W_K_nonzero": int(np.count_nonzero(np.abs(self.weights.W_K[head]) > atol)),
                    "W_V_nonzero": int(np.count_nonzero(np.abs(self.weights.W_V[head]) > atol)),
                    "W_O_nonzero": int(np.count_nonzero(np.abs(self.weights.W_O[head]) > atol)),
                }
            )
        neurons = []
        for neuron in range(self.d_ff):
            neurons.append(
                {
                    "neuron": neuron,
                    "W_1_nonzero": int(
                        np.count_nonzero(np.abs(self.weights.W_1[:, neuron]) > atol)
                    ),
                    "W_2_nonzero": int(
                        np.count_nonzero(np.abs(self.weights.W_2[neuron, :]) > atol)
                    ),
                    "b_1": float(self.weights.b_1[neuron]),
                }
            )
        return {
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_k": self.d_k,
            "d_ff": self.d_ff,
            "parameters": self.count_parameters(),
            "nonzero": self.count_nonzero(atol=atol),
            "matrices": matrices,
            "heads": heads,
            "neurons": neurons,
        }

    def attention(self, hidden: np.ndarray) -> np.ndarray:
        """Multi-head attention residual update. Returns the delta added to hidden."""
        n_tokens = hidden.shape[0]
        delta = np.zeros_like(hidden)
        scale = self.beta / np.sqrt(self.d_k)
        mask = None
        if self.causal:
            mask = np.triu(np.full((n_tokens, n_tokens), -1e9, dtype=np.float64), k=1)
        for head in range(self.n_heads):
            query = hidden @ self.weights.W_Q[head]
            key = hidden @ self.weights.W_K[head]
            value = hidden @ self.weights.W_V[head]
            scores = (query @ key.T) * scale
            if mask is not None:
                scores = scores + mask
            if self.hardmax or self.beta == 0.0:
                attn = _hardmax(scores)
            else:
                attn = _softmax(scores)
            delta += (attn @ value) @ self.weights.W_O[head]
        return delta

    def feedforward(self, hidden: np.ndarray) -> np.ndarray:
        pre = hidden @ self.weights.W_1 + self.weights.b_1
        activated = np.maximum(pre, 0.0)
        return activated @ self.weights.W_2 + self.weights.b_2

    def step(self, hidden: np.ndarray) -> np.ndarray:
        """One shared residual block: h <- h + Attn(h); h <- h + FFN(h)."""
        hidden = np.asarray(hidden, dtype=np.float64)
        if hidden.ndim != 2 or hidden.shape[1] != self.d_model:
            raise ValueError(f"hidden must have shape (n_tokens, {self.d_model})")
        hidden = hidden + self.attention(hidden)
        hidden = hidden + self.feedforward(hidden)
        return hidden

    def run(
        self,
        hidden: np.ndarray,
        max_steps: int,
        halt_atol: float = 1e-8,
        min_steps: int = 1,
    ) -> RunResult:
        hidden = np.asarray(hidden, dtype=np.float64).copy()
        residuals: list[float] = []
        halted = False
        steps = 0
        for step in range(max_steps):
            nxt = self.step(hidden)
            residual = float(np.max(np.abs(nxt - hidden)))
            residuals.append(residual)
            hidden = nxt
            steps = step + 1
            if steps >= min_steps and residual <= halt_atol:
                halted = True
                break
        return RunResult(hidden=hidden, steps=steps, halted=halted, residuals=residuals)
