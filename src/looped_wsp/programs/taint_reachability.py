"""Compile directed taint and IAM privilege reachability into a looped block."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from looped_wsp.compile import FFNCompiler, empty_block, write_exact_lookup_1d, write_value_copy
from looped_wsp.transformer import BlockWeights, LoopedTransformer

MAX_DEG = 8
CONST, NODE_ID, NODE_ID2 = 0, 1, 2
SOURCE_F, SINK_F, SANITIZER_F, DENY_F, TAINTED = 3, 4, 5, 6, 7
SLOT0 = 8
BUF0 = SLOT0 + 3 * MAX_DEG
D_MODEL = BUF0 + MAX_DEG
N_HEADS = MAX_DEG
D_K = 3
D_FF = 2 + 2 * MAX_DEG
LOOKUP_SCALE = 100.0
DUMMY_ID = -1.0


@dataclass
class TaintGraph:
    names: list[str]
    edges: list[tuple[int, int]]
    sources: set[int]
    sinks: set[int]
    sanitizers: set[int] = field(default_factory=set)
    denies: set[int] = field(default_factory=set)
    title: str = ""

    def incoming(self) -> list[list[int]]:
        incoming: list[list[int]] = [[] for _ in self.names]
        for src, dst in self.edges:
            if dst < 0 or dst >= len(self.names) or src < 0 or src >= len(self.names):
                raise ValueError("edge index out of range")
            if src not in incoming[dst]:
                incoming[dst].append(src)
        for node, preds in enumerate(incoming):
            if len(preds) > MAX_DEG:
                raise ValueError(
                    f"node {self.names[node]} has in-degree {len(preds)} > {MAX_DEG}"
                )
        return incoming


@dataclass
class TaintSolution:
    graph: TaintGraph
    tainted: list[bool]
    hops: list[int]
    reachable_sinks: list[dict[str, object]]
    unreachable_sinks: list[dict[str, object]]
    steps: int
    halted: bool
    hidden: np.ndarray


def compile_taint_weights() -> tuple[BlockWeights, dict[str, object]]:
    sqrt_dk = float(np.sqrt(D_K))
    weights = empty_block(D_MODEL, N_HEADS, D_K, D_FF)
    head_roles = []
    for head in range(N_HEADS):
        neigh_id_dim = SLOT0 + 3 * head
        write_exact_lookup_1d(
            weights,
            head=head,
            query_index_dim=neigh_id_dim,
            key_index_dim=NODE_ID,
            key_square_dim=NODE_ID2,
            const_dim=CONST,
            delta=0.0,
            scale=LOOKUP_SCALE,
            sqrt_dk=sqrt_dk,
        )
        write_value_copy(weights, head, [TAINTED], [BUF0 + head])
        head_roles.append(
            f"head {head}: exact lookup of incoming neighbor slot {head} by node id; "
            "copy that neighbor's taint flag into the buffer"
        )

    ffn = FFNCompiler(D_MODEL, D_FF)
    inputs = {SANITIZER_F: -20.0, DENY_F: -20.0, TAINTED: -20.0}
    for head in range(MAX_DEG):
        inputs[BUF0 + head] = 2.0
    ffn.add_tau(inputs, -0.5, {TAINTED: 1.0}, role="taint if any predecessor is tainted")
    for head in range(MAX_DEG):
        ffn.add_clear(BUF0 + head, role=f"clear taint buffer slot {head}")
    if ffn.next_neuron != D_FF:
        raise RuntimeError(f"taint FFN used {ffn.next_neuron} neurons, expected {D_FF}")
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
            "1 node id",
            "2 node id squared",
            "3 source",
            "4 sink",
            "5 sanitizer",
            "6 deny",
            "7 tainted",
            "8-31 incoming neighbor slots: id, id^2, valid",
            "32-39 copied predecessor taint flags",
        ],
    }
    return weights, meta


def _graph(
    title: str,
    names: list[str],
    edges: list[tuple[int, int]],
    sources: list[int],
    sinks: list[int],
    sanitizers: list[int] | None = None,
    denies: list[int] | None = None,
) -> TaintGraph:
    return TaintGraph(
        names=names,
        edges=edges,
        sources=set(sources),
        sinks=set(sinks),
        sanitizers=set(sanitizers or []),
        denies=set(denies or []),
        title=title,
    )


def builtin_examples() -> dict[str, TaintGraph]:
    """Realistic AppSec taint graphs and AWS IAM escalation graphs."""
    examples = {
        "iam_passrole": _graph(
            "IAM PassRole and Lambda privilege escalation",
            names=[
                "alice",
                "alice_passrole_worker",
                "alice_create_function",
                "worker_role",
                "worker_admin_policy",
                "audit_role",
                "audit_readonly",
            ],
            edges=[
                (0, 1),
                (0, 2),
                (1, 3),
                (2, 3),
                (3, 4),
                (0, 5),
                (5, 6),
            ],
            sources=[0],
            sinks=[4, 6],
        ),
        "iam_passrole_boundary": _graph(
            "IAM PassRole blocked by a permission boundary deny",
            names=[
                "alice",
                "alice_passrole_worker",
                "permission_boundary_deny",
                "worker_role",
                "worker_admin_policy",
            ],
            edges=[
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),
            ],
            sources=[0],
            sinks=[4],
            denies=[2],
        ),
        "iam_assumerole_chain": _graph(
            "IAM AssumeRole chain across three accounts",
            names=[
                "dev_user",
                "dev_assumerole",
                "staging_role",
                "staging_assumerole",
                "prod_role",
                "prod_admin_policy",
                "prod_deny_admin",
            ],
            edges=[
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),
                (4, 5),
                (4, 6),
            ],
            sources=[0],
            sinks=[5],
            denies=[6],
        ),
        "appsec_sqli": _graph(
            "Unsanitized request parameter reaching a SQL sink",
            names=[
                "http_query_id",
                "handler",
                "build_query",
                "sql_execute",
                "audit_log",
            ],
            edges=[
                (0, 1),
                (1, 2),
                (2, 3),
                (1, 4),
            ],
            sources=[0],
            sinks=[3],
        ),
        "appsec_sanitized": _graph(
            "Request parameter cleaned by a sanitizer before the SQL sink",
            names=[
                "http_query_id",
                "handler",
                "sanitize_id",
                "build_query",
                "sql_execute",
            ],
            edges=[
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),
            ],
            sources=[0],
            sinks=[4],
            sanitizers=[2],
        ),
        "appsec_branch_sanitizer": _graph(
            "One unsanitized branch reaches the sink while a sibling branch is cleaned",
            names=[
                "http_body",
                "parse_json",
                "sanitize_html",
                "render_template",
                "raw_concat",
                "sql_execute",
            ],
            edges=[
                (0, 1),
                (1, 2),
                (2, 3),
                (1, 4),
                (4, 5),
                (3, 5),
            ],
            sources=[0],
            sinks=[5],
            sanitizers=[2],
        ),
    }
    return examples


def generate_graph(n_nodes: int, seed: int, max_deg: int = 3) -> TaintGraph:
    if n_nodes < 4:
        raise ValueError("n_nodes must be at least 4")
    rng = np.random.default_rng(seed)
    names = [f"n{i}" for i in range(n_nodes)]
    edges: list[tuple[int, int]] = []
    incoming_count = [0] * n_nodes
    for dst in range(1, n_nodes):
        n_pred = int(rng.integers(1, min(max_deg, dst) + 1))
        preds = rng.choice(dst, size=n_pred, replace=False)
        for src in preds:
            src_i = int(src)
            if incoming_count[dst] >= MAX_DEG:
                break
            edges.append((src_i, dst))
            incoming_count[dst] += 1
    sanitizers = set()
    denies = set()
    for node in range(1, n_nodes - 1):
        draw = float(rng.random())
        if draw < 0.12:
            sanitizers.add(node)
        elif draw < 0.20:
            denies.add(node)
    sinks = {n_nodes - 1, n_nodes - 2}
    sources = {0}
    return TaintGraph(
        names=names,
        edges=edges,
        sources=sources,
        sinks=sinks,
        sanitizers=sanitizers,
        denies=denies,
        title=f"generated DAG n={n_nodes} seed={seed}",
    )


class TaintReachabilityProgram:
    name = "taint"

    def __init__(self, beta: float = 1.0) -> None:
        weights, meta = compile_taint_weights()
        self.meta = meta
        self.model = LoopedTransformer(weights, beta=beta)

    def encode(self, graph: TaintGraph) -> np.ndarray:
        incoming = graph.incoming()
        n_real = len(graph.names)
        hidden = np.zeros((n_real + 1, D_MODEL), dtype=np.float64)
        # Token 0 is a dummy barrier used by empty neighbor slots.
        hidden[0, CONST] = 1.0
        hidden[0, NODE_ID] = DUMMY_ID
        hidden[0, NODE_ID2] = DUMMY_ID * DUMMY_ID
        hidden[0, DENY_F] = 1.0
        for node, name in enumerate(graph.names):
            del name
            tok = node + 1
            hidden[tok, CONST] = 1.0
            hidden[tok, NODE_ID] = float(node)
            hidden[tok, NODE_ID2] = float(node * node)
            hidden[tok, SOURCE_F] = 1.0 if node in graph.sources else 0.0
            hidden[tok, SINK_F] = 1.0 if node in graph.sinks else 0.0
            hidden[tok, SANITIZER_F] = 1.0 if node in graph.sanitizers else 0.0
            hidden[tok, DENY_F] = 1.0 if node in graph.denies else 0.0
            starts_tainted = (
                node in graph.sources
                and node not in graph.sanitizers
                and node not in graph.denies
            )
            hidden[tok, TAINTED] = 1.0 if starts_tainted else 0.0
            preds = incoming[node]
            for slot in range(MAX_DEG):
                base = SLOT0 + 3 * slot
                if slot < len(preds):
                    pred = preds[slot]
                    hidden[tok, base] = float(pred)
                    hidden[tok, base + 1] = float(pred * pred)
                    hidden[tok, base + 2] = 1.0
                else:
                    hidden[tok, base] = DUMMY_ID
                    hidden[tok, base + 1] = DUMMY_ID * DUMMY_ID
                    hidden[tok, base + 2] = 0.0
        return hidden

    def decode(self, graph: TaintGraph, hidden: np.ndarray, hops: list[int]) -> TaintSolution:
        tainted = []
        for node in range(len(graph.names)):
            tainted.append(bool(hidden[node + 1, TAINTED] >= 0.5))
        reachable = []
        unreachable = []
        for sink in sorted(graph.sinks):
            record = {"index": sink, "name": graph.names[sink], "hops": hops[sink]}
            if tainted[sink]:
                reachable.append(record)
            else:
                unreachable.append(record)
        return TaintSolution(
            graph=graph,
            tainted=tainted,
            hops=hops,
            reachable_sinks=reachable,
            unreachable_sinks=unreachable,
            steps=0,
            halted=False,
            hidden=hidden,
        )

    def solve(self, graph: TaintGraph, max_steps: int | None = None) -> TaintSolution:
        hidden = self.encode(graph)
        limit = (len(graph.names) + 2) if max_steps is None else max_steps
        hops = [-1] * len(graph.names)
        for node in graph.sources:
            if node not in graph.sanitizers and node not in graph.denies:
                hops[node] = 0
        steps = 0
        halted = False
        for step in range(limit):
            nxt = self.model.step(hidden)
            steps = step + 1
            for node in range(len(graph.names)):
                if hops[node] < 0 and nxt[node + 1, TAINTED] >= 0.5:
                    hops[node] = steps
            residual = float(np.max(np.abs(nxt - hidden)))
            hidden = nxt
            if residual <= 1e-7:
                halted = True
                break
        solution = self.decode(graph, hidden, hops)
        solution.steps = steps
        solution.halted = halted
        return solution
