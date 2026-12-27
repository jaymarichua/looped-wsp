# looped-wsp

`looped-wsp` compiles single-step algorithms into the explicit weights of one residual transformer block, then loops that shared block until the hidden state stops changing. The package is a numpy-only CPU runtime, three compiled programs, a verification CLI, and tests.

The method follows Elsayed, Heakl, Shaker, Khan, and Khan, "Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning" (arXiv:2612.41432, December 2026). That paper asks an LLM to write one algorithmic step into a looped transformer. This repository implements the same architectural idea with a deterministic weight compiler. It does not run the paper's LLM builder session, Maze-Hard 30x30 evaluation, or the 100000x100000 maze experiment.

## What the runtime computes

Each token is a row of a hidden matrix `h` with shape `(n_tokens, d_model)`. One loop applies a standard residual block with no layer normalisation:

```
h <- h + MultiHeadAttention(h)
h <- h + ReLU(h W_1 + b_1) W_2 + b_2
```

Attention uses scaled dot products and a configurable temperature `beta`. The compiled programs set query and key weights so that a head places nearly all of its mass on one target token. The FFN uses the snapping construction from the paper:

```
tau(z) = ReLU(z) - ReLU(z - 1)
```

which is 0 for `z <= 0` and 1 for `z >= 1`. Compiled updates keep `z <= -0.5` or `z >= 1.5`, so small softmax leakage does not accumulate across loops.

The same matrices `W_Q`, `W_K`, `W_V`, `W_O`, `W_1`, `b_1`, `W_2`, and `b_2` are reused on every loop. `LoopedTransformer.run` stops at a fixed point or at `max_steps`. `count_parameters()` and `sparsity_report()` expose every block weight.

Python is used only to encode the input into the initial hidden state, call the looped block, and decode flags from the final hidden state. The maze wave, pointer updates, path growth, taint propagation, and prefix-parity updates are matrix operations inside `LoopedTransformer.step`.

## Compiled programs

### Maze BFS

Each grid cell is a token. The hidden state stores a constant, row, column, squared position, wall/start/goal flags, distance-to-goal residue modulo 3, four pointer flags, a path flag, and a 20-wide neighbour buffer. Four attention heads look up the down, left, right, and up neighbours by the exact-lookup identity

```
-s ||p_u - (p_c + delta)||^2
```

and copy five search flags from that neighbour. The FFN then:

1. advances the breadth-first wave from the goal,
2. writes a pointer toward a neighbour one step closer to the goal,
3. grows the path from the start along those pointers,
4. clears the neighbour buffer.

The compiled maze block has 8941 parameters, of which 396 are nonzero. Decode follows the pointer flags written by the block and checks the result against an independent BFS oracle.

### Taint and IAM reachability

Each graph node is a token. Incoming neighbour ids are stored in the embedding. Eight attention heads look up those predecessors by node id and copy their taint flags. The FFN marks a node tainted when any predecessor is tainted, unless the node is a sanitizer or deny barrier. Built-in graphs cover an AWS IAM PassRole / AssumeRole chain, a permission-boundary deny, an unsanitized SQL path, and a sanitizer negative control.

### Prefix parity

Each sequence position is a token. One attention head reads the previous token. The FFN writes prefix XOR using two ReLU neurons. The same weights run on sequences far longer than the short lengths used in unit checks.

## Install

```
pip install -e ".[dev]"
```

Python 3.10 or later is required. The only runtime dependency is numpy.

## CLI

```
looped-wsp bench
looped-wsp inspect --program maze
looped-wsp inspect --program taint
looped-wsp inspect --program parity
looped-wsp solve-maze --size 11 --seed 42
looped-wsp check-taint --example iam_passrole
```

`bench` runs small, medium, and out-of-distribution sizes for all three programs and reports parameter count, nonzero weight count, exact accuracy against the reference oracles, mean loops to convergence, and CPU time.

## Captured output

`looped-wsp bench` on this tree:

```
looped-wsp bench
program    params  nonzero      acc     exact    steps   seconds
maze         8941      396   100.0%     11/11     33.6     1.219
taint        5338      106   100.0%       9/9      3.8     0.008
parity        271       32   100.0%       9/9     84.2     0.708
```

`looped-wsp solve-maze --size 11 --seed 42`:

```
size: 11
seed: 42
parameters: 8941
nonzero_weights: 396
loops: 34
halted: True
###########
#S   #   ##
#o     # ##
#ooo    # #
###oo    ##
## #o     #
#   o###  #
#   o##   #
#   o # # #
# ##oooooG#
###########
path_length: 16
path: (1,1) -> (2,1) -> (3,1) -> (3,2) -> (3,3) -> (4,3) -> (4,4) -> (5,4) -> (6,4) -> (7,4) -> (8,4) -> (9,4) -> (9,5) -> (9,6) -> (9,7) -> (9,8) -> (9,9)
oracle_match: yes
```

`looped-wsp check-taint --example iam_passrole`:

```
example: iam_passrole
title: IAM PassRole and Lambda privilege escalation
nodes: 7
edges: 7
parameters: 5338
nonzero_weights: 106
loops: 4
halted: True
reachable sinks:
  worker_admin_policy hops=3
  audit_readonly hops=2
unreachable sinks:
  none
oracle_match: yes
```

The permission-boundary control leaves `worker_admin_policy` unreachable.

## Tests

```
ruff check
pytest
looped-wsp bench
```

The test suite checks that the forward loop is the residual attention and FFN block, that maze, taint, and parity outputs match independent oracles, and that the CLI commands print circuit roles and verified solutions.

## Differences from the paper

Elsayed et al. obtain weights from an LLM builder that writes formulas in a Claude Code session, then evaluate those weights on Maze-Hard and eight further benchmarks. `looped-wsp` keeps the looped residual architecture, exact lookup, and snapping, but writes the three programs here with deterministic Python compilers. It does not claim the paper's Maze-Hard numbers, training comparisons, or interpretability experiments.

## License

Apache License 2.0. See `LICENSE`.

## Citation

```
@article{elsayed2026loopedwsp,
  title   = {Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning},
  author  = {Elsayed, Abdelrahman and Heakl, Ahmed and Shaker, Abdelrahman and Khan, Fahad and Khan, Salman},
  journal = {arXiv preprint arXiv:2612.41432},
  year    = {2026}
}
```
