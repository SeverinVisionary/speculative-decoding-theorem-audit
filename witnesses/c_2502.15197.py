#!/usr/bin/env python3
"""Check, arXiv 2502.15197v2 (TETRIS) Theorem 1 (per-step optimality): with the true acceptance rates alpha_{i,j} and
no drafting time, the greedy selection of C draft tokens by largest cumulative acceptance product (prefix-closed per
request) maximises the expected number of accepted tokens.  Exact brute force over all splits k_1+...+k_N = C."""
from fractions import Fraction as F
import itertools, random, heapq
rng = random.Random(15197); n = 0
for _ in range(3000):
    N, m = rng.randint(1, 4), rng.randint(1, 4); C = rng.randint(0, N * m)
    a = [[F(rng.randint(0, 6), 6) for _ in range(m)] for _ in range(N)]
    cum = [[None] * m for _ in range(N)]
    for i in range(N):
        c = F(1)
        for j in range(m): c *= a[i][j]; cum[i][j] = c
    k = [0] * N                                           # greedy: repeatedly take the row whose next token has the largest cumulative product
    for _ in range(C):
        cand = [(cum[i][k[i]], -i) for i in range(N) if k[i] < m]; _, mi = max(cand); k[-mi] += 1
    val = lambda ks: sum(sum(cum[i][:ks[i]]) for i in range(N))
    best = max(val(ks) for ks in itertools.product(range(m + 1), repeat=N) if sum(ks) == C)
    assert val(k) == best; n += 1
print("instances:", n, "- greedy equals the brute-force optimum")
