#!/usr/bin/env python3
"""Check, arXiv 2609.37532v1 (DScale) Proposition 1: for integer seeds 1 <= k_i^(0) <= W, integer budget
N <= M <= N W and nonincreasing scores, the greedy loop of Algorithm 1 meets the budget in |Delta_0| unit updates, keeps
1 <= k_i <= W, and maximises sum_i sum_{j<k_i} q_{i,j} over integer k with sum k = M, 1 <= k_i <= W and k >= seed
(Delta_0 > 0) or k <= seed (Delta_0 < 0).  Exact rationals; brute force; both tie-breaking orders."""
from fractions import Fraction as F
import itertools, random
rng = random.Random(37532)
def greedy(q, seed, M, W, first):
    k = list(seed); d = M - sum(k); upd = 0
    while d > 0:
        c = [i for i in range(len(k)) if k[i] < W]; best = max(q[i][k[i]] for i in c)
        ties = [i for i in c if q[i][k[i]] == best]; i = ties[0] if first else ties[-1]; k[i] += 1; d -= 1; upd += 1
    while d < 0:
        c = [i for i in range(len(k)) if k[i] > 1]; best = min(q[i][k[i] - 1] for i in c)
        ties = [i for i in c if q[i][k[i] - 1] == best]; i = ties[0] if first else ties[-1]; k[i] -= 1; d += 1; upd += 1
    return k, upd
val = lambda q, k: sum(sum(q[i][:k[i]]) for i in range(len(k)))
n = 0
for _ in range(1500):
    N, W = rng.randint(1, 3), rng.randint(1, 4)
    q = []
    for i in range(N):
        row = [F(1)]
        for j in range(1, W): row.append(row[-1] * F(rng.randint(0, 6), 6))      # nonincreasing, ties and zeros allowed
        q.append(row)
    for seed in itertools.product(range(1, W + 1), repeat=N):
        for M in range(N, N * W + 1):
            d0 = M - sum(seed)
            feas = [k for k in itertools.product(range(1, W + 1), repeat=N) if sum(k) == M and
                    (all(a >= b for a, b in zip(k, seed)) if d0 > 0 else all(a <= b for a, b in zip(k, seed)) if d0 < 0 else k == seed)]
            opt = max(val(q, k) for k in feas)
            for first in (True, False):
                k, upd = greedy(q, seed, M, W, first)
                assert upd == abs(d0) and sum(k) == M and all(1 <= x <= W for x in k) and tuple(k) in feas and val(q, k) == opt
            n += 1
print("(scores, seed, budget) cases:", n, "- update count, bounds and constrained optimality hold under both tie rules")
