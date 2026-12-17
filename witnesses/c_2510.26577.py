#!/usr/bin/env python3
"""Check, arXiv 2510.26577 Theorem (EAGLE-2/3 top-K selection as a special case of Algorithm 1 with
c_j = lam*j + delta and C_1 = sum_j v_i^(j)(K) / (B lam)).  Algorithm 1 as printed: mark[j]=0 if some i<j has
(u[j]-u[i])/(c[j]-c[i]) < C; output max{j: mark[j]=1}.  u[k] = (1/B) sum_j sum_{s<=k} v^(j)(s), v sorted descending."""
import random
from fractions import Fraction as F
def alg1(u, c, C):
    n = len(u); mark = [1] * n
    for i in range(n):
        for j in range(i + 1, n):
            if (u[j] - u[i]) / (c[j] - c[i]) < C: mark[j] = 0
    return max(j for j in range(n) if mark[j]) + 1          # 1-based
def run(vs, K, lam, delta):
    B, n = len(vs), len(vs[0])
    u = [sum(sum(v[:k + 1]) for v in vs) / B for k in range(n)]
    c = [lam * (k + 1) + delta for k in range(n)]
    return alg1(u, c, sum(v[K - 1] for v in vs) / (B * lam))
rng = random.Random(11); ok = bad = 0; ex = None
for _ in range(4000):
    B, n = rng.choice([1, 2, 3]), rng.choice([4, 6, 9]); K = rng.randint(1, n - 1)
    den = rng.choice([4, 1000])                          # coarse grid -> ties; fine grid -> generic
    vs = [sorted((F(rng.randint(1, den), den) for _ in range(n)), reverse=True) for _ in range(B)]
    out = run(vs, K, F(rng.randint(1, 5), 3), F(rng.randint(0, 3)))
    tie = sum(v[K] for v in vs) == sum(v[K - 1] for v in vs)
    assert (out == K) == (not tie), (vs, K, out)          # equals K exactly when the K-th and (K+1)-th batch means differ
    ok += out == K; bad += out != K
    if out != K and ex is None and B == 1: ex = (vs, K, out)
print(f"output == K on {ok}, != K on {bad} (all and only tie instances: mean v(K+1) == mean v(K))")
print("smallest-form counterexample:", ex)
print("B=1, v=(1/2,1/4,1/4,1/8), K=2 ->", run([[F(1,2), F(1,4), F(1,4), F(1,8)]], 2, F(1), F(0)))
