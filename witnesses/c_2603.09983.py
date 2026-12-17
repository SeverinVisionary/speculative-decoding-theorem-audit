#!/usr/bin/env python3
"""Check, arXiv 2603.09983 Thm 1 (bounded drift of gating scores): residual layers
h <- h + FFN(h + Attn(h)) with Attn, FFN Lipschitz (alpha, beta), s = W h. Float check on linear and tanh maps
(spectral norms as Lipschitz constants); supports HOLDS only."""
import numpy as np
rng = np.random.default_rng(0); worst = 0.0
for _ in range(5000):
    d, L, E = rng.integers(2, 5), rng.integers(1, 5), 4
    A = [rng.normal(size=(d, d)) * rng.uniform(0.1, 2) for _ in range(L)]; Bm = [rng.normal(size=(d, d)) * rng.uniform(0.1, 2) for _ in range(L)]
    nl = np.tanh if rng.random() < .5 else (lambda x: x)
    a = [np.linalg.norm(M, 2) for M in A]; b = [np.linalg.norm(M, 2) for M in Bm]
    h1, h2 = rng.normal(size=d), rng.normal(size=d); din = np.linalg.norm(h1 - h2); bound = din
    for l in range(L):
        f = lambda h: h + nl(Bm[l] @ (h + nl(A[l] @ h)))
        h1, h2 = f(h1), f(h2); bound *= 1 + b[l] * (1 + a[l])
    W = rng.normal(size=(E, d)); lhs = np.linalg.norm(W @ h1 - W @ h2); rhs = np.linalg.norm(W, 2) * bound
    assert lhs <= rhs * (1 + 1e-9); worst = max(worst, lhs / rhs)
print("HOLDS on 5000 instances; max lhs/rhs =", round(worst, 4))
