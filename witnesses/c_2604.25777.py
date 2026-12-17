#!/usr/bin/env python3
"""Check, arXiv 2604.25777v2 (SpecFed) Lemma 1: l1 error of top-k reconstruction equals 2*eps under
renormalisation and is at most 2*eps under uniform residual mass (eps = mass outside the top-k set).  Exact."""
from fractions import Fraction as F
import random
rng = random.Random(25777)
for _ in range(4000):
    V = rng.randint(2, 8); w = [rng.randint(0, 9) for _ in range(V)]
    if sum(w) == 0: w[0] = 1
    p = sorted((F(x, sum(w)) for x in w), reverse=True); k = rng.randint(1, V - 1)
    rho = sum(p[:k]); eps = 1 - rho
    if rho > 0:
        ren = [x / rho for x in p[:k]] + [F(0)] * (V - k); assert sum(abs(a - b) for a, b in zip(ren, p)) == 2 * eps
    res = p[:k] + [eps / (V - k)] * (V - k); assert sum(abs(a - b) for a, b in zip(res, p)) <= 2 * eps
print("4000 instances: equality 2*eps (renormalised) and bound 2*eps (residual mass) hold")
