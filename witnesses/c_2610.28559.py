#!/usr/bin/env python3
"""Check, arXiv 2610.28559 prop:async_velocity on a finite analog: one position, scalar embeddings E_v,
I = (1-tau) x0 + tau x1 with x1 = E_y, y ~ p, x0 from a finite law independent of y. Claim:
E[tau' (x1 - x0) | I = x] = tau'/(1-tau) (sum_v P(y=v | I=x) E_v - x). Exact Fractions."""
import random
from collections import defaultdict
from fractions import Fraction as F
rng = random.Random(6); n = 0
for _ in range(2000):
    V = rng.choice([2, 3]); E = [F(rng.randint(-3, 3)) for _ in range(V)]
    wy = [F(rng.randint(1, 5)) for _ in range(V)]; py = [x / sum(wy) for x in wy]
    X0 = [F(rng.randint(-4, 4), 2) for _ in range(rng.randint(2, 4))]; w0 = [F(rng.randint(1, 5)) for _ in X0]; p0 = [x / sum(w0) for x in w0]
    tau = F(rng.randint(0, 9), 10); dtau = F(rng.randint(1, 5))
    num = defaultdict(F); den = defaultdict(F); post = defaultdict(lambda: [F(0)] * V)
    for v in range(V):
        for k, x0 in enumerate(X0):
            pr = py[v] * p0[k]; x = (1 - tau) * x0 + tau * E[v]
            num[x] += pr * dtau * (E[v] - x0); den[x] += pr; post[x][v] += pr
    for x in den:
        D = [q / den[x] for q in post[x]]
        assert num[x] / den[x] == dtau / (1 - tau) * (sum(D[v] * E[v] for v in range(V)) - x)
    n += 1
print("HOLDS on", n, "exact finite instances")
