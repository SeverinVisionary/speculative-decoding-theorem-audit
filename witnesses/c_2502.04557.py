#!/usr/bin/env python3
"""Check, arXiv 2502.04557 (SPRINTER) Thm 1: one token; draft x~q; verifier flags x with q(x)>p(x) as acceptable
w.p. eta_FP (i.i.d., token-independent, as the paper assumes); otherwise the target accepts w.p. min(1,p/q) and
resamples from norm(max(0,p-q)). Claim: output law = (1-eta_FP) p + eta_FP q and TV(p, out) = eta_FP TV(p,q). Exact."""
import random
from fractions import Fraction as F
rng = random.Random(7); n = 0
for _ in range(3000):
    V = rng.choice([2, 3, 4])
    def rd():
        w = [rng.randint(1, 9) for _ in range(V)]; return [F(x, sum(w)) for x in w]
    p, q = rd(), rd(); eta = F(rng.randint(0, 10), 10); etaTP = F(rng.randint(0, 10), 10)
    res = [max(p[v] - q[v], 0) for v in range(V)]; Z = sum(res); out = [F(0)] * V
    for x in range(V):
        if q[x] > p[x]:
            out[x] += q[x] * eta + q[x] * (1 - eta) * p[x] / q[x]
            for y in range(V):
                if Z: out[y] += q[x] * (1 - eta) * (1 - p[x] / q[x]) * res[y] / Z
        else:
            out[x] += q[x] * etaTP + q[x] * (1 - etaTP) * 1      # min(1,p/q)=1
    assert out == [(1 - eta) * p[v] + eta * q[v] for v in range(V)]
    tv = lambda a, b: sum(abs(a[v] - b[v]) for v in range(V)) / 2
    assert tv(p, out) == eta * tv(p, q); n += 1
print("HOLDS on", n, "seeded instances")
