#!/usr/bin/env python3
"""Check, arXiv 2606.27829 (CSD, image generation) Thm 3.1: for min(1,q/p) <= b <= 1 and output law
P = p b + Pc * sum (1-b) p, the choice Pc = norm(max(0,q-p)) attains min_Pc TV(P,q) = 1/2 sum|q - b p| - 1/2 sum (1-b) p.
Exact Fractions: the formula is attained by that Pc and is a lower bound against random and vertex Pc."""
import random
from fractions import Fraction as F
rng = random.Random(14); n = 0
for _ in range(3000):
    V = rng.choice([2, 3, 4])
    def rd():
        w = [rng.randint(1, 9) for _ in range(V)]; return [F(x, sum(w)) for x in w]
    p, q = rd(), rd()
    if p == q: continue
    b = []
    for v in range(V):
        lo = min(F(1), q[v] / p[v]); b.append(lo + (1 - lo) * F(rng.randint(0, 4), 4))
    R = sum((1 - b[v]) * p[v] for v in range(V))
    tv = lambda Pc: sum(abs(p[v] * b[v] + Pc[v] * R - q[v]) for v in range(V)) / 2
    res = [max(F(0), q[v] - p[v]) for v in range(V)]; star = [r / sum(res) for r in res]
    claim = sum(abs(q[v] - b[v] * p[v]) for v in range(V)) / 2 - R / 2
    assert tv(star) == claim
    for Pc in [rd() for _ in range(20)] + [[F(int(i == v)) for i in range(V)] for v in range(V)]:
        assert tv(Pc) >= claim
    n += 1
print("HOLDS on", n, "exact instances (formula attained, lower bound vs 20 random + all vertex resamplers each)")
