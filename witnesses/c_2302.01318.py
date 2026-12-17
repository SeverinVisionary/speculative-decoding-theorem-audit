#!/usr/bin/env python3
"""Check, arXiv 2302.01318 Thm 1 (modified rejection sampling recovers the target).  Exact Fractions.
Draft x~ ~ p; accept w.p. min(1, q/p); else resample from norm(max(0, q-p)).  Claim P(X=x) = q(x).
Includes zeros in p or q and p == q (no rejection, resampling law undefined but never used)."""
from fractions import Fraction as F
import random
random.seed(1318)
def dist(n, zeros):
    w = [random.randint(0 if zeros else 1, 6) for _ in range(n)]
    if sum(w) == 0: w[0] = 1
    return [F(x, sum(w)) for x in w]
def law(p, q):
    rej = sum(p[x] * (1 - min(F(1), q[x] / p[x])) for x in range(len(p)) if p[x] > 0)
    res = [max(F(0), a - b) for a, b in zip(q, p)]; Z = sum(res)
    assert rej == Z
    return [(min(p[x], q[x]) if p[x] > 0 else 0) + (rej * res[x] / Z if Z else 0) for x in range(len(p))]
n = bad = 0
for _ in range(20000):
    k = random.randint(2, 6); p = dist(k, True); q = p if random.random() < .05 else dist(k, True)
    n += 1; bad += law(p, q) != q
print("instances:", n, " output law != q:", bad)
