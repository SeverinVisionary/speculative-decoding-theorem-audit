#!/usr/bin/env python3
"""Check, arXiv 2502.18779 Thm 7 (th:efficient_computation), with Q for sampling with replacement
(Q(H) = (sum_H q)^n) and conditional Poisson sampling (Q(H) = W_{n,H}/W_{n,Sigma}), p > 0, q > 0.
Checks, exactly: (a) Q is q-convex and monotone; (b) the implication of Thm 7 for all (H, x, y);
(c) the algorithm it serves: min over prefixes of the q/p-sorted order (empty set included) == min over all subsets."""
import itertools, random
from fractions import Fraction as F
def W(n, H, q):
    out = F(0)
    for A in itertools.combinations(H, n):
        t = F(1)
        for i in A: t *= q[i]
        out += t
    return out
rng = random.Random(13); cnt = imp = 0
for _ in range(600):
    m = rng.choice([3, 4, 5]); n = rng.choice([2, 3]); S = list(range(m))
    def rd():
        w = [rng.randint(1, 9) for _ in range(m)]; return [F(x, sum(w)) for x in w]
    p, q = rd(), rd()
    for kind in ("wr", "cps"):
        if kind == "cps" and n > m: continue
        Wall = W(n, S, q) if kind == "cps" else None
        Q = (lambda H: sum(q[i] for i in H) ** n) if kind == "wr" else (lambda H: W(n, sorted(H), q) / Wall)
        f = lambda H: sum(p[i] for i in H) - Q(H)
        subsets = [frozenset(c) for k in range(m + 1) for c in itertools.combinations(S, k)]
        val = {H: f(H) for H in subsets}; Qv = {H: Q(H) for H in subsets}
        for H in subsets:
            rest = [x for x in S if x not in H]
            for x in rest:
                assert Qv[H | {x}] >= Qv[H]                                          # monotone
                for y in rest:
                    if x == y: continue
                    assert (Qv[H | {x}] - Qv[H]) / q[x] <= (Qv[H | {x, y}] - Qv[H | {x}]) / q[y]   # q-convex
                    if q[x] / p[x] <= q[y] / p[y] and val[H | {x}] - val[H] <= 0:
                        assert val[H | {x, y}] - val[H | {x}] <= 0; imp += 1          # Thm 7
        order = sorted(S, key=lambda i: q[i] / p[i], reverse=True)
        pref = min(val[frozenset(order[:i])] for i in range(m + 1))
        assert pref == min(val.values()); cnt += 1
print(f"HOLDS: {cnt} instance-law pairs; implication exercised {imp} times; prefix search == brute-force minimum")
