#!/usr/bin/env python3
"""Check, arXiv 2506.19830 (Lookahead Reasoning) Thm 4 (async hybrid optimality).
h(g1,g2) = f_async(g1) * g(g2);  g(g2) = (1-a2^g2)/((1-a2)(1-c2+c2 g2));
f_async(g1) = S2(g1) if g1 < ceil(1/c1) else S1, S2 = (1-a1^g)/(1-a1 + c1 a1 (1-a1^g) - c1 g a1^g (1-a1)),
S1 = 1/(c1 + (1-c1)(1-a1)).  Constraint min(ceil(1/c1), g1) * g2 <= M, M >= 16 even, 0.52 < a1,a2 < 0.8,
c1 < 1/3, c2 < 1/5.  Claim: every maximizer over integer (g1,g2) has g1 >= 2 and g2 >= 2.
Exact Fractions on a parameter grid that includes values near the open boundaries."""
import itertools, math
from fractions import Fraction as F
def best(a1, a2, c1, c2, M):
    cap = math.ceil(1 / c1)
    def f(g):
        if g >= cap: return 1 / (c1 + (1 - c1) * (1 - a1))
        return (1 - a1 ** g) / (1 - a1 + c1 * a1 * (1 - a1 ** g) - c1 * g * a1 ** g * (1 - a1))
    gg = lambda g: (1 - a2 ** g) / ((1 - a2) * (1 - c2 + c2 * g))
    vals = {}
    for g1 in range(1, max(cap, M) + 1):
        for g2 in range(1, M // min(cap, g1) + 1):
            vals[(g1, g2)] = f(g1) * gg(g2)
    m = max(vals.values()); return m, [k for k, v in vals.items() if v == m], vals
A = [F(521, 1000), F(53, 100), F(3, 5), F(7, 10), F(799, 1000)]
C1 = [F(1, 1000), F(1, 50), F(1, 10), F(1, 5), F(3, 10), F(333, 1000)]
C2 = [F(1, 1000), F(1, 50), F(1, 10), F(199, 1000)]
bad = []; n = 0
for a1, a2, c1, c2, M in itertools.product(A, A, C1, C2, [16, 18, 24, 32, 64]):
    if c1 == F(1, 1000) and M > 24: continue          # keep the exact search small
    m, arg, vals = best(a1, a2, c1, c2, M); n += 1
    if any(g1 < 2 or g2 < 2 for g1, g2 in arg): bad.append((a1, a2, c1, c2, M, arg))
print("parameter points:", n, " violations:", len(bad))
for b in bad[:8]: print("  ", [str(x) for x in b[:4]], b[4], b[5])
