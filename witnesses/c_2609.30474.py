#!/usr/bin/env python3
"""Check, arXiv 2609.30474 thm-TV-MD: argmin_{pi in simplex} TV(pi,p) s.t. TV(pi,q) <= D equals
simplex ∩ {TV(pi,q) = D} ∩ [min(p,q), max(p,q)], under 0 < D < TV(p,q), p,q > 0.
Exact brute force on the grid simplex (n=3, denominator 24; n=4, denominator 12): the argmin set over grid points must
coincide with the claimed set restricted to the grid, whenever the claimed set contains a grid point."""
import itertools, random
from fractions import Fraction as F
def grid(n, m):
    for c in itertools.product(range(m + 1), repeat=n - 1):
        if sum(c) <= m: yield tuple(F(x, m) for x in c) + (F(m - sum(c), m),)
tv = lambda a, b: sum(abs(x - y) for x, y in zip(a, b)) / 2
rng = random.Random(9); used = 0
for n, m in [(3, 24), (4, 12)]:
    pts = list(grid(n, m)); pos = [x for x in pts if min(x) > 0]
    for _ in range(150):
        p, q = rng.choice(pos), rng.choice(pos)
        if p == q: continue
        D = F(rng.randint(1, m - 1), m)
        if not 0 < D < tv(p, q): continue
        feas = [x for x in pts if tv(x, q) <= D]
        best = min(tv(x, p) for x in feas); arg = {x for x in feas if tv(x, p) == best}
        claim = {x for x in pts if tv(x, q) == D and all(min(a, b) <= c <= max(a, b) for a, b, c in zip(p, q, x))}
        if not claim: continue
        assert best == tv(p, q) - D and arg == claim, (p, q, D); used += 1
print("HOLDS on", used, "exact grid instances (argmin set == claimed set, optimum = TV(p,q) - D)")
