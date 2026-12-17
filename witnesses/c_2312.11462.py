#!/usr/bin/env python3
"""Check, arXiv 2312.11462 (CS Drafting) Thm 4.3 with Thm 4.1's generating function, under the paper's i.i.d.
acceptance model. Inner SD (d1 reviews d2, k drafts, acceptance a1) yields i tokens w.p. a1^(i-1)(1-a1), i<=k, and
k+1 w.p. a1^k. The target reviews after n inner steps; each drafted token is accepted i.i.d. w.p. a; tokens produced
= accepted + 1. EWIF = E[tokens] / (1 + n c1 + n k c2). Exact enumeration vs the closed form."""
import itertools
from fractions import Fraction as F
def phi(a1, k, x): return 1 + (x - 1) * (1 - a1 ** (k + 1) * x ** (k + 1)) / (1 - a1 * x)
cnt = 0
for a in [F(1, 3), F(1, 2), F(4, 5)]:
    for a1 in [F(1, 4), F(3, 5), F(9, 10)]:
        for k in [1, 2, 3]:
            inner = {i: a1 ** (i - 1) * (1 - a1) for i in range(1, k + 1)}; inner[k + 1] = a1 ** k
            assert sum(inner.values()) == 1 and sum(pr * a ** i for i, pr in inner.items()) == phi(a1, k, a)
            for n in [1, 2, 3]:
                exp = F(0)
                for lens in itertools.product(inner, repeat=n):
                    pr = F(1)
                    for i in lens: pr *= inner[i]
                    N = sum(lens)
                    exp += pr * sum((j + 1) * (a ** j * (1 - a) if j < N else a ** N) for j in range(N + 1))
                for c1, c2 in [(F(1, 10), F(1, 100)), (F(1, 3), F(1, 20))]:
                    assert exp / (1 + n * c1 + n * k * c2) == (1 - a * phi(a1, k, a) ** n) / ((1 - a) * (1 + n * c1 + n * k * c2)); cnt += 1
                assert phi(a1, k, a) < a      # Cor. 4.4 first clause
print("HOLDS on", cnt, "parameter points (Thm 4.1 pgf, Thm 4.3 closed form, Cor. 4.4 inequality)")
