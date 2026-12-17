#!/usr/bin/env python3
"""Check, arXiv 2507.09252 (TPP-SD) Thm 1 on a finite analog: propose x ~ g_T, accept w.p.
max(0, g_T(x)-g_D(x))/g_T(x), repeat until acceptance; accepted law = norm(max(0, g_T-g_D)). Exact Fractions."""
import random
from fractions import Fraction as F
rng = random.Random(12); n = 0
for _ in range(3000):
    V = rng.choice([2, 3, 5])
    def rd():
        w = [rng.randint(1, 9) for _ in range(V)]; return [F(x, sum(w)) for x in w]
    gT, gD = rd(), rd()
    acc = [gT[v] * max(F(0), gT[v] - gD[v]) / gT[v] for v in range(V)]; Z = sum(acc)
    if Z == 0: continue                                   # g_T == g_D: adjusted law undefined, never needed
    res = [max(F(0), gT[v] - gD[v]) for v in range(V)]
    assert [a / Z for a in acc] == [r / sum(res) for r in res]; n += 1
print("HOLDS on", n, "exact finite instances")
