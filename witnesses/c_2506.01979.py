#!/usr/bin/env python3
"""Check, arXiv 2506.01979v4 (SpecBranch) Theorem 1 (latency under rollback) - support for an UNVERIFIABLE verdict.
Exact: Lemma 1, E[X] = alpha(1-alpha^g)/(1-alpha) for the truncated geometric law; the proof's identity
E_total = a^g (g + E[X]) + (1-a^g) (E[X] - g a^g)/(1-a^g) = (1 + a^g) E[X]; the two branches of the displayed formula.
The process "parallel SD under rollback" is defined only through that two-round accounting.  For comparison (NOT the
paper's model): a renewal reading of the same schedule - after a rollback one round drafts without useful verification,
then rounds each verify one block until the first rollback - gives latency max(g t, c t) (2 - a^g)/E[X], which is larger
than the theorem's value by the factor (2 - a^g)(1 + a^g)/2 in [1, 9/8]."""
from fractions import Fraction as F
mx = F(1)
for a in [F(1, 10), F(1, 2), F(7, 10), F(9, 10), F(99, 100)]:
    for g in range(1, 13):
        pmf = [(1 - a) * a**k for k in range(g)] + [a**g]; assert sum(pmf) == 1
        EX = sum(k * p for k, p in enumerate(pmf)); assert EX == a * (1 - a**g) / (1 - a)
        Etot = a**g * (g + EX) + (1 - a**g) * (EX - g * a**g) / (1 - a**g); assert Etot == (1 + a**g) * EX
        for c in (F(1, 2), F(3), F(20)):
            t = F(1); T = 2 * max(g * t, c * t) / Etot
            br = 2 * c * t * (1 - a) / (a * (1 + a**g) * (1 - a**g)) if g <= c else 2 * g * t * (1 - a) / (a * (1 + a**g) * (1 - a**g))
            assert T == br
        r = (2 - a**g) * (1 + a**g) / 2; assert 1 <= r <= F(9, 8); mx = max(mx, r)
print("lemma, proof identity and both branches exact; renewal-reading / theorem ratio up to", float(mx))
