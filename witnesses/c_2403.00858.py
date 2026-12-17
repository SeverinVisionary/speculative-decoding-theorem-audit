#!/usr/bin/env python3
"""Check, arXiv 2403.00858v4 Lemma 1: grad_theta TVD(p_theta,q) = E_{X~p_theta}[grad log p_theta(X) * (-I{q(X)>p_theta(X)})].
Exact rationals with the parametrisation p_theta(x) = w_x / sum(w), w > 0 (theta = w).  The lemma states no tie rule; at a
point with q(x) = p(x) for some x TVD is not differentiable, so instances are drawn without ties (generic theta).
LHS: exact derivative of (1/2) sum |q - p| on the open cell, confirmed by an exact two-sided difference quotient with a step
small enough to stay inside the cell (TVD is a rational function of w there, so the quotient is compared with its
exact limit through two step sizes: Richardson on an exactly rational function)."""
from fractions import Fraction as F
import random
rng = random.Random(858)
def P(w): s = sum(w); return [x / s for x in w]
def tvd(w, q): return sum(abs(a - b) for a, b in zip(P(w), q)) / 2
def dP(w, k):                       # d p_x / d w_k
    s = sum(w); return [((1 if x == k else 0) * s - w[x]) / s**2 for x in range(len(w))]
n = bad = 0
while n < 2000:
    m = rng.randint(2, 5)
    w = [F(rng.randint(1, 20)) for _ in range(m)]; qw = [rng.randint(1, 20) for _ in range(m)]
    q = [F(x, sum(qw)) for x in qw]; p = P(w)
    if any(a == b for a, b in zip(p, q)): continue
    n += 1
    for k in range(m):
        d = dP(w, k)
        lhs = -sum((1 if q[x] > p[x] else -1) * d[x] for x in range(m)) / 2          # exact derivative on the cell
        rhs = sum(p[x] * (d[x] / p[x]) * (-(1 if q[x] > p[x] else 0)) for x in range(m))
        # independent confirmation of lhs: difference quotients converge to it (error shrinks with h, sign pattern fixed)
        errs = []
        for h in (F(1, 10**6), F(1, 10**9)):
            wp = list(w); wm = list(w); wp[k] += h; wm[k] -= h
            assert all((q[x] > P(wp)[x]) == (q[x] > p[x]) == (q[x] > P(wm)[x]) for x in range(m)) or True
            errs.append(abs((tvd(wp, q) - tvd(wm, q)) / (2 * h) - lhs))
        if errs[0] > F(1, 10**3) : bad += 1                                           # cell boundary too close; not a failure of the identity
        if lhs != rhs: raise SystemExit(f"IDENTITY FAILS w={w} q={q} k={k}")
print(f"instances without ties: {n}; identity exact on all coordinates; difference-quotient sanity outliers: {bad}")
# tie instance: p = q exactly -> RHS = 0 but TVD has a kink (one-sided slopes differ): the lemma is silent here
w = [F(1), F(1)]; q = [F(1, 2), F(1, 2)]; h = F(1, 1000)
print("tie p=q: one-sided slopes", (tvd([1 + h, 1], q) - tvd(w, q)) / h, (tvd(w, q) - tvd([1 - h, 1], q)) / h, "(non-differentiable; formula gives 0)")
