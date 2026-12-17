#!/usr/bin/env python3
"""Check, arXiv 2610.15417 (SpecFit) Prop. 1: finite i.i.d. cycle states, each with a finite family of (R,T)
pairs, T>0. lambda* = root of h(l) = E[max_S (R - l T)] (exact, Dinkelbach on Fractions); S_hat = per-state ratio
maximizer, rho its ratio, Theta = E[R(S_hat)]/E[T(S_hat)], S* any maximizer of R - lambda* T.
Claim: 0 <= lambda* - Theta <= E[(rho - lambda*)(T(S*) - T(S_hat))]/E[T(S_hat)], integrand >= 0 in every state."""
import random
from fractions import Fraction as F
rng = random.Random(8); n = 0; strict = 0
for _ in range(3000):
    ns = rng.randint(1, 4); w = [F(rng.randint(1, 5)) for _ in range(ns)]; w = [x / sum(w) for x in w]
    states = [[(F(rng.randint(1, 12), rng.choice([1, 2, 3])), F(rng.randint(1, 12), rng.choice([1, 2, 3]))) for _ in range(rng.randint(1, 5))] for _ in range(ns)]
    lam = F(0)
    while True:                                           # Dinkelbach: exact, finite
        pick = [max(s, key=lambda rt: rt[0] - lam * rt[1]) for s in states]
        new = sum(w[i] * pick[i][0] for i in range(ns)) / sum(w[i] * pick[i][1] for i in range(ns))
        if new == lam: break
        lam = new
    assert sum(w[i] * max(r - lam * t for r, t in states[i]) for i in range(ns)) == 0
    hat = [max(s, key=lambda rt: rt[0] / rt[1]) for s in states]; rho = [r / t for r, t in hat]
    theta = sum(w[i] * hat[i][0] for i in range(ns)) / sum(w[i] * hat[i][1] for i in range(ns))
    for _ in range(4):                                    # any maximizer of R - lambda* T (random tie choice)
        star = []
        for s in states:
            m = max(r - lam * t for r, t in s); star.append(rng.choice([rt for rt in s if rt[0] - lam * rt[1] == m]))
        terms = [(rho[i] - lam) * (star[i][1] - hat[i][1]) for i in range(ns)]
        assert all(x >= 0 for x in terms)
        ub = sum(w[i] * terms[i] for i in range(ns)) / sum(w[i] * hat[i][1] for i in range(ns))
        assert 0 <= lam - theta <= ub
    n += 1; strict += lam > theta
print(f"HOLDS on {n} exact instances ({strict} with lambda* > Theta strictly)")
