#!/usr/bin/env python3
"""Check, arXiv 2608.12913 lem:reconstruction_error: pi_hat ∝ pi_e^(1+a) pi_f^(-a) equals
pi_CD e^Delta / E_{pi_CD}[e^Delta], pi_CD ∝ pi_p^(1+a) pi_q^(-a), e^Delta = (pi_e/pi_p)^(1+a) (pi_f/pi_q)^(-a).
Exact Fractions with integer a in {0,1,2,3}."""
import random
from fractions import Fraction as F
rng = random.Random(2); n = 0
norm = lambda w: [x / sum(w) for x in w]
for _ in range(2000):
    V, a = rng.choice([2, 3, 5]), rng.choice([0, 1, 2, 3])
    rd = lambda: norm([F(rng.randint(1, 9)) for _ in range(V)])
    pp, pq, pe, pf = rd(), rd(), rd(), rd()
    hat = norm([pe[v] ** (1 + a) / pf[v] ** a for v in range(V)])
    cd = norm([pp[v] ** (1 + a) / pq[v] ** a for v in range(V)])
    eD = [(pe[v] / pp[v]) ** (1 + a) / (pf[v] / pq[v]) ** a for v in range(V)]
    Z = sum(cd[v] * eD[v] for v in range(V))
    assert hat == [cd[v] * eD[v] / Z for v in range(V)]; n += 1
print("HOLDS on", n, "exact instances")
