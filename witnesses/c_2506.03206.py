#!/usr/bin/env python3
"""Check, arXiv 2506.03206 Thm 5.3.  m = 2, z ~ N(mu, M), M symmetric and row-stochastic (Assumption 4.1), so
M = [[a, 1-a], [1-a, a]] with a in [1/2, 1] (positive semidefinite); p = softmax(z); q' = (1, 0); p' = (a, 1-a).
alpha_TLI = p1, alpha_RDK = min(p1, a) + min(p2, 1-a).  Hypothesis mu1 + 3 sqrt(a) <= mu2 - 3 sqrt(a).
Claim: with probability 99.46% alpha_TLI <= alpha_RDK.
(1) deterministic part, exact: on the event E = {|z_i - mu_i| <= 3 sqrt(M_ii), i = 1, 2} we have z1 <= z2, i.e.
    p1 <= 1/2, and p1 <= 1/2 with a >= 1/2 gives the inequality (grid of rationals);
(2) probability of E: 0.9973^2 = 0.99461 if independent; for correlated coordinates Sidak's inequality gives
    P(E) >= product, so 99.46% is a lower bound (Monte Carlo as support only).  Float in (2)."""
from fractions import Fraction as F
import math, random
bad = n = 0
for ai in range(50, 101):
    a = F(ai, 100)
    for pi in range(0, 501):
        p1 = F(pi, 1000); p2 = 1 - p1; n += 1
        bad += not (p1 <= min(p1, a) + min(p2, 1 - a))
print("(1) grid a in [1/2,1], p1 in [0,1/2]:", n, "points, violations:", bad)
viol = [(F(ai, 100), F(pi, 1000)) for ai in range(50, 101, 10) for pi in range(501, 1001, 50)
        if not F(pi, 1000) <= min(F(pi, 1000), F(ai, 100)) + min(1 - F(pi, 1000), 1 - F(ai, 100))]
print("    outside the event (p1 > 1/2) the inequality can fail, e.g.", [(str(a), str(p)) for a, p in viol[:3]])
p3 = math.erf(3 / math.sqrt(2)); print(f"(2) P(|N(0,1)| <= 3)^2 = {p3 ** 2:.5f}")
random.seed(3206)
for a in (0.5, 0.75, 1.0):
    rho = (1 - a) / a; N = 400000; hit = 0
    for _ in range(N):
        g1 = random.gauss(0, 1); g2 = rho * g1 + math.sqrt(max(0, 1 - rho * rho)) * random.gauss(0, 1)
        hit += abs(g1) <= 3 and abs(g2) <= 3
    print(f"    a = {a}: correlation {rho:.3f}, Monte Carlo P(E) = {hit / N:.5f}")
