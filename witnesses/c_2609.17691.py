#!/usr/bin/env python3
"""Check, arXiv 2609.17691 Thm 1 (exactness of D-GRS). The Gaussian statement is continuous; what is checked
exactly is the algorithm's acceptance/residual mechanism on a finite scalar space (the rank-1 coordinate replaced by
a finite set), reading the undefined S_k of the printed algorithm as the survival mass G_k (prose: G_1 = 1,
lambda_k = lambda_{k-1} + G_k, G_{k+1} = Q(H_k) - lambda_k P(H_k)). Also runs the literal reading S_k = 1 for all k."""
import random
from fractions import Fraction as F
def grs(P, Q, K, literal):
    V = len(P); rho = [Q[v] / P[v] for v in range(V)]
    out = [F(0)] * V; lam = F(0); G = F(1); surv = F(1)
    for k in range(1, K + 1):
        S = F(1) if literal else G
        beta = [min(F(1), max(rho[v] - lam, 0) / S) if S else F(0) for v in range(V)]
        for v in range(V): out[v] += surv * P[v] * beta[v]
        surv *= 1 - sum(P[v] * beta[v] for v in range(V))
        lam = lam + G
        H = [v for v in range(V) if rho[v] >= lam]
        G = sum(Q[v] for v in H) - lam * sum(P[v] for v in H)
    res = [max(Q[v] - lam * P[v], 0) for v in range(V)]
    if surv:
        assert G > 0 or literal
        Z = sum(res)
        for v in range(V): out[v] += surv * (res[v] / Z if Z else P[v])
    return out, surv, G
rng = random.Random(1); ok = lit_bad = 0; n = 2000
for _ in range(n):
    V, K = rng.choice([2, 3, 4]), rng.choice([1, 2, 3, 4])
    def rd():
        w = [rng.randint(1, 9) for _ in range(V)]; return [F(x, sum(w)) for x in w]
    P, Q = rd(), rd()
    out, surv, G = grs(P, Q, K, literal=False)
    assert out == Q and surv == G; ok += 1                 # exact, and survival equals the tracked G_{K+1}
    out2, _, _ = grs(P, Q, K, literal=True); lit_bad += out2 != Q
print(f"S_k := G_k: output law == Q on {ok}/{n}; literal S_k = 1 for all k: output != Q on {lit_bad}/{n}")
